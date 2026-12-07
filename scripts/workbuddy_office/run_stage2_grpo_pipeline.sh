#!/usr/bin/env bash
# Fully detached Stage 2 Plan B GRPO pipeline:
#   1. Build balanced 6-7 task GRPO boundary pool (reusing existing teacher_cache.jsonl)
#   2. Launch 4-GPU (auto fallback to 2-GPU) G=8 x 1 epoch GRPO from qwen35-4b-merged-v2 with live TensorBoard
#   3. Merge LoRA and run the Stage 3.5 development gate.
#   4. On a pass, run two paired rounds on val-closed-loop and save their summary.
# Set PLANB_STOP_AFTER=train or dev to stop after that phase. Use the same
# PLANB_RUN_ID to continue evaluation after a successful training phase.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OFFICE_PY="$REPO_ROOT/.venv-office/bin/python"
GRPO_PY="/data3/zrw/venv-grpo/bin/python"
TB_BIN="/data3/zrw/venv-grpo/bin/tensorboard"

SFT_V2_MODEL="/data4/zrw/comem_office_sft/qwen35-4b-merged-v2"
POOL_DIR="$REPO_ROOT/runs/stage2-grpo-pool-v2-planb"
RUN_ID="${PLANB_RUN_ID:-$(date '+%Y%m%d-%H%M%S')-$$}"
STOP_AFTER="${PLANB_STOP_AFTER:-paired}"
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    printf '%s\n' 'PLANB_RUN_ID must contain only letters, digits, hyphens and underscores.' >&2
    exit 2
fi
case "$STOP_AFTER" in
    train|dev|paired) ;;
    *) printf '%s\n' 'PLANB_STOP_AFTER must be train, dev or paired.' >&2; exit 2 ;;
esac
RUN_ROOT="$REPO_ROOT/runs/stage2-grpo-v2-planb-$RUN_ID"
GRPO_OUT="$RUN_ROOT/training"
GRPO_MERGED_MODEL="/data4/zrw/comem_office_sft/qwen35-4b-sftv2-grpo-planb-$RUN_ID"
TB_ROOT="$REPO_ROOT/runs/stage2-grpo-v2-tb-root"
TB_RUN_DIR="$TB_ROOT/planb-g8-$RUN_ID"
EVAL_ROOT="$RUN_ROOT/eval"
G0_SUMMARY="$REPO_ROOT/runs/stage35-dev-regression-20261206-003947/G0/summary.json"
VLLM_IMAGE="sha256:22bea3378819e053d989c577bcea71ded9cc80b7e63c7abb359389d673787f18"
ALLOWED_GPUS="${ALLOWED_GPUS:-0,1,4,5,6,7}"

mkdir -p "$REPO_ROOT/runs"
exec 9>"$REPO_ROOT/runs/.stage2-grpo-planb.lock"
if ! flock -n 9; then
    printf '%s\n' 'A Plan B pipeline is already running in this workspace.' >&2
    exit 2
fi
mkdir -p "$TB_ROOT" "$RUN_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# A100 GPUs 5/6 reported AMD-Vi IO_PAGE_FAULT during DDP startup with P2P enabled.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

EVAL_CONTAINERS=()
EVAL_PIDS=()
cleanup() {
    for pid in "${EVAL_PIDS[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "${EVAL_PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    for cname in "${EVAL_CONTAINERS[@]:-}"; do
        if [[ -n "$cname" ]]; then
            docker rm -f "$cname" >/dev/null 2>&1 || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

pick_free_gpus() {
    local count="$1"
    python3 - "$ALLOWED_GPUS" "$count" <<'PY'
import subprocess, sys
allowed = [int(x) for x in sys.argv[1].split(",") if x.strip()]
need = int(sys.argv[2])
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
free = []
for line in out.splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 2:
        idx, mem = int(parts[0]), int(parts[1])
        if idx in allowed and mem < 256:
            free.append(idx)
# Prefer higher GPU indices first so lower free GPU stays idle when possible
free.sort(reverse=True)
if len(free) < need:
    raise SystemExit(f"Need {need} free GPUs in {allowed}, found {free}")
print(",".join(str(x) for x in free[:need]))
PY
}

wait_vllm_health() {
    local port="$1"
    local container="$2"
    for _ in $(seq 1 180); do
        if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            return 0
        fi
        if [[ $(docker inspect --format '{{.State.Running}}' "$container" 2>/dev/null) != true ]]; then
            log "ERROR: container $container exited early"
            return 1
        fi
        sleep 2
    done
    log "ERROR: container $container timed out waiting for /health on port $port"
    return 1
}

start_eval_vllm() {
    local model_dir="$1" served_name="$2" gpu="$3" port="$4"
    local stage_dir="$EVAL_ROOT/serving-$served_name"
    local container_name="zrw-comem-$served_name-$RUN_ID"
    local mount_list container
    if [[ -n $(ss -H -ltn "sport = :$port") ]]; then
        log "Evaluation port $port is already in use."
        return 1
    fi
    mount_list=$(PYTHONPATH=.:src "$GRPO_PY" - "$model_dir" "$stage_dir" <<'PY'
import sys
from pathlib import Path

from scripts.workbuddy_office.comem_grpo_vllm import prepare_vllm_model_mounts, resolve_vllm_tokenizer_dir

model_dir, stage_dir = map(Path, sys.argv[1:])
for source, target in prepare_vllm_model_mounts(model_dir, resolve_vllm_tokenizer_dir(model_dir), stage_dir):
    print(f"type=bind,src={source},dst={target},readonly")
PY
    )
    local mounts=()
    while IFS= read -r mount; do
        mounts+=(--mount "$mount")
    done <<<"$mount_list"
    container=$(docker run --detach --rm --pull never --name "$container_name" --gpus "device=$gpu" --shm-size 4g \
        --publish "127.0.0.1:$port:8000" "${mounts[@]}" "$VLLM_IMAGE" \
        --model /model --served-model-name "$served_name" --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.85 --enable-prefix-caching)
    EVAL_CONTAINERS+=("$container")
    log "Serving $served_name on GPU $gpu (127.0.0.1:$port)."
    wait_vllm_health "$port" "$container"
}

run_eval() {
    local run_name="$1" served_name="$2" gpu="$3" port="$4"
    shift 4
    exec env PYTHONPATH=.:src "$OFFICE_PY" -m scripts.workbuddy_office.run_comem_smoke \
        --run-dir "$EVAL_ROOT/$run_name" --baseline comem --tasks "$@" \
        --gpu-id "$gpu" --port "$port" --container-name "zrw-comem-$served_name-$RUN_ID" \
        --model-name "$served_name" --no-manage-vllm \
        --prompt-version office-task-state-v2 --comem-k 6 --per-result-char-cap 12000 \
        --max-tokens 2048 --disable-thinking --include-covered-steps \
        --max-turns 60 --agent-timeout-sec 600 --concurrency 2 \
        --upstream-url "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions" \
        --actor-model deepseek-v4.1-flash --api-key-env MAAS_API_KEY \
        >"$EVAL_ROOT/$run_name.log" 2>&1
}

log "=== Stage 2 Plan B Detached Pipeline Started (PID=$$) ==="
log "Run ID: $RUN_ID. Allowed GPUs: $ALLOWED_GPUS. NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE."

# 0. Start TensorBoard if port 6006 is free
if ! ss -H -ltn 'sport = :6006' | grep -q 6006; then
    log "Starting detached TensorBoard on http://127.0.0.1:6006 (logdir=$TB_ROOT)"
    nohup setsid "$TB_BIN" --logdir "$TB_ROOT" --host 127.0.0.1 --port 6006 \
        9>&- </dev/null >"$TB_ROOT/tensorboard.log" 2>&1 &
    log "TensorBoard PID=$!"
else
    log "Port 6006 already listening; reusing existing TensorBoard or check port 6006."
fi

# 1. Build Plan B balanced GRPO boundary pool (reusing existing teacher_cache.jsonl!)
if [[ ! -f "$POOL_DIR/sft_train.jsonl" ]]; then
    log "=== Step 1: Building Plan B balanced GRPO boundary pool ($POOL_DIR) ==="
    mkdir -p "$POOL_DIR"
    cp -n "$REPO_ROOT/runs/stage2-sft-dataset-v2/teacher_cache.jsonl" "$POOL_DIR/teacher_cache.jsonl" || true
    PYTHONPATH=.:src "$OFFICE_PY" -m scripts.workbuddy_office.build_comem_sft_dataset \
        --run-dirs \
            runs/stage1-train-G0-full \
            runs/stage1-train-reserve-G0-full \
            runs/stage1-train-retry-G0-full \
            runs/stage1-v2-maas-r1 \
            runs/stage1-v2-maas-r2 \
            runs/stage1-v2-maas-r3 \
            runs/stage1-v2-maas-r4 \
        --output-dir "$POOL_DIR" \
        --cache-file "$POOL_DIR/teacher_cache.jsonl" \
        --mode distill \
        --allow-unadmitted \
        --require-actor-model deepseek-v4.1-flash \
        --teacher-model deepseek-v4.1-flash \
        --teacher-max-tokens 8192 \
        --teacher-candidates 1 \
        --teacher-temperature 0.2 \
        --max-retries-on-filter 1 \
        --step-k 6 \
        --max-input-chars 70000 \
        --per-result-char-cap 12000 \
        --max-summary-tokens 1100 \
        --max-bullets 25 \
        --val-tasks channel-period-compare-L4-017 \
        --workers 6
else
    log "=== Step 1: Reusing existing Plan B pool at $POOL_DIR ==="
fi

# Print exact loaded GRPO pool counts (min_source_reward=0.70, max_per_task=10)
PYTHONPATH=.:src "$OFFICE_PY" -c '
import sys
from collections import Counter
from pathlib import Path
from scripts.workbuddy_office.comem_grpo_reward import load_office_examples
ex = load_office_examples(Path(sys.argv[1]), require_actor_model="deepseek-v4.1-flash", min_source_reward=0.70, max_per_task=10)
print("GRPO Plan B loaded examples:", len(ex))
print("By task:", dict(Counter(e["task_id"] for e in ex)))
print("Stop boundaries:", sum(1 for e in ex if e["reference_finish_reason"] == "stop"))
' "$POOL_DIR"

# 2. Run 4-GPU (or auto 2-GPU fallback) G=8 x 1 epoch GRPO training with live TensorBoard
if [[ ! -e "$GRPO_OUT" ]]; then
    log "=== Step 2: Launching multi-GPU G=8 GRPO training -> $GRPO_OUT ==="
    PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 "$GRPO_PY" -u -m scripts.workbuddy_office.train_comem_grpo \
        --mode office \
        --model-dir "$SFT_V2_MODEL" \
        --office-data "$POOL_DIR" \
        --output-dir "$GRPO_OUT" \
        --tensorboard-dir "$TB_RUN_DIR" \
        --all-office-examples \
        --office-reward adapted \
        --require-actor-model deepseek-v4.1-flash \
        --min-source-reward 0.70 \
        --max-examples-per-task 10 \
        --actor-workers 8 \
        --max-prompt-tokens 29000 \
        --max-completion-length 1536 \
        --num-generations 8 \
        --prompts-per-step 4 \
        --epochs 1 \
        --beta 0.01 \
        --learning-rate 1e-5 \
        --save-every 1 \
        --auto-gpus \
        --allowed-gpus "$ALLOWED_GPUS"
else
    if ! "$OFFICE_PY" - "$GRPO_OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
try:
    status = json.loads((out / "metrics.json").read_text())["status"]
except (OSError, ValueError, KeyError):
    status = None
complete = status == "ok" and all(
    (out / "adapter" / filename).is_file()
    for filename in ("adapter_config.json", "adapter_model.safetensors")
)
raise SystemExit(0 if complete else 1)
PY
    then
        log "Training attempt is incomplete at $GRPO_OUT. Use a new PLANB_RUN_ID for a fresh run."
        exit 1
    fi
    log "=== Step 2: Reusing existing GRPO adapter at $GRPO_OUT/adapter ==="
fi
if [[ "$STOP_AFTER" == train ]]; then
    log "Training complete at $GRPO_OUT."
    exit 0
fi

# 3. Merge LoRA adapter into standalone model dir for fast vLLM closed-loop eval
if [[ ! -s "$GRPO_MERGED_MODEL/model.safetensors" ]]; then
    log "=== Step 3: Merging GRPO LoRA adapter -> $GRPO_MERGED_MODEL ==="
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONPATH=.:src "$GRPO_PY" - "$SFT_V2_MODEL" "$GRPO_OUT/adapter" "$GRPO_MERGED_MODEL" <<'PY'
import shutil
import sys
import tempfile
from pathlib import Path

from peft import PeftModel
from scripts.workbuddy_office.train_comem_sft import _load_base_model

base_dir, adapter_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if out_dir.exists():
    raise FileExistsError(f"Incomplete merged model already exists: {out_dir}")
base = _load_base_model(str(base_dir), bf16=True)
peft_model = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=True)
merged = peft_model.merge_and_unload()
with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=f".{out_dir.name}-") as temporary:
    model_dir = Path(temporary) / "model"
    merged.save_pretrained(str(model_dir), safe_serialization=True, max_shard_size="10GB")
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
               "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
        src = base_dir / fn
        if src.is_file():
            shutil.copy2(src, model_dir / fn)
    if not (model_dir / "model.safetensors").is_file():
        raise RuntimeError("Expected a single model.safetensors for the Plan B merged model")
    model_dir.rename(out_dir)
print(f"Merged successfully to {out_dir}")
PY
else
    log "=== Step 3: Reusing existing merged GRPO model at $GRPO_MERGED_MODEL ==="
fi

log "=== Step 4: Stage 3.5 development gate ==="
mkdir -p "$EVAL_ROOT"
GPU_GRPO="$(pick_free_gpus 1)"
start_eval_vllm "$GRPO_MERGED_MODEL" sft-v2-grpo "$GPU_GRPO" 8152
DEV_TASKS=(
    analyst-forecast-extract-L3-018
    contract-extract-L3-014
    stock-fund-return-compare-L3-010
    fund-product-table-normalize-L3-017
)
if [[ ! -e "$EVAL_ROOT/grpo-dev/summary.json" ]]; then
    eval_status=0
    (run_eval grpo-dev sft-v2-grpo "$GPU_GRPO" 8152 "${DEV_TASKS[@]}") || eval_status=$?
    if [[ "$eval_status" -ne 0 ]]; then
        log "Development evaluation exited $eval_status. See $EVAL_ROOT/grpo-dev.log."
    fi
fi
PYTHONPATH=.:src "$OFFICE_PY" -m scripts.workbuddy_office.check_comem_grpo_dev_gate \
    "$G0_SUMMARY" "$EVAL_ROOT/grpo-dev/summary.json" "$EVAL_ROOT/dev_gate_result.json"
if [[ "$STOP_AFTER" == dev ]]; then
    log "Development gate passed."
    exit 0
fi

log "=== Step 5: Paired closed-loop evaluation ==="
GPU_SFT="$(pick_free_gpus 1)"
start_eval_vllm "$SFT_V2_MODEL" sft-v2 "$GPU_SFT" 8151

VAL_TASKS=(
    portfolio-valuation-limits-L4-009
    warranty-recovery-allocation-L5-033
    handbook-notice-insert-L3L4-030
    delivery-package-readonly-diff
)

for round in 1 2; do
    log "--- Paired closed-loop Round $round (val-closed-loop x4) ---"
    (run_eval "sftv2-r${round}" sft-v2 "$GPU_SFT" 8151 "${VAL_TASKS[@]}") &
    PID_A=$!
    (run_eval "grpo-r${round}" sft-v2-grpo "$GPU_GRPO" 8152 "${VAL_TASKS[@]}") &
    PID_B=$!
    EVAL_PIDS=("$PID_A" "$PID_B")
    pair_status=0
    wait "$PID_A" || pair_status=$?
    EVAL_PIDS=("$PID_B")
    wait "$PID_B" || pair_status=$?
    EVAL_PIDS=()
    if [[ "$pair_status" -ne 0 ]]; then
        log "Round $round evaluation failed. See the logs in $EVAL_ROOT."
        exit "$pair_status"
    fi
    log "Round $round completed!"
done

# Aggregate paired 2-round summary JSON
PYTHONPATH=.:src "$OFFICE_PY" - "$EVAL_ROOT" <<'PY'
import json, sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
tasks = [
    "portfolio-valuation-limits-L4-009",
    "warranty-recovery-allocation-L5-033",
    "handbook-notice-insert-L3L4-030",
    "delivery-package-readonly-diff",
]
out = {"rounds": 2, "per_task": {}, "overall": {}}
for group in ("sftv2", "grpo"):
    all_rewards, all_calls, all_prompt, all_wall, all_comp = [], [], [], [], []
    for t in tasks:
        t_rews, t_calls, t_pt, t_wall, t_comp, t_norm = [], [], [], [], [], []
        for r in (1, 2):
            s = json.loads((root / f"{group}-r{r}" / "summary.json").read_text())["tasks"][t]
            t_rews.append(s["reward"])
            t_calls.append(s["termination_details"]["actor_calls"])
            t_pt.append(s["actor_usage"]["prompt_tokens"])
            t_wall.append(s["timing"]["trial_wall_time_ms"])
            t_comp.append(s["compression_count"])
            t_norm.append(s["normal_termination"])
        out["per_task"].setdefault(t, {})[group] = {
            "rewards": t_rews, "mean_reward": round(mean(t_rews), 5),
            "calls": t_calls, "mean_calls": round(mean(t_calls), 2),
            "prompt_tokens": t_pt, "mean_prompt_tokens": round(mean(t_pt), 1),
            "wall_ms": t_wall, "compressions": t_comp, "normal": t_norm,
        }
        all_rewards.extend(t_rews); all_calls.extend(t_calls); all_prompt.extend(t_pt)
        all_wall.extend(t_wall); all_comp.extend(t_comp)
    out["overall"][group] = {
        "mean_reward": round(mean(all_rewards), 5),
        "total_calls": sum(all_calls),
        "total_prompt_tokens": sum(all_prompt),
        "total_wall_ms": sum(all_wall),
        "total_compressions": sum(all_comp),
    }
contract = json.loads((root / "grpo-dev" / "summary.json").read_text())["tasks"]["contract-extract-L3-014"]
out["dev_contract_extract_grpo"] = {
    "reward": contract["reward"],
    "calls": contract["termination_details"]["actor_calls"],
    "compressions": contract["compression_count"],
    "normal": contract["normal_termination"],
}
(root / "paired_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=2, ensure_ascii=False))
PY

log "=== Stage 2 Plan B Pipeline COMPLETED SUCCESSFULLY ==="
