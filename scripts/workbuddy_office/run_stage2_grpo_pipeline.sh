#!/usr/bin/env bash
# Fully detached Stage 2 Plan B GRPO pipeline:
#   1. Build balanced 6-7 task GRPO boundary pool (reusing existing teacher_cache.jsonl)
#   2. Launch 4-GPU (auto fallback to 2-GPU) G=8 x 1 epoch GRPO from qwen35-4b-merged-v2 with live TensorBoard
#   3. Merge LoRA adapter -> /data4/zrw/comem_office_sft/qwen35-4b-sftv2-grpo-planb
#   4. Run 2-round paired closed-loop eval on val-closed-loop (SFT v2 vs SFT v2 + GRPO) + contract-extract check
#   5. Export final TensorBoard summary and release all GPUs/containers cleanly.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OFFICE_PY="$REPO_ROOT/.venv-office/bin/python"
GRPO_PY="/data3/zrw/venv-grpo/bin/python"
TB_BIN="/data3/zrw/venv-grpo/bin/tensorboard"

SFT_V2_MODEL="/data4/zrw/comem_office_sft/qwen35-4b-merged-v2"
GRPO_MERGED_MODEL="/data4/zrw/comem_office_sft/qwen35-4b-sftv2-grpo-planb"
POOL_DIR="$REPO_ROOT/runs/stage2-grpo-pool-v2-planb"
GRPO_OUT="$REPO_ROOT/runs/stage2-grpo-v2-planb"
TB_ROOT="$REPO_ROOT/runs/stage2-grpo-v2-tb-root"
TB_RUN_DIR="$TB_ROOT/planb-g8"
EVAL_ROOT="$REPO_ROOT/runs/stage2-grpo-v2-planb-eval"
VLLM_IMAGE="sha256:22bea3378819e053d989c577bcea71ded9cc80b7e63c7abb359389d673787f18"
ALLOWED_GPUS="${ALLOWED_GPUS:-0,1,4,5,6,7}"

mkdir -p "$TB_ROOT" "$EVAL_ROOT"

EVAL_CONTAINERS=()
cleanup() {
    for cname in "${EVAL_CONTAINERS[@]:-}"; do
        if [[ -n "$cname" ]]; then
            docker rm -f "$cname" >/dev/null 2>&1 || true
        fi
    done
}
trap cleanup EXIT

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

stage_vllm_serving_dir() {
    local model_dir="$1"
    local stage_dir="$2"
    rm -rf "$stage_dir"
    mkdir -p "$stage_dir"
    # Base tokenizer/config files from Qwen3.5-4B (vLLM-compatible) + merged weights
    local base_ref="$REPO_ROOT/runs/stage35-dev-regression-20261206-003947/serving-model"
    for f in "$base_ref"/*; do
        local bn
        bn="$(basename "$f")"
        [[ "$bn" == "model.safetensors" || "$bn" == *.safetensors ]] && continue
        cp -a "$f" "$stage_dir/$bn"
    done
    ln -sf "$model_dir/model.safetensors" "$stage_dir/model.safetensors"
}

wait_vllm_health() {
    local port="$1"
    local cname="$2"
    for _ in $(seq 1 180); do
        if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            return 0
        fi
        if ! docker ps --format '{{.Names}}' | grep -qx "$cname"; then
            log "ERROR: container $cname exited early"
            return 1
        fi
        sleep 2
    done
    log "ERROR: container $cname timed out waiting for /health on port $port"
    return 1
}

log "=== Stage 2 Plan B Detached Pipeline Started (PID=$$) ==="
log "Allowed GPUs: $ALLOWED_GPUS (never touches GPUs 2, 3)"

# 0. Start TensorBoard if port 6006 is free
if ! ss -H -ltn 'sport = :6006' | grep -q 6006; then
    log "Starting detached TensorBoard on http://127.0.0.1:6006 (logdir=$TB_ROOT)"
    nohup setsid "$TB_BIN" --logdir "$TB_ROOT" --host 127.0.0.1 --port 6006 \
        </dev/null >"$TB_ROOT/tensorboard.log" 2>&1 &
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
from collections import Counter
from pathlib import Path
from scripts.workbuddy_office.comem_grpo_reward import load_office_examples
ex = load_office_examples(Path("runs/stage2-grpo-pool-v2-planb"), require_actor_model="deepseek-v4.1-flash", min_source_reward=0.70, max_per_task=10)
print("GRPO Plan B loaded examples:", len(ex))
print("By task:", dict(Counter(e["task_id"] for e in ex)))
print("Stop boundaries:", sum(1 for e in ex if e["reference_finish_reason"] == "stop"))
'

# 2. Run 4-GPU (or auto 2-GPU fallback) G=8 x 1 epoch GRPO training with live TensorBoard
if [[ ! -d "$GRPO_OUT/adapter" ]]; then
    log "=== Step 2: Launching multi-GPU G=8 GRPO training -> $GRPO_OUT ==="
    PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 "$GRPO_PY" -m scripts.workbuddy_office.train_comem_grpo \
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
        --save-every 3 \
        --auto-gpus \
        --allowed-gpus "$ALLOWED_GPUS"
else
    log "=== Step 2: Reusing existing GRPO adapter at $GRPO_OUT/adapter ==="
fi

# 3. Merge LoRA adapter into standalone model dir for fast vLLM closed-loop eval
if [[ ! -f "$GRPO_MERGED_MODEL/model.safetensors" ]]; then
    log "=== Step 3: Merging GRPO LoRA adapter -> $GRPO_MERGED_MODEL ==="
    MERGE_GPU="$(pick_free_gpus 1)"
    CUDA_VISIBLE_DEVICES="$MERGE_GPU" PYTHONPATH=.:src "$GRPO_PY" - "$SFT_V2_MODEL" "$GRPO_OUT/adapter" "$GRPO_MERGED_MODEL" <<'PY'
import shutil, sys
from pathlib import Path
import torch
from peft import PeftModel
from scripts.workbuddy_office.train_comem_sft import _load_base_model

base_dir, adapter_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
base = _load_base_model(str(base_dir), bf16=True)
peft_model = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=True)
merged = peft_model.merge_and_unload()
merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="10GB")
for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
           "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
    src = base_dir / fn
    if src.is_file():
        shutil.copy2(src, out_dir / fn)
print(f"Merged successfully to {out_dir}")
PY
else
    log "=== Step 3: Reusing existing merged GRPO model at $GRPO_MERGED_MODEL ==="
fi

# 4. Paired 2-round closed-loop evaluation on val-closed-loop (SFT v2 vs SFT v2 + GRPO) + contract-extract check
log "=== Step 4: Starting 2-GPU parallel paired closed-loop evaluation ==="
EVAL_GPUS="$(pick_free_gpus 2)"
GPU_SFT="${EVAL_GPUS%%,*}"
GPU_GRPO="${EVAL_GPUS##*,}"
log "Serving SFT v2 on GPU $GPU_SFT (:8151) and SFT v2+GRPO on GPU $GPU_GRPO (:8152)"

stage_vllm_serving_dir "$SFT_V2_MODEL" "$EVAL_ROOT/serving-sft-v2"
stage_vllm_serving_dir "$GRPO_MERGED_MODEL" "$EVAL_ROOT/serving-grpo-planb"

C_SFT="zrw-comem-eval-sftv2-gpu${GPU_SFT}"
C_GRPO="zrw-comem-eval-grpo-planb-gpu${GPU_GRPO}"
docker rm -f "$C_SFT" "$C_GRPO" >/dev/null 2>&1 || true
EVAL_CONTAINERS+=("$C_SFT" "$C_GRPO")

docker run --detach --rm --pull never --name "$C_SFT" --gpus "device=${GPU_SFT}" --shm-size 4g \
    --publish 127.0.0.1:8151:8000 \
    --mount "type=bind,src=$EVAL_ROOT/serving-sft-v2,dst=/model,readonly" \
    --mount "type=bind,src=$SFT_V2_MODEL/model.safetensors,dst=/model/model.safetensors,readonly" \
    "$VLLM_IMAGE" \
    --model /model --served-model-name sft-v2 --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.85 --enable-prefix-caching >/dev/null

docker run --detach --rm --pull never --name "$C_GRPO" --gpus "device=${GPU_GRPO}" --shm-size 4g \
    --publish 127.0.0.1:8152:8000 \
    --mount "type=bind,src=$EVAL_ROOT/serving-grpo-planb,dst=/model,readonly" \
    --mount "type=bind,src=$GRPO_MERGED_MODEL/model.safetensors,dst=/model/model.safetensors,readonly" \
    "$VLLM_IMAGE" \
    --model /model --served-model-name sft-v2-grpo --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.85 --enable-prefix-caching >/dev/null

wait_vllm_health 8151 "$C_SFT"
wait_vllm_health 8152 "$C_GRPO"
log "Both eval vLLM servers healthy!"

VAL_TASKS=(
    portfolio-valuation-limits-L4-009
    warranty-recovery-allocation-L5-033
    handbook-notice-insert-L3L4-030
    delivery-package-readonly-diff
)

for round in 1 2; do
    log "--- Paired closed-loop Round $round (val-closed-loop x4) ---"
    PYTHONPATH=.:src "$OFFICE_PY" -m scripts.workbuddy_office.run_comem_smoke \
        --run-dir "$EVAL_ROOT/sftv2-r${round}" \
        --baseline comem \
        --tasks "${VAL_TASKS[@]}" \
        --gpu-id "$GPU_SFT" --port 8151 --container-name "$C_SFT" \
        --model-name sft-v2 --no-manage-vllm \
        --prompt-version office-task-state-v2 --comem-k 6 --per-result-char-cap 12000 \
        --max-tokens 2048 --disable-thinking --include-covered-steps \
        --max-turns 60 --agent-timeout-sec 600 --concurrency 2 \
        --upstream-url "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions" \
        --actor-model deepseek-v4.1-flash --api-key-env MAAS_API_KEY \
        >"$EVAL_ROOT/sftv2-r${round}.log" 2>&1 &
    PID_A=$!

    PYTHONPATH=.:src "$OFFICE_PY" -m scripts.workbuddy_office.run_comem_smoke \
        --run-dir "$EVAL_ROOT/grpo-r${round}" \
        --baseline comem \
        --tasks "${VAL_TASKS[@]}" \
        --gpu-id "$GPU_GRPO" --port 8152 --container-name "$C_GRPO" \
        --model-name sft-v2-grpo --no-manage-vllm \
        --prompt-version office-task-state-v2 --comem-k 6 --per-result-char-cap 12000 \
        --max-tokens 2048 --disable-thinking --include-covered-steps \
        --max-turns 60 --agent-timeout-sec 600 --concurrency 2 \
        --upstream-url "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions" \
        --actor-model deepseek-v4.1-flash --api-key-env MAAS_API_KEY \
        >"$EVAL_ROOT/grpo-r${round}.log" 2>&1 &
    PID_B=$!

    wait "$PID_A"
    wait "$PID_B"
    log "Round $round completed!"
done

log "--- Dev regression check: contract-extract-L3-014 (SFT v2+GRPO) ---"
PYTHONPATH=.:src "$OFFICE_PY" -m scripts.workbuddy_office.run_comem_smoke \
    --run-dir "$EVAL_ROOT/grpo-dev-contract" \
    --baseline comem \
    --tasks contract-extract-L3-014 \
    --gpu-id "$GPU_GRPO" --port 8152 --container-name "$C_GRPO" \
    --model-name sft-v2-grpo --no-manage-vllm \
    --prompt-version office-task-state-v2 --comem-k 6 --per-result-char-cap 12000 \
    --max-tokens 2048 --disable-thinking --include-covered-steps \
    --max-turns 60 --agent-timeout-sec 600 --concurrency 1 \
    --upstream-url "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions" \
    --actor-model deepseek-v4.1-flash --api-key-env MAAS_API_KEY \
    >"$EVAL_ROOT/grpo-dev-contract.log" 2>&1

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
contract = json.loads((root / "grpo-dev-contract" / "summary.json").read_text())["tasks"]["contract-extract-L3-014"]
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
