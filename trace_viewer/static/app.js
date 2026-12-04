"use strict";

const state = {
  run: null,
  task: null,
  selectedKey: null,
  requestVersion: 0,
  dataContainer: null,
  dataTableKey: null,
  dataOffset: 0,
  dataQuery: "",
  dataLoading: false,
};

const STATUS_LABELS = {
  completed: "完成",
  error: "错误",
  incomplete: "未完成",
};

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "style") node.setAttribute("style", value);
    else if (key === "value") node.value = value;
    else if (key === "checked") node.checked = Boolean(value);
    else if (key === "disabled") node.disabled = Boolean(value);
    else if (key.startsWith("aria-") || key === "role" || key === "title") node.setAttribute(key, value);
    else node.setAttribute(key, value);
  }
  append(node, children);
  return node;
}

function append(parent, children) {
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    parent.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

function badge(text, tone = "") {
  return el("span", { class: `badge ${tone}`.trim(), text: String(text) });
}

function clear(node) {
  node.replaceChildren();
}

function formatNumber(value) {
  return typeof value === "number" ? new Intl.NumberFormat("zh-CN").format(value) : String(value ?? "—");
}

function shortText(value, limit = 180) {
  if (value == null) return "";
  const text = String(value).replace(/\s+/g, " ").trim();
  return text.length <= limit ? text : text.slice(0, limit - 1) + "…";
}

function stringify(value) {
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}

function prettyMaybeJSON(value) {
  if (typeof value !== "string") return stringify(value);
  const trimmed = value.trim();
  if (!trimmed || !["{", "["].includes(trimmed[0])) return value;
  try {
    return JSON.stringify(JSON.parse(trimmed), null, 2);
  } catch {
    return value;
  }
}

function rawDetails(label, value, { tone = "raw", open = false } = {}) {
  const details = el("details", { class: "raw-json" });
  if (open) details.open = true;
  const summary = el("summary", {}, label, " ", badge(tone === "private" ? "私有" : "原始 JSON", tone));
  details.append(summary);
  const pre = el("pre", { text: "展开后加载…" });
  let loaded = false;
  const load = () => {
    if (!loaded) {
      pre.textContent = stringify(value);
      loaded = true;
    }
  };
  if (open) load();
  details.addEventListener("toggle", () => {
    if (details.open) load();
  });
  details.append(pre);
  return details;
}

function textDetails(label, text, { open = false } = {}) {
  if (!text) return el("p", { class: "muted small", text: "无文本记录。" });
  const details = el("details", { class: "text-detail" });
  if (open) details.open = true;
  details.append(el("summary", { text: label }));
  details.append(el("pre", { text }));
  return details;
}

function notice(title, body, tone = "info") {
  const mark = tone === "danger" ? "!" : tone === "warning" ? "△" : "i";
  return el("div", { class: `notice ${tone}` },
    el("div", { class: "notice-mark", text: mark }),
    el("div", {}, el("strong", { text: title }), el("p", { text: body || "" })),
  );
}

function messageRoleTone(role) {
  if (role === "environment" || role === "tool") return "env";
  if (role === "assistant" || role === "actor") return "actor";
  return "";
}

function messageContent(content) {
  const pretty = prettyMaybeJSON(content);
  if (pretty.length <= 850) return el("pre", { text: pretty });
  return textDetails("展开完整消息", pretty);
}

function renderMessages(messages, emptyText = "没有消息。") {
  if (!Array.isArray(messages) || messages.length === 0) {
    return el("p", { class: "muted small", text: emptyText });
  }
  const stack = el("div", { class: "message-stack" });
  for (const message of messages) {
    const role = message?.role || "unknown";
    stack.append(el("div", { class: `message ${messageRoleTone(role)}` },
      el("div", { class: "message-top" },
        badge(role, role === "assistant" ? "actor" : role === "environment" ? "raw" : ""),
        message?.name ? el("span", { class: "muted small", text: message.name }) : null,
      ),
      messageContent(message?.content ?? message),
    ));
  }
  return stack;
}

function renderStatePair(memory, { title = "Memory 状态" } = {}) {
  const h = memory?.h;
  const g = memory?.g;
  return el("div", { class: "state-pair" },
    el("div", { class: "state-box" },
      el("h4", {}, "H · 事实记忆", badge(h ? "有值" : "空", h ? "ok" : "")),
      el("div", { class: "state-text", text: h || "未设置" }),
    ),
    el("div", { class: "state-box" },
      el("h4", {}, "G · 目标/进展", badge(g ? "有值" : "空", g ? "ok" : "")),
      el("div", { class: "state-text", text: g || "未设置" }),
    ),
    rawDetails(title, memory || {}),
  );
}

function memoryRoleLabel(role) {
  if (role === "compress_h") return "COMPRESS_H · 事实记忆";
  if (role === "compress_g") return "COMPRESS_G · 目标与进展";
  if (role === "compress_joint") return "COMPRESS_JOINT · 旧版联合调用";
  return role || "Memory";
}

function filterRoleRows(rows, role) {
  if (!role) return rows || [];
  return (rows || []).filter((row) => (row.role || row.memory_call_role || row.jev_store_role) === role);
}

function memoryInputState(input) {
  const nested = input?.input || {};
  return {
    h: input?.H ?? input?.memory?.h ?? nested.H ?? nested.memory?.h ?? "",
    g: input?.G ?? input?.memory?.g ?? nested.G ?? nested.memory?.g ?? "",
  };
}

function memoryInputEvents(input) {
  return input?.events || input?.input?.events || [];
}

function renderLedger(ledger) {
  if (!ledger || !Array.isArray(ledger.predicates) || !ledger.predicates.length) {
    return el("p", { class: "muted small", text: "没有 canonical predicate ledger。" });
  }
  const wrap = el("div", { class: "ledger-list" });
  for (const predicate of ledger.predicates) {
    const unresolved = ["unverified", "failed", "blocked", "unverified-substitution"].includes(predicate.status);
    wrap.append(el("div", { class: "feedback-block ledger-predicate" },
      el("div", { class: "chips" },
        badge(predicate.status || "unknown", unresolved ? "incomplete" : "ok"),
        badge(predicate.id || "no-id"),
        unresolved ? badge("UNRESOLVED", "incomplete") : badge("DONE", "ok"),
      ),
      el("p", { class: "ledger-statement", text: predicate.statement || "未提供 statement" }),
      predicate.detail ? el("p", { class: "muted small", text: `detail: ${predicate.detail}` }) : null,
      predicate.display ? el("p", { class: "muted small", text: `legacy display: ${predicate.display}` }) : null,
      el("div", { class: "chips" },
        (predicate.evidence_ids || []).map((id) => el("span", { class: "chip evidence", text: id })),
      ),
    ));
  }
  return wrap;
}

function renderMemoryActions(candidateRow) {
  const candidate = candidateRow?.candidate || {};
  const actions = Array.isArray(candidate.actions) ? candidate.actions : null;
  if (actions && actions.length === 0) {
    const keepKind = candidateRow?.commit?.keep_kind || candidateRow?.keep_kind;
    const guarded = keepKind === "keep_on_empty_store";
    return el("div", { class: "feedback-block" },
      el("div", { class: "chips" }, badge("KEEP", "ok"), badge("actions=[]"),
        guarded ? badge("empty-store guard", "incomplete") : null),
      el("p", { class: "muted small", text: guarded
        ? "该侧 store 为空，KEEP 已记录但原始历史保留、coverage 未推进；另一侧不受影响。"
        : "本调用显式选择不写。该角色的有效 KEEP 推进自己的 coverage cursor；另一角色仍按自己的 gate 和 pending 独立处理。" }),
    );
  }
  if (actions) {
    return el("div", {}, actions.map((action) => el("div", { class: "feedback-block" },
      el("div", { class: "chips" },
        badge(action.op || "WRITE", "memory"),
        action.confidence != null ? badge(`confidence=${action.confidence}`) : null,
        candidateRow.unresolved_count != null ? badge(`UNRESOLVED=${candidateRow.unresolved_count}`) : null,
        candidateRow.done_count != null ? badge(`DONE=${candidateRow.done_count}`) : null,
        candidateRow.rendered_chars != null ? badge(`rendered_chars=${candidateRow.rendered_chars}`) : null,
        candidateRow.done_compaction && candidateRow.done_compaction !== "none"
          ? badge(`DONE compacted: ${candidateRow.done_compaction}`, "incomplete")
          : candidateRow.done_compacted ? badge("DONE compacted", "incomplete") : null,
      ),
      action.op === "WRITE_G" && action.value && typeof action.value === "object"
        ? el("div", {},
            el("h4", { text: "Canonical G predicate ledger" }),
            renderLedger(action.value),
            el("h4", { text: "确定性 rendered G（校验通过后注入 Actor）" }),
            candidateRow.rendered_g
              ? textDetails("Actor 将收到的 G", candidateRow.rendered_g, { open: true })
              : el("p", { class: "muted small", text: "该输出未通过校验，没有生成可注入的 rendered G。" }),
          )
        : el("div", {}, el("h4", { text: "写入值" }), el("div", { class: "state-text", text: action.value || "未设置" })),
      el("p", { class: "muted small", text: "action evidence_ids（必须等于 predicate evidence 的并集）" }),
      el("div", { class: "chips" }, (action.evidence_ids || []).map((id) => el("span", { class: "chip evidence", text: id }))),
    )));
  }
  return renderStatePair(candidate, { title: "旧版 Memory 候选 H/G" });
}

function eventSummary(event) {
  if (!event || typeof event !== "object") return shortText(event);
  if (event.action?.name) {
    const args = event.action.arguments ? shortText(stringify(event.action.arguments), 100) : "{}";
    return `${event.action.name} ${args}`;
  }
  if (Array.isArray(event.messages) && event.messages.length) {
    return shortText(event.messages.map((m) => m.content || "").join(" / "), 130);
  }
  return shortText(event.error || event.type || "");
}

function renderEvidenceEvents(events) {
  if (!Array.isArray(events) || events.length === 0) {
    return el("p", { class: "muted small", text: "没有随输入传入的公开事件。" });
  }
  return el("ul", { class: "evidence-list" }, events.map((event, index) => {
    const id = event?.event_id || event?.id || `event-${index + 1}`;
    return el("li", { class: "evidence-item" },
      el("span", { class: "evidence-id", text: id }),
      " ",
      el("span", { class: "muted", text: event?.type || "event" }),
      " · ",
      el("span", { text: eventSummary(event) }),
    );
  }));
}

function actionView(action) {
  if (!action) return el("p", { class: "muted small", text: "Actor 没有产生可执行动作。" });
  if (action.kind === "finish") {
    return el("div", { class: "action-card" },
      badge("finish", "actor"),
      el("div", { class: "action-name", text: "finish" }),
      el("div", { class: "finish-answer", text: action.answer || "(无回答)" }),
      rawDetails("finish action", action),
    );
  }
  if (action.kind === "tool_call" || action.name) {
    return el("div", { class: "action-card" },
      badge(action.kind || "tool_call", "actor"),
      el("div", { class: "action-name", text: action.name || "(未命名工具)" }),
      el("dl", { class: "kv" },
        el("dt", { text: "arguments" }),
        el("dd", {}, el("pre", { text: stringify(action.arguments || {}) })),
      ),
      rawDetails("ACTION 事件", action),
    );
  }
  return el("div", { class: "action-card" }, el("pre", { text: stringify(action) }));
}

function callSummary(call) {
  const status = call.status || call.code || call.state || "recorded";
  const operation = call.memory_call_role || call.jev_operation || call.purpose || call.role || "";
  return shortText(call.extracted_preview || operation, 100) || status;
}

function callList(calls, taskKey) {
  if (!Array.isArray(calls) || calls.length === 0) {
    return el("p", { class: "muted small", text: "没有归档原始 API 调用。" });
  }
  const list = el("div", { class: "call-list" });
  for (const call of calls) {
    const operation = call.memory_call_role || call.jev_operation || call.purpose || "调用";
    const summary = callSummary(call);
    const button = el("button", { class: "call-row", type: "button" },
      badge(call.role || "api", call.role === "memory" ? "memory" : call.role === "jev" ? "jev" : "actor"),
      el("span", { class: "call-main" },
        el("strong", { text: call.call_key }),
        el("span", { text: summary && summary !== operation ? `${operation} · ${summary}` : operation }),
        call.attempt != null ? badge(`attempt ${call.attempt}`) : null,
        call.repair ? badge("repair · 离线", "incomplete") : null,
        call.state ? badge(`state=${call.state}`, call.state === "done" ? "ok" : call.state === "sent" ? "incomplete" : "error") : null,
      ),
      el("span", { class: "call-count", text: call.latency_seconds != null ? `${Number(call.latency_seconds).toFixed(2)}s` : "查看 →" }),
    );
    button.addEventListener("click", () => openApiCall(taskKey, call.call_key));
    list.append(button);
  }
  return list;
}

function metadataKV(rows) {
  const dl = el("dl", { class: "kv" });
  for (const [key, value] of rows) {
    if (value == null || value === "") continue;
    dl.append(el("dt", { text: key }), el("dd", { text: String(value) }));
  }
  return dl;
}

function renderDiagnostics(step, taskKey) {
  if (!step.runtime_errors?.length) return null;
  const wrap = el("div", { class: "feedback-block" });
  for (const error of step.runtime_errors) {
    const diagnostic = error.diagnostic || {};
    wrap.append(el("div", { class: "diagnostic" },
      el("div", { class: "diagnostic-title" }, badge("错误", "error"), diagnostic.code || error.error || "runtime_error"),
      metadataKV([
        ["stage", diagnostic.stage || error.stage],
        ["detail", diagnostic.detail],
        ["HTTP/status", diagnostic.response_status],
        ["usage", diagnostic.usage ? stringify(diagnostic.usage) : null],
      ]),
      diagnostic.assistant_text ? textDetails("模型提取文本（私有诊断，不是公开证据）", diagnostic.assistant_text) : null,
      rawDetails("runtime_error trace 行", error, { tone: "private" }),
    ));
  }
  if (step.actor_calls?.length) {
    wrap.append(el("p", { class: "muted small", text: "可在下方打开 Actor API 原始响应，对照请求、提取文本与解析阶段。" }));
  }
  return wrap;
}

function renderEnvironmentResult(step) {
  if (!step.result) {
    return el("div", { class: "empty-lane", text: "本步没有 STEP_RESULT。若 Actor 协议失败，动作没有进入环境，因此环境不会返回业务结果。" });
  }
  const result = step.result;
  return el("div", {},
    renderMessages(result.messages, "STEP_RESULT 没有消息。"),
    result.error ? notice("环境结果错误", stringify(result.error), "danger") : null,
    el("div", { class: "chips mt-9" },
      badge(`terminated=${Boolean(result.terminated)}`, result.terminated ? "incomplete" : ""),
      badge(`truncated=${Boolean(result.truncated)}`, result.truncated ? "incomplete" : ""),
      result.step != null ? badge(`step=${result.step}`) : null,
    ),
    rawDetails("STEP_RESULT", result),
  );
}

function renderActorLane(step, task) {
  const ai = step.actor_input || {};
  const observation = ai.observation || {};
  const messages = observation.messages || [];
  const actionSpace = observation.action_space || [];
  const memory = ai.memory;
  const recent = ai.recent;
  const recentCoverage = ai.recent_coverage;
  const recentCount = recentCoverage?.length ?? (Array.isArray(recent) ? recent.length : 0);
  const uncoveredCount = recentCoverage?.uncovered_length;
  const recentCap = recentCoverage?.cap;
  const recentTruncated = recentCoverage?.truncated;
  const hCovered = recentCoverage?.h_covered_seq;
  const gCovered = recentCoverage?.g_covered_seq;
  const minCovered = recentCoverage?.min_covered_seq;
  const projection = ai.recent_projection || {};
  const coverageLead = !recentCoverage ? "" : recentTruncated > 0
    ? `未覆盖历史共 ${uncoveredCount} 条；按 cap=${recentCap} 只向 Actor 与 gate 展示尾部，截去 ${recentTruncated} 条。`
    : hCovered === gCovered ? "H/G 已同步到同一覆盖点" :
      hCovered > gCovered ? "recent 跟随 G：G 尚未覆盖" :
        "recent 跟随 H：H 尚未覆盖";

  const received = el("div", { class: "received" },
    el("h4", { text: "Actor 收到" }),
    renderMessages(messages, "没有 observation.messages。"),
    el("div", { class: "feedback-block" },
      el("p", { class: "muted small", text: `Memory 随 Actor 输入：${memory ? "已附带" : "未附带 / 空"}` }),
      memory ? renderStatePair(memory, { title: "Actor 收到的 Memory" }) : el("div", { class: "empty-lane", text: "Actor 输入中没有 memory 字段。" }),
    ),
    el("div", { class: "feedback-block" },
      el("p", { class: "muted small", text: `recent transitions：${recentCount} 条` }),
      recentCoverage ? el("div", { class: "feedback-block" },
        el("p", { class: "muted small", text: "recent 覆盖审计" }),
        el("div", { class: "chips" },
          badge(`H cursor=${hCovered}`),
          badge(`G cursor=${gCovered}`),
          badge(`min cursor=${minCovered}`, "actor"),
          badge(`shown=${recentCount}`),
          badge(`uncovered=${uncoveredCount}`),
          badge(`cap=${recentCap}`),
          badge(`truncated=${recentTruncated}`, recentTruncated > 0 ? "incomplete" : ""),
          projection.mode ? badge(`projection=${projection.mode}`) : null,
          projection.before_omitted_count != null ? badge(`before omitted=${projection.before_omitted_count}`) : null,
          (projection.truncated_messages || projection.truncated_chars)
            ? badge(`projection truncated=${projection.truncated_chars || 0} chars`, "incomplete") : null,
        ),
        el("p", { class: "muted small", text: coverageLead }),
        (ai.body_chars_before != null || ai.body_chars_after != null)
          ? el("p", { class: "muted small", text: `模型请求体：${formatNumber(ai.body_chars_before)} → ${formatNumber(ai.body_chars_after)} 字符。canonical trace 未删除。` })
          : null,
      ) : null,
      Array.isArray(recent) && recent.length ? rawDetails("recent 原始内容", recent) : null,
    ),
    el("div", { class: "feedback-block" },
      el("p", { class: "muted small", text: `动作空间：${actionSpace.length || task.initial.action_space_count || 0} 个工具` }),
      el("div", { class: "chips" }, (actionSpace.length ? actionSpace : (task.initial.action_names || []).map((name) => ({ name }))).map((item) => el("span", { class: "chip", text: item.name || "(unnamed)" }))),
    ),
    rawDetails("Actor 完整输入（含任务、observation、action_space、memory、recent）", ai, { tone: "private" }),
  );

  const returned = el("div", { class: "returned" },
    el("h4", { text: "Actor 返回" }),
    actionView(step.action),
    renderDiagnostics(step, task.key),
    el("div", { class: "feedback-block" },
      el("p", { class: "muted small", text: `Actor API 记录：${step.actor_calls?.length || 0} 次` }),
      callList(step.actor_calls || [], task.key),
    ),
  );

  return el("section", { class: "lane actor" },
    el("div", { class: "lane-head" }, el("div", { class: "lane-title" }, el("span", { class: "dot" }), "Actor"), badge("模型决策", "actor")),
    el("div", { class: "lane-grid" }, received, returned),
  );
}

function renderAnswerValue(value) {
  if (value == null) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(4);
  if (typeof value === "object") return stringify(value);
  return String(value);
}

function jevCallsForPhase(step, phase) {
  const calls = step.jev_calls || [];
  return phase === "gate"
    ? calls.filter((call) => call.jev_operation === "trigger" || call.purpose === "compression_check_input")
    : calls.filter((call) => call.jev_operation === "score_goal" || call.purpose === "jev_input");
}

function renderMemoryLane(step, task, phase = "update", role = null) {
  const handoff = phase === "handoff";
  const consumptions = filterRoleRows(step.memory_consumptions || [], role);
  const inputs = filterRoleRows(step.memory_inputs || [], role);
  const candidates = filterRoleRows(step.memory_candidates || [], role);
  const errors = filterRoleRows(step.memory_errors || [], role);
  const calls = filterRoleRows(step.memory_calls || [], role);
  const updateActive = Boolean(inputs.length || candidates.length || errors.length || calls.length);
  if (handoff ? !consumptions.length : !updateActive) return null;

  const label = role ? memoryRoleLabel(role) : "H/G Memory";
  const lane = el("section", { class: "lane memory" });
  lane.append(el("div", { class: "lane-head" },
    el("div", { class: "lane-title" }, el("span", { class: "dot" }),
      handoff ? "Memory Handoff · 上一边界注入" : `${label} · 教师调用与提交`),
    handoff
      ? badge(`${consumptions.length} consumptions`, "memory")
      : badge(`${inputs.length} inputs · ${candidates.length} outputs`, "memory"),
  ));

  if (handoff) {
    lane.append(el("p", { class: "muted small",
      text: "这些记录发生在当前 Actor 调用之前，用来确认上一边界各角色提交的 H/G 是否真正进入 Actor 输入。" }));
    for (const consumption of consumptions) {
      lane.append(el("div", { class: "feedback-block" },
        el("div", { class: "chips" },
          badge(memoryRoleLabel(consumption.role), "memory"),
          badge(consumption.consumed ? "已进入后续 Actor 输入" : "未消费", consumption.consumed ? "ok" : "error"),
        ),
        el("p", { class: "muted small", text: consumption.sample_id || "sample_id 缺失" }),
        metadataKV([
          ["pending_steps_at_consumption", consumption.pending_steps],
          ["covered_through_event_id", consumption.covered_through_event_id],
        ]),
        consumption.actor_memory
          ? renderStatePair(consumption.actor_memory, { title: "消费发生时 Actor 实际收到的 H/G" })
          : el("p", { class: "muted small", text: "这是终止/未消费记录，没有后续 Actor 输入。" }),
        rawDetails("memory_consumption", consumption, { tone: "private" }),
      ));
    }
    return lane;
  }

  const grid = el("div", { class: "lane-grid" });
  const received = el("div", { class: "received" },
    el("h4", { text: `${label} 收到` }),
  );
  if (!inputs.length) {
    received.append(el("div", { class: "empty-lane", text: "该角色本步没有 memory_input trace 行；可能未触发教师，或只有 API/失败记录。" }));
  }
  for (const input of inputs) {
    const nested = input.input || {};
    const pending = input.pending || nested.pending || [];
    const diagnostics = input.diagnostics || nested.diagnostics || {};
    const projection = input.projection || diagnostics.projection || {};
    received.append(el("div", { class: "feedback-block" },
      el("div", { class: "chips" },
        badge(memoryRoleLabel(input.role), "memory"),
        diagnostics.trigger ? badge(`trigger=${diagnostics.trigger}`, "jev") : null,
        input.store ? badge(`store=${input.store}`) : null,
        projection.mode ? badge(`projection=${projection.mode}`) : null,
        projection.pending_mode ? badge(`pending=${projection.pending_mode}`) : null,
        projection.chars_before != null ? badge(`content ${projection.chars_before}→${projection.chars_after}`) : null,
      ),
      renderStatePair(memoryInputState(input), { title: `${memoryRoleLabel(input.role)} 的调用输入 H/G` }),
      input.role === "compress_g"
        ? el("div", {},
            el("p", { class: "muted small", text: input.bootstrap_from_text
              ? "bootstrap_from_text=true：旧 G prose 只作为迁移上下文，predicate evidence 仍只能引用公开 events。"
              : "previous_g_ledger 是上一版 canonical state；previous_g_rendered 是上一轮 Actor 实际看到的文本。" }),
            el("h4", { text: "上一版 canonical G ledger" }),
            renderLedger(input.previous_g_ledger),
            input.previous_g_rendered
              ? textDetails("上一版 Actor rendered G", input.previous_g_rendered)
              : null,
          )
        : null,
      metadataKV([
        ["pending_steps", diagnostics.pending_steps ?? pending.length],
        ["pending_chars", diagnostics.pending_chars],
        ["covered_through_event_id", diagnostics.covered_through_event_id],
        ["covered_event_id", nested.diagnostics?.covered_through_event_id],
        ["role", input.role || nested.role],
        ["body_chars", input.body_chars_before != null || input.body_chars_after != null
          ? `${formatNumber(input.body_chars_before)} → ${formatNumber(input.body_chars_after)}`
          : null],
      ]),
      projection.before_mode || projection.pending_mode || projection.content_ref
        ? el("p", { class: "muted small", text: `投影：before=${projection.before_mode || "—"}；pending=${projection.pending_mode || "—"}；正文来源=${projection.content_ref || "完整 transition"}。` })
        : null,
      el("p", { class: "muted small", text: `Memory 读取的公开事件：${memoryInputEvents(input).length} 条；该角色独立 pending ${pending.length} 条。` }),
      renderEvidenceEvents(memoryInputEvents(input)),
      pending.length ? rawDetails("该角色 pending transitions", pending) : null,
      rawDetails("memory_input", input, { tone: "private" }),
    ));
  }

  const returned = el("div", { class: "returned" },
    el("h4", { text: `${label} 返回` }),
  );
  if (!candidates.length && !errors.length) {
    returned.append(el("div", { class: "empty-lane", text: "该角色本步没有 memory_candidate 或 memory_error。" }));
  }
  for (const candidateRow of candidates) {
    const candidate = candidateRow.candidate || {};
    const commit = candidateRow.commit || {};
    const outcome = commit.outcome || candidateRow.outcome || (candidateRow.valid ? "valid" : "invalid");
    const keepKind = commit.keep_kind || candidateRow.keep_kind;
    returned.append(el("div", { class: "feedback-block" },
      el("div", { class: "chips" },
        badge(memoryRoleLabel(candidateRow.role || candidate.role), "memory"),
        badge(`outcome=${outcome}`, outcome === "invalid" ? "error" : "ok"),
        badge(candidateRow.valid === true ? "校验通过" : "校验未通过", candidateRow.valid === true ? "ok" : "error"),
        keepKind ? badge(keepKind, keepKind === "keep_valid" ? "ok" : "incomplete") : null,
        candidateRow.reason ? badge(candidateRow.reason) : null,
        candidateRow.unresolved_count != null ? badge(`UNRESOLVED=${candidateRow.unresolved_count}`) : null,
        candidateRow.done_count != null ? badge(`DONE=${candidateRow.done_count}`) : null,
        candidateRow.rendered_chars != null ? badge(`rendered_chars=${candidateRow.rendered_chars}`) : null,
        candidateRow.unresolved_chars != null ? badge(`unresolved_chars=${candidateRow.unresolved_chars}`) : null,
        candidateRow.ledger_chars != null ? badge(`ledger_chars=${candidateRow.ledger_chars}`) : null,
        candidateRow.done_compaction && candidateRow.done_compaction !== "none"
          ? badge(`DONE compacted: ${candidateRow.done_compaction}`, "incomplete") : null,
        (candidateRow.normalized || candidate.normalized) ? badge("normalized", "incomplete") : null,
      ),
      renderMemoryActions(candidateRow),
      (candidateRow.normalization_notes || candidate.normalization_notes || []).length
        ? el("p", { class: "muted small", text: `Normalization: ${(candidateRow.normalization_notes || candidate.normalization_notes).join(", ")}` })
        : null,
      (candidateRow.review_flags || []).length
        ? notice("人工审核标记", stringify(candidateRow.review_flags), "incomplete")
        : null,
      candidateRow.role === "compress_g"
        ? textDetails("实际注入 Actor 的 rendered G", candidateRow.rendered_g || "", { open: true })
        : null,
      rawDetails("Memory 原始输出", candidate.raw_output ?? candidateRow.raw_output ?? candidateRow.teacher_g_ledger_raw ?? "", { tone: "private" }),
      commit.event_id ? el("p", { class: "muted small", text: `审计事件：${commit.event_id}` }) : null,
      rawDetails("memory_candidate", candidateRow, { tone: "private" }),
    ));
  }
  for (const error of errors) {
    returned.append(notice("Memory 错误", stringify(error.error || error.diagnostic || error), "danger"));
    returned.append(rawDetails("memory_error", error, { tone: "private" }));
  }
  returned.append(el("p", { class: "muted small", text: `${label} API 记录：${calls.length} 次` }));
  returned.append(callList(calls, task.key));

  grid.append(received, returned);
  lane.append(grid);
  return lane;
}

function boundaryRoleBlock(boundary, short, label) {
  const trigger = boundary[`${short}_trigger`] ?? boundary.trigger ?? "unknown";
  const outcome = boundary[`${short}_outcome`] ?? "not_called";
  const advanced = boundary[`${short}_coverage_advanced`] ?? boundary.pending_cleared;
  const pendingSteps = boundary[`${short}_pending_steps`] ?? boundary.pending_steps;
  const coveredEventId = boundary[`${short}_covered_event_id`];
  const keepKind = boundary[`${short}_keep_kind`];
  const fallbackReason = boundary[`${short}_fallback_reason`];
  const forcedAfterErrors = boundary[`${short}_forced_after_errors`] || [];
  const called = outcome !== "not_called";
  return el("div", { class: "feedback-block" },
    el("div", { class: "chips" },
      badge(label, "memory"),
      badge(`gate=${trigger}`, "jev"),
      badge(`outcome=${outcome}`, outcome === "invalid" ? "error" : called ? "ok" : "incomplete"),
      badge(called ? (advanced ? "该角色游标推进" : "该角色游标保留") : "本步未调用教师",
        called ? (advanced ? "ok" : "incomplete") : ""),
      keepKind ? badge(keepKind, keepKind === "keep_valid" ? "ok" : "incomplete") : null,
      fallbackReason ? badge(`fallback=${fallbackReason}`, "incomplete") : null,
      badge(`pending_steps=${pendingSteps ?? "—"}`),
      coveredEventId ? badge(`covered=${coveredEventId}`) : null,
    ),
    el("p", { class: "muted small", text: called
      ? "该角色只有在校验通过（WRITE 或 KEEP）时推进自己的 coverage cursor；invalid 不推进，也不伪装成 KEEP。"
      : "not_called 不是 KEEP，也没有教师输出；另一侧的提交不能代替这一侧。" }),
    fallbackReason
      ? notice("Gate 兜底触发", forcedAfterErrors.length
        ? `连续错误 ${forcedAfterErrors.join(" → ")}；本角色改为确定性 flush，未伪造概率或 KEEP。`
        : "请求体护栏触发；本角色改为确定性 flush，教师读取去重后的完整 pending。", "warning")
      : null,
  );
}

function renderBoundaryLane(step) {
  const boundaries = step.memory_boundaries || [];
  if (!boundaries.length) return null;
  const lane = el("section", { class: "lane memory" });
  lane.append(el("div", { class: "lane-head" },
    el("div", { class: "lane-title" }, el("span", { class: "dot" }), "Coverage Boundary · H/G 独立游标"),
    badge(`${boundaries.length} boundary rows`, "memory"),
  ));
  lane.append(el("p", { class: "muted small",
    text: "H 与 G 的 pending 是两条可重叠的事件流，不是同一个共享队列；两侧 gate、teacher、outcome 和 coverage cursor 分别记录。" }));
  for (const boundary of boundaries) {
    lane.append(boundaryRoleBlock(boundary, "h", "COMPRESS_H"));
    lane.append(boundaryRoleBlock(boundary, "g", "COMPRESS_G"));
    lane.append(rawDetails("memory_boundary", boundary, { tone: "private" }));
  }
  return lane;
}

function renderJevLane(step, task, phase = "gate", role = null) {
  const gate = phase === "gate";
  const inputs = filterRoleRows(gate ? (step.compression_inputs || []) : (step.jev_inputs || []), role);
  const decisions = filterRoleRows(gate ? (step.compression_decisions || []) : [], role);
  const results = filterRoleRows(gate ? [] : (step.jev_results || []), role);
  const calls = filterRoleRows(jevCallsForPhase(step, phase), role);
  if (!inputs.length && !decisions.length && !results.length && !calls.length) return null;

  const lane = el("section", { class: "lane jev" });
  lane.append(el("div", { class: "lane-head" },
    el("div", { class: "lane-title" }, el("span", { class: "dot" }),
      gate ? `Jev Gate · ${role ? memoryRoleLabel(role) : "压缩判断"}` : "Jev G-score · Memory 后诊断"),
    gate
      ? badge(`${decisions.length} decisions · ${inputs.length} checks`, "jev")
      : badge(`${results.length} results`, "jev"),
  ));

  const grid = el("div", { class: "lane-grid" });
  const received = el("div", { class: "received" },
    el("h4", { text: gate ? "Jev Gate 收到" : "Jev G-score 收到" }),
  );
  if (gate) {
    if (!inputs.length) {
      received.append(el("div", { class: "empty-lane", text: "本边界没有调用 Jev gate；下方是 interval、terminal 或等待状态产生的边界决策。" }));
    }
    for (const input of inputs) {
      const projection = input.projection || input.diagnostics?.projection || {};
      received.append(el("div", { class: "feedback-block" },
        el("div", { class: "chips" },
          badge("Jev operation · judge_compression（gate）", "jev"),
          role ? badge(memoryRoleLabel(role)) : null,
          projection.mode ? badge(`projection=${projection.mode}`) : null,
          input.body_chars_before != null || input.body_chars_after != null
            ? badge(`body ${formatNumber(input.body_chars_before)}→${formatNumber(input.body_chars_after)}`)
            : null),
        el("p", { class: "muted small", text: "该角色只读取自己的 pending 事件流；判断完成后立即进入同角色 teacher 调用。" }),
        projection.degradation_notes?.length
          ? notice("请求体护栏降级", projection.degradation_notes.join("；"), "incomplete")
          : null,
        projection.duplicate_result_omitted_count
          ? el("p", { class: "muted small", text: `observation 与末条 pending.result 重复，已只保留 observation；省略 ${projection.duplicate_result_omitted_count} 份。` })
          : null,
        input.memory ? renderStatePair(input.memory, { title: "gate 判断时的 H/G" }) : null,
        Array.isArray(input.recent) && input.recent.length
          ? rawDetails(`gate 读取的 pending transitions · ${input.recent.length}`, input.recent)
          : null,
        rawDetails("compression_check_input", input, { tone: "private" }),
      ));
    }
  } else {
    if (!inputs.length) {
      received.append(el("div", { class: "empty-lane", text: "本步没有 jev_input；下方是已有 G-score 返回记录。" }));
    }
    for (const input of inputs) {
      received.append(el("div", { class: "feedback-block" },
        el("div", { class: "chips" },
          badge("Jev operation · score_goal（G 诊断）", "jev"),
          input.role ? badge(input.role) : null,
        ),
        el("p", { class: "muted small", text: "Jev 输入的候选人 G：" }),
        el("div", { class: "state-text context-text", text: input.candidate_g || "未设置" }),
        el("p", { class: "muted small", text: `随 Jev 输入的事件：${input.events?.length || 0} 条` }),
        renderEvidenceEvents(input.events || []),
        rawDetails("jev_input", input, { tone: "private" }),
      ));
    }
  }

  const returned = el("div", { class: "returned" },
    el("h4", { text: gate ? "Jev Gate 返回" : "Jev G-score 返回" }),
  );
  if (gate) {
    if (!decisions.length) {
      returned.append(el("div", { class: "empty-lane", text: "本步没有 compression_decision。" }));
    }
    for (const decision of decisions) {
      const tone = decision.compress ? "incomplete" : "ok";
      returned.append(el("div", { class: "feedback-block" },
        el("div", { class: "chips" },
          badge(decision.compress ? "决定压缩" : "暂不压缩", tone),
          decision.probability != null ? badge(`p=${decision.probability}`) : null,
          decision.threshold != null ? badge(`threshold=${decision.threshold}`) : null,
          decision.error ? badge(`error=${decision.error}`, "error") : null,
          decision.fallback_reason ? badge(`fallback=${decision.fallback_reason}`, "incomplete") : null,
          decision.body_guard_over_limit ? badge("body guard over limit", "error") : null,
        ),
        metadataKV([
          ["policy", decision.policy],
          ["role", decision.role],
          ["reason", decision.reason],
          ["pending_steps", decision.pending_steps],
          ["pending_chars", decision.pending_chars],
          ["covered_through_event_id", decision.covered_through_event_id],
          ["fallback_reason", decision.fallback_reason],
          ["forced_after_errors", Array.isArray(decision.forced_after_errors)
            ? decision.forced_after_errors.join(", ") : decision.forced_after_errors],
          ["body_chars", decision.body_chars_before != null || decision.body_chars_after != null
            ? `${formatNumber(decision.body_chars_before)} → ${formatNumber(decision.body_chars_after)}` : null],
          ["prompt_version", decision.prompt_version],
        ]),
        rawDetails("compression_decision", decision),
      ));
    }
  } else {
    if (!results.length) {
      returned.append(el("div", { class: "empty-lane", text: "本步没有 jev_result。" }));
    }
    for (const row of results) {
      const result = row.result || {};
      returned.append(el("div", { class: "feedback-block" },
        el("div", { class: "chips" },
          badge("score_goal", "jev"),
          row.role ? badge(row.role) : null,
          result.model ? badge(result.model, "jev") : null,
        ),
        el("dl", { class: "kv" }, Object.entries(result.answers || {}).map(([key, value]) => [
          el("dt", { text: key }),
          el("dd", { text: renderAnswerValue(value?.noul ?? value?.probability ?? value?.answer ?? value) }),
        ]).flat()),
        result.usage ? metadataKV([["usage", stringify(result.usage)]]) : null,
        rawDetails("jev_result", row, { tone: "private" }),
      ));
    }
  }
  if (calls.length) {
    returned.append(el("p", { class: "muted small", text: `Jev API 记录：${calls.length} 次` }));
    returned.append(callList(calls, task.key));
  }

  grid.append(received, returned);
  lane.append(grid);
  return lane;
}

function renderStep(step, task) {
  const card = el("article", { class: "step-card", id: `attempt-${step.attempt ?? "legacy"}-step-${step.step}` });
  card.append(
    el("div", { class: "step-number", text: String(step.step) }),
    el("div", { class: "step-head" },
      el("div", {},
        el("h3", { text: `${step.attempt != null ? `Attempt ${step.attempt} · ` : ""}Step ${step.step} · ${step.label}` }),
        el("p", { text: step.actor_input?._source_line != null
          ? `source line ${step.actor_input._source_line} · trace 事件 ${step.timeline?.length || 0} 行`
          : `归档调用 ${step.timeline?.length || 0} 个 · 每个文件保留该次请求与响应` }),
      ),
      el("div", { class: "step-badges" },
        step.attempt != null ? badge(`attempt ${step.attempt}`) : null,
        badge(step.action ? "Actor 已返回动作" : "Actor 未返回动作", step.action ? "actor" : "error"),
        badge(`API ${(step.actor_calls?.length || 0) + (step.memory_calls?.length || 0) + (step.jev_calls?.length || 0)}`),
        step.has_memory_activity ? badge("Memory", "memory") : null,
        step.has_jev_activity ? badge("Jev", "jev") : null,
      ),
    ),
    el("p", { class: "muted small", text: "真实执行顺序：Memory Handoff（若上一边界有提交）→ Actor → Environment → H Gate → H Teacher → G Gate → G Teacher → H/G Coverage Boundary → Jev G-score（若 G 写入）。" }),
    renderMemoryLane(step, task, "handoff"),
    renderActorLane(step, task),
    el("section", { class: "lane env" },
      el("div", { class: "lane-head" }, el("div", { class: "lane-title" }, el("span", { class: "dot" }), "Environment"), badge("动作反馈", "incomplete")),
      renderEnvironmentResult(step),
    ),
    renderJevLane(step, task, "gate", "compress_h"),
    renderMemoryLane(step, task, "update", "compress_h"),
    renderJevLane(step, task, "gate", "compress_g"),
    renderMemoryLane(step, task, "update", "compress_g"),
    renderBoundaryLane(step),
    renderJevLane(step, task, "score", "compress_g"),
    rawDetails("本步全部 trace 行", step.timeline || [], { tone: "private" }),
  );
  return card;
}

function renderHero(task) {
  const hero = el("section", { class: "task-hero card" });
  hero.append(el("div", { class: "task-hero-top" },
    el("div", {},
      el("p", { class: "eyebrow", text: "TASK" }),
      el("h2", { class: "task-title", text: task.instruction || "(任务指令缺失)" }),
      el("div", { class: "task-id", text: task.task_id || task.key }),
    ),
    el("div", { class: "hero-badges" },
      badge(STATUS_LABELS[task.status] || task.status, task.status),
      badge(task.status_detail || "unknown", task.status === "error" ? "error" : ""),
    ),
  ));
  hero.append(el("div", { class: "task-facts" },
    el("span", {}, "领域 ", el("strong", { text: (task.domains || []).join(", ") || "—" })),
    el("span", {}, "场景 ", el("strong", { text: task.scenario || "—" })),
    el("span", {}, "操作 ", el("strong", { text: (task.intent_operations || []).join(", ") || "—" })),
    el("span", {}, "步数 ", el("strong", { text: formatNumber(task.step_count) })),
    task.attempt_count ? el("span", {}, "尝试 ", el("strong", { text: formatNumber(task.attempt_count) })) : null,
    el("span", {}, "API ", el("strong", { text: formatNumber(task.call_count) })),
    el("span", {}, "公开事件 ", el("strong", { text: formatNumber(task.public_event_count) })),
  ));
  return hero;
}

function renderInitialSection(task) {
  const section = el("section", { class: "viewer-section card" });
  section.append(el("div", { class: "section-head" },
    el("div", {}, el("p", { class: "eyebrow", text: "STARTING POINT" }), el("h2", { text: "任务与初始数据状态" }), el("p", { text: "先看 Agent 一开始收到的任务、上下文、环境消息和动作空间，再看初始 CSV 快照。" })),
    badge("Initial", "public"),
  ));

  const grid = el("div", { class: "initial-grid" });
  const messages = task.initial?.observation_messages || [];
  const left = el("div", { class: "subcard" },
    el("h3", {}, "初始 observation", badge(`${messages.length} 条`, "raw")),
    renderMessages(messages, "没有记录初始 observation messages。"),
    rawDetails("初始 observation", task.initial || {}),
  );
  const context = task.initial?.task?.public_context || task.public_context || {};
  const right = el("div", { class: "subcard" },
    el("h3", {}, "公开上下文", badge("public_context", "public")),
    Object.keys(context).length
      ? el("dl", { class: "kv" }, Object.entries(context).map(([key, value]) => [el("dt", { text: key }), el("dd", { text: stringify(value) })]).flat())
      : el("p", { class: "muted", text: "没有公开上下文。" }),
    el("div", { class: "feedback-block" },
      el("h4", { text: `动作空间 · ${task.initial?.action_space_count || 0} 个` }),
      el("div", { class: "chips" }, (task.initial?.action_names || []).map((name) => el("span", { class: "chip", text: name }))),
    ),
  );
  grid.append(left, right);
  section.append(grid);

  const actorInput = task.steps?.[0]?.actor_input;
  if (actorInput) section.append(rawDetails("首个 Actor 完整输入（包含完整 action_space schema）", actorInput, { tone: "private" }));

  section.append(el("div", { class: "section-head subsection-head" },
    el("div", {}, el("h3", { text: "初始 CSV 数据" }), el("p", { text: "这里是 WorkBench 的固定初始快照。每一步数据库如何变化，以该步 ACTION 与 STEP_RESULT 为准；viewer 不伪造中间数据库差异。" })),
    badge("只读快照", "public"),
  ));
  const dataHost = el("div");
  section.append(dataHost);
  renderDataExplorer(dataHost, task);
  return section;
}

function renderDataExplorer(host, task) {
  state.dataContainer = host;
  clear(host);
  const tables = task.initial_tables || [];
  if (!tables.length) {
    host.append(notice("没有可用的初始 CSV 表", "当前运行无法定位 pinned WorkBench 数据；这不表示任务没有初始状态。", "warning"));
    return;
  }

  state.dataTableKey = state.dataTableKey && tables.some((item) => item.table_key === state.dataTableKey)
    ? state.dataTableKey
    : tables[0].table_key;
  state.dataOffset = 0;
  state.dataQuery = "";

  const tabs = el("div", { class: "data-tabs" });
  const toolbar = el("div", { class: "data-toolbar" });
  const input = el("input", { type: "search", placeholder: "在当前初始表中搜索任意字段…", value: state.dataQuery });
  const searchButton = el("button", { class: "button primary", type: "submit", text: "搜索" });
  const form = el("form", { class: "data-toolbar" }, input, searchButton);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    state.dataQuery = input.value.trim();
    state.dataOffset = 0;
    loadTable();
  });
  const tableHost = el("div", { class: "table-wrap" }, el("p", { class: "muted table-message", text: "正在读取 CSV…" }));
  const footer = el("div", { class: "table-foot" });

  function renderTabs() {
    clear(tabs);
    for (const table of tables) {
      const button = el("button", { class: `data-tab ${table.table_key === state.dataTableKey ? "active" : ""}`, type: "button", text: `${table.label} · ${formatNumber(table.row_count)}` });
      button.addEventListener("click", () => {
        if (state.dataTableKey === table.table_key) return;
        state.dataTableKey = table.table_key;
        state.dataOffset = 0;
        state.dataQuery = "";
        input.value = "";
        renderTabs();
        loadTable();
      });
      tabs.append(button);
    }
  }

  async function loadTable() {
    if (state.dataLoading) return;
    state.dataLoading = true;
    tableHost.replaceChildren(el("p", { class: "muted table-message", text: "正在读取 CSV…" }));
    try {
      const params = new URLSearchParams({ offset: String(state.dataOffset), limit: "50", q: state.dataQuery });
      const data = await fetchJSON(`/api/task/${encodeURIComponent(task.key)}/data/${encodeURIComponent(state.dataTableKey)}?${params}`);
      const table = el("table");
      table.append(el("thead", {}, el("tr", {}, data.columns.map((column) => el("th", { text: column })))));
      const tbody = el("tbody");
      for (const row of data.rows) {
        tbody.append(el("tr", {}, data.columns.map((column) => el("td", { text: row[column] ?? "" }))));
      }
      table.append(tbody);
      tableHost.replaceChildren(table);
      clear(footer);
      footer.append(
        el("span", { text: `${data.label} · 显示 ${data.offset + (data.rows.length ? 1 : 0)}–${data.offset + data.rows.length} / ${data.total}${data.has_more ? "（还有更多）" : ""}` }),
        el("div", { class: "chips" },
          el("button", { class: "button", type: "button", text: "上一页", disabled: state.dataOffset === 0 }),
          el("button", { class: "button", type: "button", text: "下一页", disabled: !data.has_more }),
        ),
      );
      const [prev, next] = footer.querySelectorAll("button");
      prev.addEventListener("click", () => { state.dataOffset = Math.max(0, state.dataOffset - 50); loadTable(); });
      next.addEventListener("click", () => { state.dataOffset += 50; loadTable(); });
      footer.append(el("p", { class: "muted small table-warning", text: data.warning || "" }));
    } catch (error) {
      tableHost.replaceChildren(notice("初始表读取失败", error.message, "danger"));
    } finally {
      state.dataLoading = false;
    }
  }

  renderTabs();
  host.append(tabs, form, tableHost, footer);
  loadTable();
}

function renderTimeline(task) {
  const section = el("section", {});
  section.append(el("div", { class: "section-head" },
    el("div", {}, el("p", { class: "eyebrow", text: "WORKFLOW" }), el("h2", { text: "完整多步工作流" }), el("p", { text: "每一步按 Actor 收到 → Actor 返回 → 环境反馈 → Memory → Jev / 压缩顺序展开。未记录的环节会明确标出。" })),
    badge(`${task.steps?.length || 0} steps`, "actor"),
  ));
  const timeline = el("div", { class: "timeline" });
  if (!task.steps?.length) {
    timeline.append(notice("没有可展开的步骤", "该任务没有任何带 step 的 trace 行。请查看下方错误与原始来源。", "warning"));
  } else {
    for (const step of task.steps) timeline.append(renderStep(step, task));
  }
  section.append(timeline);

  if (task.errors?.length) {
    section.append(notice("源文件读取问题", task.errors.map((error) => `${error.path}:${error.line ?? "?"} ${error.error}`).join("；"), "danger"));
  }
  return section;
}

function renderFinal(task) {
  const section = el("section", { class: "viewer-section card final-card" });
  section.append(el("div", { class: "section-head" },
    el("div", {}, el("p", { class: "eyebrow", text: "OUTCOME" }), el("h2", { text: "结局与私有评测" }), el("p", { text: "公开轨迹到这里结束。私有评测单独标记，不混入 Actor/Memory 的公开证据。" })),
    badge(task.status, task.status),
  ));
  const grid = el("div", { class: "final-grid" });
  const outcome = el("div", { class: "panel" },
    el("h3", {}, "工作流结局", badge(task.final?.stop || "unknown", task.final?.stop === "finish" ? "completed" : task.final?.stop === "error" ? "error" : "")),
  );
  if (task.final?.finish_action) {
    outcome.append(actionView(task.final.finish_action));
  } else if (task.final?.runtime_error) {
    outcome.append(notice("运行在此中断", task.final.runtime_error.error || "runtime_error", "danger"));
    outcome.append(rawDetails("最终 runtime_error", task.final.runtime_error, { tone: "private" }));
  } else {
    outcome.append(el("p", { class: "muted", text: "没有 finish，也没有 runtime_error；该轨迹可能不完整。" }));
  }
  grid.append(outcome);

  const privatePanel = el("div", { class: "panel private-panel" },
    el("h3", {}, "私有评测", badge("private", "private")),
    task.private_evaluation && Object.keys(task.private_evaluation).length
      ? rawDetails("private-evaluation/result.json", task.private_evaluation, { tone: "private", open: false })
      : el("p", { class: "muted", text: "没有私有评测结果文件。" }),
  );
  grid.append(privatePanel);

  if (task.nodes?.length) {
    const nodes = el("div", { class: "panel full" },
      el("h3", {}, "公开 Memory 节点 / 切点", badge(`${task.nodes.length}`, "memory")),
      el("div", { class: "call-list" }, task.nodes.map((node) => el("div", { class: "call-row static-row" },
        badge(node.reason || "node", "memory"),
        el("span", { class: "call-main" },
          el("strong", { text: `cut_sequence=${node.cut_sequence ?? "—"} · ${node.cut_event_id || "—"}` }),
          el("span", { text: node.note || node.description || "Memory 节点切点记录" }),
        ),
        el("span", { class: "call-count", text: "节点" }),
      ))),
      rawDetails("nodes.json", task.nodes, { tone: "private" }),
    );
    grid.append(nodes);
  }

  if (task.calls?.length) {
    const calls = el("div", { class: "panel full" },
      el("h3", {}, "全部 API 调用", badge(`${task.calls.length}`, "actor")),
      callList(task.calls, task.key),
    );
    grid.append(calls);
  }
  section.append(grid);
  return section;
}

function capabilityNotices(task) {
  const list = [];
  const runActivity = state.run?.activity || {};
  const cfg = state.run?.config || {};

  if (!task.has_memory_activity) {
    const title = "本运行未产生 Memory 活动";
    const detail = cfg.memory_configured && runActivity.memory_task_count === 0
      ? "本批 trace 没有任何 memory_input/memory_candidate/memory_error 或 memory API 记录；对这批轨迹而言等同未启用 Memory。配置模板里可能有 Memory 段，但页面不会把空值当作一次成功调用。"
      : "该任务的 trace 没有 Memory 输入、候选或调用记录；下方每一步都会单独标出。";
    list.push(notice(title, detail, cfg.memory_configured ? "warning" : "info"));
  }
  if (!task.has_jev_activity) {
    const title = "本运行未产生 Jev / 压缩活动";
    const detail = cfg.jev_configured && runActivity.jev_task_count === 0
      ? "本批 trace 没有 compression_check_input、compression_decision、jev_input、jev_result 或 Jev API 调用；对这批轨迹而言等同未启用 Jev。页面不会补造概率或压缩决定。"
      : "该任务没有 Jev 或压缩 trace；下方每一步都会显示“本步无记录”。";
    list.push(notice(title, detail, cfg.jev_configured ? "warning" : "info"));
  }
  return list;
}

function renderTask(task) {
  const view = document.querySelector("#task-view");
  clear(view);
  view.hidden = false;
  document.querySelector("#empty-state").hidden = true;
  view.append(renderHero(task));
  for (const item of capabilityNotices(task)) view.append(item);
  view.append(renderInitialSection(task));
  view.append(renderTimeline(task));
  view.append(renderFinal(task));
}

function renderRun(run) {
  state.run = run;
  const counts = run.status_counts || {};
  const header = document.querySelector("#run-header");
  clear(header);
  header.append(badge(run.run_id), badge(`${run.task_count} 题`), badge(`完成 ${counts.completed || 0}`, "completed"), badge(`错误 ${counts.error || 0}`, "error"));

  const summary = document.querySelector("#run-summary");
  clear(summary);
  summary.append(
    el("p", { class: "eyebrow", text: "RUN" }),
    el("h2", { text: run.run_id }),
    el("p", { class: "muted small", text: `${run.config?.benchmark || "unknown benchmark"} · ${run.config?.method || "unknown method"} · actor ${run.config?.actor_model || "—"}` }),
    el("div", { class: "summary-grid" },
      stat(run.task_count, "任务"),
      stat(counts.completed || 0, "完成"),
      stat(counts.error || 0, "错误"),
      stat(run.activity?.memory_task_count || 0, "有 Memory"),
      stat(run.activity?.jev_task_count || 0, "有 Jev"),
      stat(run.config?.max_steps || "—", "最大步数"),
    ),
    rawDetails("运行配置与来源边界", {
      layout: run.layout,
      config: run.config,
      activity: run.activity,
      source: run.source,
      initial_tables: run.initial_tables,
    }),
  );

  const domainSelect = document.querySelector("#domain-filter");
  const domains = [...new Set(run.tasks.flatMap((task) => task.domains || []))].sort();
  for (const domain of domains) domainSelect.append(el("option", { value: domain, text: domain }));
  renderTaskList();
}

function stat(value, label) {
  return el("div", { class: "summary-stat" }, el("strong", { text: formatNumber(value) }), el("span", { text: label }));
}

function renderTaskList() {
  const container = document.querySelector("#task-list");
  const countNode = document.querySelector("#task-result-count");
  if (!state.run) return;
  const query = document.querySelector("#task-search").value.trim().toLowerCase();
  const status = document.querySelector("#status-filter").value;
  const domain = document.querySelector("#domain-filter").value;
  const tasks = state.run.tasks.filter((task) => {
    if (status && task.status !== status) return false;
    if (domain && !(task.domains || []).includes(domain)) return false;
    if (!query) return true;
    const haystack = [task.key, task.task_id, task.instruction, task.status_detail, ...(task.domains || [])].join(" ").toLowerCase();
    return haystack.includes(query);
  });
  clear(container);
  countNode.textContent = `${tasks.length} / ${state.run.task_count}`;
  for (const task of tasks) {
    const button = el("button", { class: `task-item ${task.key === state.selectedKey ? "active" : ""}`, type: "button" },
      el("div", { class: "task-item-top" },
        el("span", { class: "task-key", text: task.key }),
        badge(STATUS_LABELS[task.status] || task.status, task.status),
      ),
      el("div", { class: "task-instruction", text: task.instruction || "(无 instruction)" }),
      el("div", { class: "task-meta" },
        el("span", { text: `${task.step_count} steps` }),
        el("span", { text: `${task.call_count} API` }),
        ...(task.domains || []).map((value) => el("span", { class: "domain-tag", text: value })),
      ),
    );
    button.addEventListener("click", () => selectTask(task.key));
    container.append(button);
  }
  if (!tasks.length) container.append(el("p", { class: "muted small", text: "没有匹配的任务。" }));
}

async function selectTask(taskKey, { updateHash = true } = {}) {
  const version = ++state.requestVersion;
  state.selectedKey = taskKey;
  state.dataTableKey = null;
  state.dataOffset = 0;
  state.dataQuery = "";
  renderTaskList();
  const view = document.querySelector("#task-view");
  view.hidden = false;
  document.querySelector("#empty-state").hidden = true;
  clear(view);
  view.append(notice("正在读取任务", `${taskKey} 的 trace、API 索引和初始表…`, "info"));
  if (updateHash) history.replaceState(null, "", `#${encodeURIComponent(taskKey)}`);
  try {
    const task = await fetchJSON(`/api/task/${encodeURIComponent(taskKey)}`);
    if (version !== state.requestVersion) return;
    state.task = task;
    renderTask(task);
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (error) {
    if (version !== state.requestVersion) return;
    clear(view);
    view.append(el("div", { class: "error-state" }, el("h2", { text: "任务加载失败" }), el("p", { text: error.message })));
  }
}

async function fetchJSON(url) {
  const response = await fetch(url, { headers: { Accept: "application/json" }, cache: "no-store" });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      detail = payload.error || detail;
    } catch {
      // Keep HTTP status.
    }
    throw new Error(detail);
  }
  return response.json();
}

function reasoningValues(value, path = "response", result = []) {
  if (Array.isArray(value)) {
    value.forEach((item, index) => reasoningValues(item, `${path}[${index}]`, result));
  } else if (value && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      if (key.toLowerCase() === "reasoning" || (key === "type" && item === "reasoning")) {
        result.push({ path: `${path}.${key}`, value: item });
      }
      reasoningValues(item, `${path}.${key}`, result);
    }
  }
  return result;
}

async function openApiCall(taskKey, callKey) {
  const dialog = document.querySelector("#api-dialog");
  document.querySelector("#api-dialog-title").textContent = callKey;
  const body = document.querySelector("#api-dialog-body");
  clear(body);
  body.append(el("p", { class: "muted", text: "正在读取原始 API 记录…" }));
  if (!dialog.open) dialog.showModal();
  try {
    const call = await fetchJSON(`/api/task/${encodeURIComponent(taskKey)}/api/${encodeURIComponent(callKey)}`);
    clear(body);
    body.append(el("div", { class: "api-note", text: "本区包含原始 API 请求、响应与解析诊断。它们默认是私有调试材料，不是公开轨迹证据；reasoning 也不能作为 Memory evidence_ids 的来源。" }));
    body.append(el("section", { class: "api-section" },
      el("h3", {}, "调用元数据", badge(call.role || "api", call.role === "memory" ? "memory" : call.role === "jev" ? "jev" : "actor")),
      metadataKV([
        ["call_key", call.call_key],
        ["role / purpose", `${call.role || "—"} / ${call.purpose || "—"}`],
        ["memory call role", call.memory_call_role],
        ["Jev operation", call.jev_operation],
        ["collection stage", call.stage],
        ["step / attempt", `${call.step ?? "—"} / ${call.attempt ?? "—"}`],
        ["state", call.state],
        ["repair", call.repair ? "yes · 离线修复，不改变在线消费" : null],
        ["latency", call.latency_seconds != null ? `${call.latency_seconds}s` : null],
        ["started_at", call.started_at],
        ["tokens", call.tokens ? stringify(call.tokens) : null],
        ["projection", call.projection ? stringify(call.projection) : null],
        ["body_chars", call.body_chars_before != null || call.body_chars_after != null
          ? `${formatNumber(call.body_chars_before)} → ${formatNumber(call.body_chars_after)}` : null],
      ]),
      rawDetails("API 记录全量（已脱敏）", call, { tone: "private" }),
    ));
    const requestBody = call.request?.body ?? call.request;
    body.append(el("section", { class: "api-section" },
      el("h3", {}, "请求", badge("Input", "input")),
      requestBody ? textDetails("展开完整请求正文", stringify(requestBody)) : el("p", { class: "muted", text: "没有请求正文。" }),
    ));
    const responseBody = call.response?.body_json ?? call.response?.body_text ?? call.response?.raw ?? call.response;
    body.append(el("section", { class: "api-section" },
      el("h3", {}, "HTTP 原始响应", badge("Raw", "raw")),
      metadataKV([["http_status", call.response?.http_status], ["truncated", call.response?.truncated ?? call.response?.body_truncated]]),
      responseBody != null ? textDetails("展开完整 HTTP 响应", prettyMaybeJSON(responseBody)) : el("p", { class: "muted", text: "没有响应正文。" }),
    ));
    const reasoning = reasoningValues(call.response?.body_json || call.response?.body_text || null);
    if (reasoning.length) {
      body.append(el("section", { class: "api-section" },
        el("h3", {}, "Reasoning（私有）", badge("默认折叠", "private")),
        el("p", { class: "muted small", text: "以下内容只用于定位输出协议问题，不属于公开事件，也不自动成为 Memory 证据。" }),
        reasoning.map((item) => textDetails(item.path, typeof item.value === "string" ? item.value : stringify(item.value))),
      ));
    }
    body.append(el("section", { class: "api-section" },
      el("h3", {}, "提取与解析", badge("Parsed", "ok")),
      call.extracted_text != null ? textDetails("extracted_text", call.extracted_text, { open: true }) : el("p", { class: "muted", text: "没有 extracted_text。" }),
      call.filtered_text != null ? rawDetails("filtered_text", call.filtered_text) : null,
      call.json_parse != null ? rawDetails("json_parse", call.json_parse) : null,
      call.response_parse != null ? rawDetails("response_parse", call.response_parse) : null,
      call.parsed_result != null ? rawDetails("parsed_result", call.parsed_result) : null,
      call.extracted_json != null ? rawDetails("extracted_json", call.extracted_json) : null,
      call.commit != null ? rawDetails("commit · 写入 / KEEP / invalid 与消费状态", call.commit) : null,
    ));
  } catch (error) {
    clear(body);
    body.append(notice("API 记录读取失败", error.message, "danger"));
  }
}

async function boot() {
  document.querySelector("#task-search").addEventListener("input", renderTaskList);
  document.querySelector("#status-filter").addEventListener("change", renderTaskList);
  document.querySelector("#domain-filter").addEventListener("change", renderTaskList);
  document.querySelector("#api-dialog-close").addEventListener("click", () => document.querySelector("#api-dialog").close());
  document.querySelector("#api-dialog").addEventListener("click", (event) => {
    if (event.target === event.currentTarget) event.currentTarget.close();
  });
  try {
    const run = await fetchJSON("/api/run");
    renderRun(run);
    const hashKey = decodeURIComponent(location.hash.slice(1));
    const initial = run.tasks.some((task) => task.key === hashKey) ? hashKey : null;
    if (initial) selectTask(initial, { updateHash: false });
  } catch (error) {
    const summary = document.querySelector("#run-summary");
    clear(summary);
    summary.append(el("div", { class: "error-state" }, el("h2", { text: "运行索引加载失败" }), el("p", { text: error.message })));
  }
}

boot();
