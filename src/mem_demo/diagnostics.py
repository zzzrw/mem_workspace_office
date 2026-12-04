"""Allowlisted generation-failure context; never retain reasoning or HTTP headers."""
from __future__ import annotations

from typing import Any

TEXT_LIMIT = 4096


class ResponseFailure(ValueError):
    def __init__(self, diagnostic: dict[str, Any]):
        self.diagnostic = diagnostic
        super().__init__(diagnostic["code"])


def _label(value, allowed):
    return value if isinstance(value, str) and value in allowed else "other"


def response_context(response: dict[str, Any], api_format: str) -> dict[str, Any]:
    """Only explicitly selected metadata and final assistant text may enter a failure."""
    result = {"api_format": api_format}
    usage = response.get("usage")
    if isinstance(usage, dict):
        result["usage"] = {k: usage[k] for k in
                           ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens")
                           if type(usage.get(k)) is int and usage[k] >= 0}
    texts = []
    if api_format == "responses":
        result["response_status"] = _label(response.get("status"), {"completed", "incomplete", "failed", "cancelled", "queued", "in_progress"})
        result["provider_error_present"] = bool(response.get("error"))
        incomplete = response.get("incomplete_details")
        if isinstance(incomplete, dict):
            result["incomplete_reason"] = _label(incomplete.get("reason"), {"max_output_tokens", "content_filter"})
        output = response.get("output")
        if isinstance(output, list):
            result["output_count"] = len(output)
            result["output_types"] = [_label(x.get("type"), {"reasoning", "message", "function_call"})
                                      if isinstance(x, dict) else "invalid_item" for x in output[:16]]
            for item in output[:16]:
                if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
                    continue
                content = item.get("content")
                if isinstance(content, list):
                    texts.extend(part["text"] for part in content[:32]
                                 if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str))
    else:
        choices = response.get("choices")
        if isinstance(choices, list):
            result["choice_count"] = len(choices)
            if choices and isinstance(choices[0], dict):
                choice = choices[0]
                result["finish_reason"] = _label(choice.get("finish_reason"), {"stop", "length", "tool_calls", "function_call", "content_filter"})
                message = choice.get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    texts.append(message["content"])
    # Redaction and truncation happen in generation_failure, before persistence.
    if texts:
        result["assistant_text"] = "\n".join(texts)
    return result


def generation_failure(*, role, stage, code, context, secrets=(), detail=None, **extra):
    result = {"role": role, "stage": stage, "code": code, **context, **extra}
    if detail is not None:
        result["detail"] = detail
    text = result.pop("assistant_text", None)
    if text is not None:
        for secret in secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        result["assistant_text_chars"] = len(text)
        result["assistant_text_truncated"] = len(text) > TEXT_LIMIT
        result["assistant_text"] = text[:TEXT_LIMIT]
    return ResponseFailure(result)
