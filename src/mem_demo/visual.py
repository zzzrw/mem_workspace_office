"""Run-scoped image artifacts and optional, role-specific request projection."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


def filter_visual_metadata(value, *, disabled=False):
    """Optionally omit visual metadata without altering ordinary text/tool data."""
    if isinstance(value, dict):
        return {key: filter_visual_metadata(item, disabled=disabled) for key, item in value.items()
                if not (disabled and key in {"attachments", "before_attachments", "result_attachments", "visual_evidence"})}
    if isinstance(value, list):
        return [filter_visual_metadata(item, disabled=disabled) for item in value]
    return deepcopy(value)


@dataclass(frozen=True)
class VisualInputPolicy:
    mode: str = "metadata_only"
    supports_vision: bool = False
    vision_format: str = "chat_content_parts"
    max_images_per_call: int = 1
    max_images_per_task: int = 12
    max_bytes_per_image: int = 1_500_000
    image_detail: str = "low"
    selection_roles: tuple[str, ...] = (
        "visual-state-change", "form-after-submit", "failure-evidence", "layout-dependent")

    def __post_init__(self):
        if self.mode not in {"disabled", "metadata_only", "current_only", "current_image", "selected_images"}:
            raise ValueError("unsupported visual mode")
        if type(self.supports_vision) is not bool:
            raise ValueError("supports_vision must be boolean")
        if self.vision_format not in {"chat_content_parts", "responses_input_image"}:
            raise ValueError("unsupported vision format")
        if self.image_detail not in {"low", "high", "auto"}:
            raise ValueError("invalid image detail")
        for field in (self.max_images_per_call, self.max_images_per_task, self.max_bytes_per_image):
            if type(field) is not int or field <= 0:
                raise ValueError("visual limits must be positive integers")
        if not isinstance(self.selection_roles, (tuple, list)) or any(not isinstance(s, str) for s in self.selection_roles):
            raise ValueError("selection_roles must contain strings")


def image_dimensions(data: bytes, mime: str) -> tuple[int, int]:
    if mime == "image/png" and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if mime == "image/jpeg" and data[:2] == b"\xff\xd8":
        offset = 2
        while offset + 4 <= len(data):
            if data[offset] != 255:
                break
            marker = data[offset + 1]
            offset += 2
            if marker == 255:
                offset -= 1
                continue
            size = int.from_bytes(data[offset:offset + 2], "big")
            if size < 2:
                break
            if marker in {0xC0, 0xC1, 0xC2} and size >= 7:
                return int.from_bytes(data[offset + 5:offset + 7], "big"), int.from_bytes(data[offset + 3:offset + 5], "big")
            offset += size
    raise ValueError("invalid or unsupported PNG/JPEG header")


class ArtifactStore:
    def __init__(self, run_root: str | Path, *, max_bytes: int = 2_000_000):
        self.root = Path(run_root).resolve(strict=True)
        self.max_bytes = max_bytes
        self.artifacts: dict[str, dict] = {}
        self.hashes: dict[str, str] = {}
        index = self.root / "artifact-index.json"
        if index.exists():
            for item in json.loads(index.read_text()):
                self.register(item, persist=False)

    def validate(self, metadata: dict) -> tuple[dict, bytes]:
        allowed = {"schema_version", "artifact_id", "kind", "mime_type", "relative_path", "sha256",
                   "byte_size", "width", "height", "created_at", "task_id", "step", "semantic_role",
                   "source", "same_as_artifact_id"}
        if not isinstance(metadata, dict) or set(metadata) - allowed:
            raise ValueError("invalid image attachment fields")
        required = allowed - {"same_as_artifact_id"}
        if not required <= set(metadata) or metadata["schema_version"] != 1:
            raise ValueError("incomplete image artifact schema")
        for name in ("artifact_id", "mime_type", "relative_path", "sha256", "created_at",
                     "task_id", "semantic_role", "source"):
            if not isinstance(metadata[name], str) or not metadata[name]:
                raise ValueError(f"invalid image metadata field: {name}")
        if (type(metadata["step"]) is not int or metadata["step"] < 0
                or not isinstance(metadata["task_id"], str) or not metadata["task_id"]):
            raise ValueError("invalid task or step")
        if (type(metadata["byte_size"]) is not int or metadata["byte_size"] <= 0
                or type(metadata["width"]) is not int or type(metadata["height"]) is not int
                or not re.fullmatch(r"[a-f0-9]{64}", metadata["sha256"])):
            raise ValueError("invalid artifact size, dimensions, or digest")
        if metadata["kind"] != "image" or metadata["mime_type"] not in {"image/png", "image/jpeg"}:
            raise ValueError("unsupported artifact kind or MIME")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", metadata["artifact_id"]):
            raise ValueError("invalid artifact id")
        relative = PurePosixPath(metadata["relative_path"])
        if relative.is_absolute() or ".." in relative.parts or any(x in str(relative) for x in (":", "\\")):
            raise ValueError("artifact must have a run-relative path")
        path = (self.root / str(relative)).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("artifact escapes run root")
        if path.stat().st_size > self.max_bytes:
            raise ValueError("image exceeds artifact byte limit")
        data = path.read_bytes()
        width, height = image_dimensions(data, metadata["mime_type"])
        if (len(data) != metadata["byte_size"] or hashlib.sha256(data).hexdigest() != metadata["sha256"]
                or (width, height) != (metadata["width"], metadata["height"]) or min(width, height) <= 0):
            raise ValueError("artifact hash, size, or dimensions mismatch")
        return deepcopy(metadata), data

    def register(self, metadata: dict, *, persist: bool = True) -> dict:
        item, _ = self.validate(metadata)
        previous = self.artifacts.get(item["artifact_id"])
        if previous is not None and previous.get("same_as_artifact_id") and "same_as_artifact_id" not in item:
            item["same_as_artifact_id"] = previous["same_as_artifact_id"]
        if previous is not None and previous != item:
            raise ValueError("artifact id already registered with different metadata")
        if previous is not None:
            return deepcopy(previous)
        same = self.hashes.get(item["sha256"])
        if same:
            item["same_as_artifact_id"] = same
        self.artifacts[item["artifact_id"]] = item
        self.hashes.setdefault(item["sha256"], item["artifact_id"])
        if persist:
            temporary = self.root / "artifact-index.json.tmp"
            temporary.write_text(json.dumps(list(self.artifacts.values()), indent=2))
            temporary.replace(self.root / "artifact-index.json")
        return deepcopy(item)

    def save_screenshot(self, data: bytes, *, relative_path: str, artifact_id: str,
                        task_id: str, step: int, semantic_role: str = "current_view",
                        source: str = "environment", mime_type: str = "image/png") -> dict:
        relative = PurePosixPath(relative_path)
        if relative.is_absolute() or ".." in relative.parts or ":" in relative_path or "\\" in relative_path:
            raise ValueError("invalid screenshot path")
        path = self.root / str(relative)
        resolved_parent = path.parent.resolve()
        if not resolved_parent.is_relative_to(self.root):
            raise ValueError("screenshot escapes run root")
        resolved_parent.mkdir(parents=True, exist_ok=True)
        path = resolved_parent / path.name
        if len(data) > self.max_bytes:
            raise ValueError("screenshot exceeds byte limit")
        width, height = image_dimensions(data, mime_type)
        with path.open("xb") as stream:
            stream.write(data)
        return self.register({"schema_version": 1, "artifact_id": artifact_id, "kind": "image",
            "mime_type": mime_type, "relative_path": relative_path,
            "sha256": hashlib.sha256(data).hexdigest(), "byte_size": len(data),
            "width": width, "height": height, "created_at": datetime.now(timezone.utc).isoformat(),
            "task_id": task_id, "step": step, "semantic_role": semantic_role, "source": source})


class VisualProjector:
    """One instance per task/role; sizing is pure, delivery is committed at send time."""
    def __init__(self, artifacts: ArtifactStore, policy: VisualInputPolicy, *, role: str):
        self.artifacts, self.policy, self.role = artifacts, policy, role
        self.sent_hashes: set[str] = set()
        self.sent_count = 0

    def project(self, messages: list[dict], attachments: list[dict], *, api_format: str,
                evidence: list[dict] | None = None, deliver: bool = False) -> list[dict]:
        output = deepcopy(messages)
        policy = self.policy
        requested = policy.mode not in {"disabled", "metadata_only"} and bool(attachments)
        supported = policy.supports_vision and (
            (api_format == "responses" and policy.vision_format == "responses_input_image") or
            (api_format in {"chat_completions", "deepseek_strict_tools", "strict_json_schema"}
             and policy.vision_format == "chat_content_parts"))
        candidates = attachments[-1:] if policy.mode in {"current_only", "current_image"} else attachments
        allowed_ids = {e["artifact_id"] for e in evidence or [] if e.get("retain_for_memory") is True
                       and e.get("include_image_in_memory") is True
                       and e.get("semantic_role") in policy.selection_roles}
        selected = []
        seen = set(self.sent_hashes)
        for item in candidates if requested and supported else []:
            metadata, data = self.artifacts.validate(item)
            if policy.mode == "selected_images" and metadata["artifact_id"] not in allowed_ids:
                continue
            if self.role != "actor" and metadata["sha256"] in seen:
                continue
            if len(data) > policy.max_bytes_per_image:
                continue
            if len(selected) >= policy.max_images_per_call or (self.role != "actor" and self.sent_count + len(selected) >= policy.max_images_per_task):
                break
            selected.append((metadata, data))
            seen.add(metadata["sha256"])
        parts = []
        for item, data in selected:
            url = f"data:{item['mime_type']};base64," + base64.b64encode(data).decode("ascii")
            parts.append({"type": "input_image", "image_url": url, "detail": policy.image_detail}
                         if api_format == "responses" else
                         {"type": "image_url", "image_url": {"url": url, "detail": policy.image_detail}})
        if parts:
            text = output[-1]["content"]
            output[-1]["content"] = [{"type": "input_text" if api_format == "responses" else "text",
                                      "text": text}] + parts
        status = ("requested_and_sent" if selected else "requested_but_downgraded" if requested
                  else "not_requested")
        report = {"role": self.role, "requested_mode": policy.mode,
                  "effective_mode": policy.mode if supported or policy.mode == "disabled" else "metadata_only",
                  "status": "prepared_for_request" if selected else status,
                  "reason": "provider_vision_not_supported" if requested and not supported else
                  "no_eligible_images" if requested and not selected else None,
                  "image_count": len(selected), "image_bytes": sum(len(data) for _, data in selected),
                  "artifacts": [{"artifact_id": item["artifact_id"], "task_id": item["task_id"],
                                 "step": item["step"], "sha256": item["sha256"], "bytes": len(data)}
                                for item, data in selected]}
        if deliver and attachments:
            with (self.artifacts.root / "visual-delivery.jsonl").open("a") as stream:
                stream.write(json.dumps(report) + "\n")
            if self.role != "actor":
                self.sent_count += len(selected)
            self.sent_hashes.update(item["sha256"] for item, _ in selected)
        return output


def visual_event_payload(attachments: list[dict], store: ArtifactStore | None) -> dict:
    if not attachments:
        return {}
    if store is None:
        raise ValueError("image attachments require a run-scoped ArtifactStore")
    return {"attachments": [store.register(item) for item in attachments]}


def collect_visual_evidence(events: list[dict]) -> tuple[list[dict], list[dict]]:
    attachments, evidence = {}, []
    for event in events:
        payload = event.get("payload", event)
        for item in payload.get("attachments", []):
            attachments[item["artifact_id"]] = item
        for item in payload.get("visual_evidence", []):
            if not isinstance(item, dict) or item.get("kind") != "visual_evidence":
                raise ValueError("invalid visual evidence")
            if item.get("artifact_id") not in attachments or not isinstance(item.get("facts", []), list):
                raise ValueError("visual evidence requires a registered artifact")
            allowed = {"evidence_id", "artifact_id", "kind", "step", "scope", "semantic_role", "facts",
                       "dom_summary", "visual_delta", "memory_relevance", "retain_for_memory", "include_image_in_memory"}
            if set(item) - allowed or not isinstance(item.get("evidence_id"), str):
                raise ValueError("unsupported visual evidence fields")
            for fact in item.get("facts", []):
                if (not isinstance(fact, dict) or set(fact) != {"claim", "confidence", "source"}
                        or not isinstance(fact["claim"], str) or fact["source"] not in {"screenshot", "dom"}
                        or type(fact["confidence"]) not in (int, float) or not 0 <= fact["confidence"] <= 1):
                    raise ValueError("invalid attributed visual fact")
            evidence.append(deepcopy(item))
    return list(attachments.values()), evidence
