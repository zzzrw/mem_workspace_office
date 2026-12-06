"""Represent and score Office actions with Office-aware path, shell, and pattern semantics."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import posixpath
import re
import shlex
from types import ModuleType
from typing import Any

from mem_demo.benchmarks.workbuddy_office.strict_proxy import ALLOWED_TOOLS, strip_null_placeholders


_PARAMETER_NAMES = {
    "Bash": {"command": "cmd"},
    "Read": {"file_path": "path"},
    "Write": {"file_path": "path", "content": "file_text"},
    "Edit": {"file_path": "path", "old_string": "old_str", "new_string": "new_str"},
}
_READ_ONLY_TOOLS = {"Read", "Glob", "Grep"}
_CMD_ALIASES = {
    "python3": "python",
    "python2": "python",
    "pip3": "pip",
    "pip2": "pip",
}
_DIRECTIONAL_COMMANDS = frozenset({
    "cp", "mv", "ln", "rsync", "scp", "install", "diff", "cmp", "comm", "patch",
})
_DEST_LAST_COMMANDS = frozenset({"cp", "mv", "ln", "rsync", "scp", "install"})
_WRITE_TARGET_COMMANDS = frozenset({"rm", "mkdir", "touch", "tee", "chmod", "chown"})
_INLINE_CODE_COMMANDS = frozenset({"python", "bash", "sh", "zsh", "node", "perl", "ruby"})
_CONTROL_OPS = frozenset({"&&", "||", ";", "|", "&"})
_OUTPUT_REDIR_OPS = frozenset({">", ">>", "1>", "1>>", "2>", "2>>", "&>", "&>>", ">&", "1>&", "2>&"})
_INPUT_REDIR_OPS = frozenset({"<", "<&"})
_FD_DUP_REDIR_OPS = frozenset({">&", "1>&", "2>&", "<&"})
_REDIR_OPS = _OUTPUT_REDIR_OPS | _INPUT_REDIR_OPS
_IGNORE_DEVICE_PATHS = frozenset({"/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr"})
_FILE_EXTENSIONS = frozenset({
    ".csv", ".tsv", ".xlsx", ".xls", ".xlsm", ".pptx", ".ppt", ".docx", ".doc",
    ".pdf", ".json", ".jsonl", ".md", ".txt", ".html", ".htm", ".xml", ".yaml",
    ".yml", ".py", ".sh", ".js", ".ts", ".sql", ".png", ".jpg", ".jpeg", ".svg",
    ".zip", ".tar", ".gz", ".tgz", ".log", ".parquet", ".db", ".sqlite", ".rels",
    ".ini", ".cfg", ".toml", ".rtf", ".odt", ".ods", ".odp", ".eml", ".msg",
})
_HEREDOC_RE = re.compile(
    r"(<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?)([^\n]*)\n(.*?)(?:\n[ \t]*\2(?=[ \t]*(?:\n|$))|$)",
    re.DOTALL,
)
_QUOTED_LITERAL_RE = re.compile(r"""(['"])((?:\\.|(?!\1)[^\\\n])+)\1""")
_SAFE_CODE_PATH_RE = re.compile(r"^[A-Za-z0-9._/{}-]+$")
_DIGITS_AND_SLASHES_RE = re.compile(r"^[0-9/]+$")
_REGEX_META_RE = re.compile(r"[\^$()\[\]{}*+?|\\]")
_TEMPLATE_VAR_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")

_KEY_WEIGHTS = {
    "command": 1.2,
    "cmd": 1.0,
    "path": 1.0,
    "pattern": 1.5,
    "old_str": 1.0,
    "new_str": 0.9,
    "file_text": 0.8,
    "glob": 0.8,
    "search_term": 0.9,
    "view_range": 0.6,
    "concise": 0.5,
    "-i": 0.5,
    "-n": 0.5,
    "multiline": 0.5,
    "output_mode": 0.5,
    "type": 0.5,
    "replace_all": 0.5,
    "offset": 0.5,
    "limit": 0.5,
    "head_limit": 0.4,
    "context": 0.4,
    "-a": 0.4,
    "-b": 0.4,
    "-c": 0.4,
}


@dataclass(frozen=True)
class _ParsedSubcommand:
    base_cmd: str
    flags: tuple[str, ...]
    positionals: tuple[str, ...]
    redirs: tuple[tuple[str, str], ...]
    inline_codes: tuple[str, ...]
    read_paths: tuple[str, ...]
    write_paths: tuple[str, ...]

    def canonical(self) -> tuple[Any, ...]:
        return (
            self.base_cmd,
            tuple(sorted(self.flags)),
            self.positionals,
            tuple(sorted(self.redirs)),
            self.inline_codes,
        )

    def is_cd(self) -> bool:
        return self.base_cmd == "cd" and not self.inline_codes and not self.redirs


def _strip_matching_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    return text


def _has_file_extension(token: str) -> bool:
    base = posixpath.basename(token.rstrip("/"))
    stem, ext = posixpath.splitext(base)
    return bool(stem) and ext.lower() in _FILE_EXTENSIONS


def _normalize_path(raw: str) -> str:
    text = _strip_matching_quotes(raw)
    if not text:
        return ""
    if "://" in text or (len(text) > 2 and text[0] in ("s", "y") and text[1] == "/"):
        return text
    text = _TEMPLATE_VAR_RE.sub("{}", text)
    return posixpath.normpath(text)


def _is_shell_path_token(token: str) -> bool:
    text = _strip_matching_quotes(token)
    if not text or text.startswith("-") or any(ch.isspace() for ch in text):
        return False
    if "://" in text or ":" in text or "*" in text or "?" in text:
        return False
    if len(text) > 2 and text[0] in ("s", "y") and text[1] == "/":
        return False
    if _DIGITS_AND_SLASHES_RE.fullmatch(text):
        return False
    if text in (".", "..", "/"):
        return False
    norm = _normalize_path(text)
    if norm in _IGNORE_DEVICE_PATHS:
        return False
    if "/" in text:
        return True
    return _has_file_extension(text)


def _is_code_path_literal(text: str) -> bool:
    if not text or not _SAFE_CODE_PATH_RE.fullmatch(text):
        return False
    if _DIGITS_AND_SLASHES_RE.fullmatch(text) or text in (".", "..", "/"):
        return False
    norm = _normalize_path(text)
    if norm in _IGNORE_DEVICE_PATHS:
        return False
    if _has_file_extension(text):
        return True
    # Absolute path with at least two segments (e.g. /tmp/script, /usr/share/fonts)
    if text.startswith("/") and len([p for p in norm.split("/") if p]) >= 2:
        return True
    return False


def _office_path_sim(path_a: str, path_b: str) -> float:
    """Path similarity that normalizes trivial aliases and strongly penalizes wrong basenames."""
    na = _normalize_path(path_a)
    nb = _normalize_path(path_b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    dir_a, base_a = posixpath.split(na)
    dir_b, base_b = posixpath.split(nb)
    parts_a = [p for p in dir_a.split("/") if p]
    parts_b = [p for p in dir_b.split("/") if p]
    if parts_a and parts_b:
        dir_sim = len(set(parts_a) & set(parts_b)) / len(set(parts_a) | set(parts_b))
    else:
        dir_sim = 0.0

    if base_a == base_b:
        return 0.35 + 0.35 * dir_sim

    stem_a = posixpath.splitext(base_a)[0]
    stem_b = posixpath.splitext(base_b)[0]
    toks_a = {t for t in re.split(r"[^a-zA-Z0-9]+", stem_a.lower()) if t}
    toks_b = {t for t in re.split(r"[^a-zA-Z0-9]+", stem_b.lower()) if t}
    stem_sim = (len(toks_a & toks_b) / len(toks_a | toks_b)) if (toks_a and toks_b) else 0.0
    return min(0.25, 0.15 * dir_sim + 0.10 * stem_sim)


def _normalize_code_and_extract_paths(code: str) -> tuple[str, list[str]]:
    paths: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        quote, inner = match.group(1), match.group(2)
        if _is_code_path_literal(inner):
            norm = _normalize_path(inner)
            if norm and norm not in _IGNORE_DEVICE_PATHS:
                paths.append(norm)
            return f"{quote}{norm}{quote}"
        return match.group(0)

    normalized_code = _QUOTED_LITERAL_RE.sub(_replace, code)
    return normalized_code, list(dict.fromkeys(paths))


def _tokenize_shell(command: str) -> tuple[list[str], dict[str, str]]:
    heredocs: dict[str, str] = {}

    def _capture_heredoc(match: re.Match[str]) -> str:
        placeholder = f"__COMEM_HEREDOC_{len(heredocs)}__"
        heredocs[placeholder] = match.group(4)
        return f"{match.group(1)} {placeholder}{match.group(3)}"

    shell_text = _HEREDOC_RE.sub(_capture_heredoc, command)
    try:
        lexer = shlex.shlex(shell_text, posix=True, punctuation_chars="();<>|&\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        lexer.commenters = ""
        tokens = list(lexer)
    except ValueError:
        tokens = [_strip_matching_quotes(tok) for tok in shell_text.split()]
    return tokens, heredocs


def _parse_subcommand(tokens: list[str], heredocs: dict[str, str]) -> _ParsedSubcommand | None:
    if not tokens:
        return None
    flags: list[str] = []
    positionals: list[str] = []
    redirs: list[tuple[str, str]] = []
    inline_codes: list[str] = []
    read_paths: list[str] = []
    write_paths: list[str] = []
    explicit_dest: str | None = None
    base_cmd = ""

    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        # Handle fd-prefixed redirections emitted as separate tokens: '2', '>', '/dev/null' or '2', '>&', '1'
        if tok in ("0", "1", "2") and idx + 1 < n and tokens[idx + 1] in (">", ">>", "<", ">&", "<&"):
            op = tok + tokens[idx + 1]
            idx += 2
            if idx < n:
                target = tokens[idx] if op in _FD_DUP_REDIR_OPS else _normalize_path(tokens[idx])
                redirs.append((op, target))
                if op not in _FD_DUP_REDIR_OPS and target and target not in _IGNORE_DEVICE_PATHS:
                    if op in _OUTPUT_REDIR_OPS:
                        write_paths.append(target)
                    else:
                        read_paths.append(target)
                idx += 1
            continue
        if tok in _REDIR_OPS:
            op = tok
            idx += 1
            if idx < n:
                target = tokens[idx] if op in _FD_DUP_REDIR_OPS else _normalize_path(tokens[idx])
                redirs.append((op, target))
                if op not in _FD_DUP_REDIR_OPS and target and target not in _IGNORE_DEVICE_PATHS:
                    if op in _OUTPUT_REDIR_OPS:
                        write_paths.append(target)
                    else:
                        read_paths.append(target)
                idx += 1
            continue
        if tok in ("<<", "<<-"):
            idx += 2  # skip operator + delimiter
            if idx < n and tokens[idx] in heredocs:
                code, extracted = _normalize_code_and_extract_paths(heredocs[tokens[idx]])
                inline_codes.append(code)
                read_paths.extend(extracted)
                idx += 1
            continue
        if tok in heredocs:
            code, extracted = _normalize_code_and_extract_paths(heredocs[tok])
            inline_codes.append(code)
            read_paths.extend(extracted)
            idx += 1
            continue

        if not base_cmd:
            # Skip leading VAR=value env assignments before executable
            if "=" in tok and not tok.startswith("-") and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
                flags.append(tok)
                idx += 1
                continue
            raw_cmd = tok.lower()
            base_cmd = _CMD_ALIASES.get(raw_cmd, raw_cmd)
            idx += 1
            continue

        if base_cmd in _INLINE_CODE_COMMANDS and tok == "-c" and idx + 1 < n:
            code, extracted = _normalize_code_and_extract_paths(tokens[idx + 1])
            inline_codes.append(code)
            read_paths.extend(extracted)
            idx += 2
            continue

        if base_cmd in _DEST_LAST_COMMANDS and tok in ("-t", "--target-directory") and idx + 1 < n:
            explicit_dest = _normalize_path(tokens[idx + 1])
            idx += 2
            continue
        if base_cmd in _DEST_LAST_COMMANDS and tok.startswith("--target-directory="):
            explicit_dest = _normalize_path(tok.split("=", 1)[1])
            idx += 1
            continue

        if tok.startswith("-") and tok != "-":
            if "=" in tok:
                opt, val = tok.split("=", 1)
                if _is_shell_path_token(val):
                    norm_val = _normalize_path(val)
                    flags.append(f"{opt}={norm_val}")
                    read_paths.append(norm_val)
                else:
                    flags.append(tok)
            else:
                flags.append(tok)
            idx += 1
            continue

        if tok == "-" and base_cmd in _INLINE_CODE_COMMANDS and inline_codes:
            idx += 1
            continue

        norm_tok = _normalize_path(tok) if _is_shell_path_token(tok) else tok
        positionals.append(norm_tok)
        idx += 1

    if not base_cmd:
        return None

    # Drop standalone '-' placeholder when inline code (heredoc) is present for interpreter commands
    if base_cmd in _INLINE_CODE_COMMANDS and inline_codes:
        positionals = [p for p in positionals if p != "-"]

    if base_cmd != "cd":
        if base_cmd in _DEST_LAST_COMMANDS:
            if explicit_dest:
                write_paths.append(explicit_dest)
                read_paths.extend(positionals)
            elif len(positionals) >= 2:
                read_paths.extend(positionals[:-1])
                write_paths.append(positionals[-1])
            else:
                read_paths.extend(positionals)
        elif base_cmd in _WRITE_TARGET_COMMANDS:
            write_paths.extend(p for p in positionals if _is_shell_path_token(p))
        else:
            read_paths.extend(p for p in positionals if _is_shell_path_token(p))

    return _ParsedSubcommand(
        base_cmd=base_cmd,
        flags=tuple(flags),
        positionals=tuple(positionals),
        redirs=tuple(redirs),
        inline_codes=tuple(inline_codes),
        read_paths=tuple(dict.fromkeys(read_paths)),
        write_paths=tuple(dict.fromkeys(write_paths)),
    )


def _parse_bash_command(command: str) -> list[_ParsedSubcommand]:
    tokens, heredocs = _tokenize_shell(command)
    subcommands: list[_ParsedSubcommand] = []
    current: list[str] = []
    for tok in tokens:
        if tok in _CONTROL_OPS or tok.strip("\n") == "":
            parsed = _parse_subcommand(current, heredocs)
            if parsed is not None:
                subcommands.append(parsed)
            current = []
        else:
            current.append(tok)
    parsed = _parse_subcommand(current, heredocs)
    if parsed is not None:
        subcommands.append(parsed)
    return subcommands


def _arg_sim(arg_a: str, arg_b: str) -> float:
    if arg_a == arg_b:
        return 1.0
    if _is_shell_path_token(arg_a) or _is_shell_path_token(arg_b):
        return _office_path_sim(arg_a, arg_b)
    return 0.0


def _subcommand_sim(sub_a: _ParsedSubcommand, sub_b: _ParsedSubcommand, scorer: ModuleType) -> float:
    if sub_a.canonical() == sub_b.canonical():
        return 1.0
    base_match = 1.0 if sub_a.base_cmd == sub_b.base_cmd else 0.0

    # Inline script comparison (e.g., python3 -c / python3 - <<'EOF')
    if sub_a.inline_codes or sub_b.inline_codes:
        if sub_a.inline_codes and sub_b.inline_codes:
            code_a = "\n".join(sub_a.inline_codes)
            code_b = "\n".join(sub_b.inline_codes)
            code_sim = scorer._code_sim(code_a, code_b)
        else:
            code_sim = 0.0
        extra_num = code_sim
        extra_den = 1.0
        if sub_a.redirs or sub_b.redirs:
            ra, rb = set(sub_a.redirs), set(sub_b.redirs)
            extra_num += 0.3 * (len(ra & rb) / len(ra | rb))
            extra_den += 0.3
        if sub_a.positionals or sub_b.positionals:
            pa, pb = set(sub_a.positionals), set(sub_b.positionals)
            extra_num += 0.3 * (len(pa & pb) / len(pa | pb))
            extra_den += 0.3
        args_sim = extra_num / extra_den
        return 0.4 * base_match + 0.6 * args_sim

    num = 0.0
    den = 0.0

    if sub_a.flags or sub_b.flags:
        fa, fb = set(sub_a.flags), set(sub_b.flags)
        w = float(max(len(fa), len(fb)))
        num += w * (len(fa & fb) / len(fa | fb))
        den += w

    if sub_a.redirs or sub_b.redirs:
        ra, rb = set(sub_a.redirs), set(sub_b.redirs)
        w = float(max(len(ra), len(rb)))
        num += w * (len(ra & rb) / len(ra | rb))
        den += w

    if sub_a.positionals or sub_b.positionals:
        pa, pb = sub_a.positionals, sub_b.positionals
        w = float(max(len(pa), len(pb)))
        if not pa or not pb:
            pos_sim = 0.0
        elif sub_a.base_cmd == sub_b.base_cmd and sub_a.base_cmd in _DIRECTIONAL_COMMANDS:
            # Strict positional comparison for directional commands (cp, mv, ln, rsync, diff, ...).
            matched = sum(_arg_sim(x, y) for x, y in zip(pa, pb))
            pos_sim = matched / w
        else:
            matrix = [[_arg_sim(x, y) for y in pb] for x in pa]
            pairs = _ordered_pairs(matrix)
            pos_sim = sum(matrix[i][j] for i, j in pairs) / w
        num += w * pos_sim
        den += w

    args_sim = (num / den) if den > 0 else 1.0
    return 0.4 * base_match + 0.6 * args_sim


def _path_bucket_sim(paths_a: list[str], paths_b: list[str]) -> float | None:
    if not paths_a and not paths_b:
        return None
    if not paths_a or not paths_b:
        return 0.0
    matrix = [[_office_path_sim(pa, pb) for pb in paths_b] for pa in paths_a]
    pairs = _parallel_pairs(matrix)
    total = max(len(paths_a), len(paths_b))
    matched_scores = [matrix[i][j] for i, j in pairs]
    mean_sim = sum(matched_scores) / total
    min_sim = min(matched_scores) if len(matched_scores) == total else 0.0
    return 0.5 * mean_sim + 0.5 * min_sim


def _office_cmd_sim(cmd_a: str, cmd_b: str, scorer: ModuleType) -> float:
    """Compare Bash commands with quote/path normalization, directional checks, and artifact gating."""
    a = cmd_a.strip()
    b = cmd_b.strip()
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    subs_a = _parse_bash_command(a)
    subs_b = _parse_bash_command(b)
    if not subs_a and not subs_b:
        return 1.0
    if not subs_a or not subs_b:
        return 0.0

    # Strip a shared identical leading `cd <dir>` prefix when followed by real work,
    # so boilerplate `cd /workspace && ...` never inflates unrelated commands.
    while (
        len(subs_a) > 1
        and len(subs_b) > 1
        and subs_a[0].is_cd()
        and subs_b[0].is_cd()
        and subs_a[0].canonical() == subs_b[0].canonical()
    ):
        subs_a = subs_a[1:]
        subs_b = subs_b[1:]

    if [s.canonical() for s in subs_a] == [s.canonical() for s in subs_b]:
        return 1.0

    matrix = [[_subcommand_sim(sa, sb, scorer) for sb in subs_b] for sa in subs_a]
    pairs = _ordered_pairs(matrix)
    struct_sim = sum(matrix[i][j] for i, j in pairs) / max(len(subs_a), len(subs_b))

    read_a = list(dict.fromkeys(p for s in subs_a for p in s.read_paths))
    read_b = list(dict.fromkeys(p for s in subs_b for p in s.read_paths))
    write_a = list(dict.fromkeys(p for s in subs_a for p in s.write_paths))
    write_b = list(dict.fromkeys(p for s in subs_b for p in s.write_paths))

    read_sim = _path_bucket_sim(read_a, read_b)
    write_sim = _path_bucket_sim(write_a, write_b)

    if read_sim is not None and write_sim is not None:
        artifact_sim: float | None = 0.35 * ((read_sim + write_sim) / 2.0) + 0.65 * min(read_sim, write_sim)
    elif write_sim is not None:
        artifact_sim = write_sim
    else:
        artifact_sim = read_sim

    if artifact_sim is None:
        return struct_sim
    return struct_sim * (0.20 + 0.80 * artifact_sim)


def _is_case_insensitive_flag(params: dict[str, Any]) -> bool:
    val = params.get("-i")
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return False


def _office_pattern_sim(pat_a: str, pat_b: str, *, case_insensitive: bool) -> float:
    a = pat_a.strip()
    b = pat_b.strip()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if case_insensitive:
        if a.lower() == b.lower():
            return 1.0
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()
    if a == b:
        return 1.0
    raw_seq = SequenceMatcher(None, a, b).ratio()
    lit_a = _REGEX_META_RE.sub("", a)
    lit_b = _REGEX_META_RE.sub("", b)
    if lit_a and lit_b:
        sim = min(raw_seq, SequenceMatcher(None, lit_a, lit_b).ratio())
    else:
        sim = raw_seq
    if a.lower() == b.lower():
        # Case-only mismatch under case-sensitive matching matches disjoint strings.
        sim = min(sim, 0.25) * 0.5
    return sim


def _score_tool_pair(
    scorer: ModuleType,
    pred_name: str,
    pred_params: dict[str, Any],
    ref_name: str,
    ref_params: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    fn_a = pred_name.strip().lower()
    fn_b = ref_name.strip().lower()
    details: dict[str, Any] = {}
    if not fn_a or not fn_b:
        details["function_match"] = 0.0
        details["param_score"] = 0.0
        return 0.0, details

    p_a = {k.strip().lower(): v for k, v in pred_params.items()}
    p_b = {k.strip().lower(): v for k, v in ref_params.items()}

    fn_match = 1.0 if fn_a == fn_b else 0.0
    details["function_match"] = fn_match
    details["function_a"] = fn_a
    details["function_b"] = fn_b
    fn_weight = 0.40

    case_insensitive_pattern = (
        fn_a == fn_b == "grep"
        and _is_case_insensitive_flag(p_a)
        and _is_case_insensitive_flag(p_b)
    )

    keys = set(p_a.keys()) | set(p_b.keys())
    param_details: dict[str, float] = {}
    if not keys:
        param_score = 1.0
    else:
        path_sim: float | None = None
        for k in keys:
            va = str(p_a.get(k, ""))
            vb = str(p_b.get(k, ""))
            if k == "path":
                sim = _office_path_sim(va, vb)
                if "path" in p_a and "path" in p_b:
                    path_sim = sim
            elif k == "command":
                sim = 1.0 if va.lower() == vb.lower() else 0.2
            elif k == "cmd":
                sim = _office_cmd_sim(va, vb, scorer)
            elif k == "pattern":
                sim = _office_pattern_sim(va, vb, case_insensitive=case_insensitive_pattern)
            elif k == "glob":
                sim = _office_pattern_sim(va, vb, case_insensitive=False)
            elif k == "old_str":
                sim = scorer._code_sim_strict(va, vb)
            elif k in ("new_str", "file_text"):
                sim = scorer._code_sim_lenient(va, vb)
            elif k == "search_term":
                sim = 0.6 * scorer._token_jaccard(va, vb) + 0.4 * scorer._string_sim(va, vb)
            else:
                sim = scorer._string_sim(va, vb)
            param_details[k] = sim

        # Gate non-path parameter credit when targeting the wrong file/directory path.
        other_gate = (0.20 + 0.80 * path_sim) if path_sim is not None else 1.0
        num = 0.0
        den = 0.0
        for k, sim in param_details.items():
            w = _KEY_WEIGHTS.get(k, 0.7)
            eff_sim = sim if k == "path" else sim * other_gate
            num += w * eff_sim
            den += w
        param_score = num / den if den > 0 else 0.0

    details["param_score"] = param_score
    details["param_details"] = param_details

    score01 = fn_weight * fn_match + (1.0 - fn_weight) * param_score
    if fn_match == 0.0:
        score01 = min(score01, 0.35)
    reward = 10.0 * max(0.0, min(1.0, score01))
    details["final_score"] = score01
    return reward, details


def _office_calls(
    message: dict[str, Any], finish_reason: str | None,
) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    raw_calls = message.get("tool_calls")
    if finish_reason == "stop" and (raw_calls is None or raw_calls == []):
        return "stop", []
    if finish_reason != "tool_calls" or not isinstance(raw_calls, list) or not raw_calls:
        return "invalid", []

    calls = []
    for item in raw_calls:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            return "invalid", []
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or name not in ALLOWED_TOOLS:
            return "invalid", []
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return "invalid", []
        if not isinstance(arguments, dict) or not all(isinstance(key, str) for key in arguments):
            return "invalid", []
        arguments = strip_null_placeholders(arguments)
        if name == "Bash":
            arguments.pop("description", None)
        names = _PARAMETER_NAMES.get(name, {})
        parameters = {names.get(key, key): value for key, value in arguments.items()}
        if len(parameters) != len(arguments):
            return "invalid", []
        calls.append((name, parameters))
    return "tool_calls", calls


def _parallel_pairs(scores: list[list[float]]) -> list[tuple[int, int]]:
    """Find a maximum-weight assignment via the Hungarian shortest augmenting path algorithm."""
    rows, columns = len(scores), len(scores[0])
    size = max(rows, columns)
    # Zero-weight padding makes omitted and extra calls contribute zero.
    costs = [[-scores[i][j] if i < rows and j < columns else 0.0
              for j in range(size)] for i in range(size)]
    row_potential, col_potential = [0.0] * (size + 1), [0.0] * (size + 1)
    row_for_column, previous_column = [0] * (size + 1), [0] * (size + 1)
    for row in range(1, size + 1):
        row_for_column[0] = row
        column = 0
        distances = [float("inf")] * (size + 1)
        visited = [False] * (size + 1)
        while True:
            visited[column] = True
            current_row = row_for_column[column]
            delta, next_column = float("inf"), 0
            for j in range(1, size + 1):
                if visited[j]:
                    continue
                distance = costs[current_row - 1][j - 1] - row_potential[current_row] - col_potential[j]
                if distance < distances[j]:
                    distances[j], previous_column[j] = distance, column
                if distances[j] < delta:
                    delta, next_column = distances[j], j
            for j in range(size + 1):
                if visited[j]:
                    row_potential[row_for_column[j]] += delta
                    col_potential[j] -= delta
                else:
                    distances[j] -= delta
            column = next_column
            if row_for_column[column] == 0:
                break
        while column:
            previous = previous_column[column]
            row_for_column[column] = row_for_column[previous]
            column = previous

    return sorted((i - 1, j - 1) for j, i in enumerate(row_for_column[1:], start=1)
                  if 0 < i <= rows and j <= columns and scores[i - 1][j - 1] > 0)


def _ordered_pairs(scores: list[list[float]]) -> list[tuple[int, int]]:
    """Align calls in order while allowing omitted or extra calls."""
    rows, columns = len(scores), len(scores[0])
    best = [[0.0] * (columns + 1) for _ in range(rows + 1)]
    for i in reversed(range(rows)):
        for j in reversed(range(columns)):
            best[i][j] = max(scores[i][j] + best[i + 1][j + 1], best[i + 1][j], best[i][j + 1])

    i = j = 0
    pairs = []
    while i < rows and j < columns:
        if scores[i][j] > 0 and best[i][j] == scores[i][j] + best[i + 1][j + 1]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def score_office_action(
    scorer: ModuleType,
    reference: dict[str, Any],
    reference_finish_reason: str | None,
    candidate: dict[str, Any],
    candidate_finish_reason: str | None,
) -> tuple[float, dict[str, Any]]:
    """Score adapted tool arguments per call and normalize by the larger batch size."""
    ref_mode, ref_calls = _office_calls(reference, reference_finish_reason)
    pred_mode, pred_calls = _office_calls(candidate, candidate_finish_reason)
    details: dict[str, Any] = {
        "reference_mode": ref_mode,
        "candidate_mode": pred_mode,
        "reference_calls": len(ref_calls),
        "candidate_calls": len(pred_calls),
    }
    if ref_mode == pred_mode == "stop":
        submit = scorer.Action("submit", {})
        reward, pair_details = scorer.action_consistency_reward_detailed(submit, submit)
        return reward, {**details, "alignment": "stop", "stop_details": pair_details}
    if ref_mode != "tool_calls" or pred_mode != "tool_calls":
        return 0.0, {**details, "alignment": "none"}

    comparisons = [
        [_score_tool_pair(scorer, pred_name, pred_args, ref_name, ref_args)
         for pred_name, pred_args in pred_calls]
        for ref_name, ref_args in ref_calls
    ]
    scores = [[score for score, _ in row] for row in comparisons]
    # File writes, edits and shell commands can have order-dependent effects.
    read_only = all(name in _READ_ONLY_TOOLS for name, _ in ref_calls + pred_calls)
    pairs = _parallel_pairs(scores) if read_only else _ordered_pairs(scores)
    paired_calls = [
        {"reference_index": i, "candidate_index": j, "reward": scores[i][j], "details": comparisons[i][j][1]}
        for i, j in pairs
    ]
    reward = sum(scores[i][j] for i, j in pairs) / max(len(ref_calls), len(pred_calls))
    return reward, {**details, "alignment": "parallel" if read_only else "ordered", "pairs": paired_calls}
