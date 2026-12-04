"""Opt-in private API exchange records, separate from public task evidence."""
from __future__ import annotations

import json
import os
import re
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

_CREDENTIAL_FIELDS = {'authorization', 'api_key', 'apikey', 'api_token',
                      'access_token', 'client_secret', 'password'}


def redact(value, secrets):
    """Copy/redact before serialization, including escaped secrets in raw JSON."""
    def text(s):
        s = re.sub(r'data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]+',
                   '[IMAGE_BYTES_OMITTED]', s)
        variants = {v for secret in secrets if secret for v in
                    (secret, json.dumps(secret, ensure_ascii=True)[1:-1],
                     json.dumps(secret, ensure_ascii=False)[1:-1])}
        for secret in sorted(variants, key=len, reverse=True):
            s = s.replace(secret, '[REDACTED]')
        fields = '|'.join(sorted(_CREDENTIAL_FIELDS))
        s = re.sub(r'(?i)("(?:' + fields + r')"\s*:\s*)"(?:\\.|[^"\\])*"',
                   r'\1"[REDACTED]"', s)
        return re.sub(r'(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+', 'Bearer [REDACTED]', s)
    if isinstance(value, str):
        return text(value)
    if isinstance(value, list):
        return [redact(x, secrets) for x in value]
    if isinstance(value, dict):
        return {text(str(k)): '[REDACTED]' if str(k).lower() in _CREDENTIAL_FIELDS
                else redact(v, secrets) for k, v in value.items()}
    return value


class ApiCallRecord:
    def __init__(self, path, data, secrets):
        self.path, self.data, self.secrets = path, deepcopy(data), tuple(secrets)
        with path.open('x', encoding='utf-8') as f:
            os.chmod(path, 0o600)
            json.dump(redact(self.data, self.secrets), f, ensure_ascii=False, indent=2)
            f.write('\n')

    def update(self, **fields):
        self.data.update(deepcopy(fields))
        # These files are created/owned by this record, never existing user files.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                             prefix=self.path.name, suffix='.tmp', delete=False) as f:
                temporary = Path(f.name)
                json.dump(redact(self.data, self.secrets), f, ensure_ascii=False, indent=2)
                f.write('\n')
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


class ApiCallRecorder:
    def __init__(self, path, secrets):
        self.path, self.secrets, self.sequence = Path(path), tuple(secrets), 0
        self.path.mkdir(mode=0o700, exist_ok=False)

    def begin(self, *, role, context, path, payload, attempt):
        if role not in {'actor', 'memory', 'jev'}:
            raise ValueError('unknown API record role')
        self.sequence += 1
        call_id = f'{self.sequence:06d}-{role}'
        return ApiCallRecord(self.path / f'{call_id}.json', {
            'schema_version': 1, 'call_id': call_id, 'role': role, **context,
            'attempt': attempt, 'started_at': datetime.now(timezone.utc).isoformat(),
            'request': {'method': 'POST', 'path': path, 'body': payload},
            'response': None, 'extracted_text': None, 'filtered_text': None,
            'parsed_result': {'status': 'pending'},
        }, self.secrets)


def record_stage(http, **fields):
    """No-op for unrecorded and test HTTP clients; never changes model inputs."""
    record = getattr(http, 'last_call_record', None)
    if record is not None:
        record.update(**fields)


def record_response(http, status, raw):
    if getattr(http, 'last_call_record', None) is None:
        return
    limit = 8 * 1024 * 1024
    text = raw[:limit].decode('utf-8', errors='replace')
    try:
        decoded = json.loads(text) if len(raw) <= limit else None
    except ValueError:
        decoded = None
    record_stage(http, response={'http_status': status, 'body_text': text,
                                'body_json': decoded, 'body_truncated': len(raw) > limit})
