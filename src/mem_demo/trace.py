"""Append-only, per-case diagnostic journal; flush each record immediately."""
import json
from copy import deepcopy
from datetime import datetime, timezone


class CaseTrace:
    def __init__(self, path):
        self.path = path
        self.stream = path.open("x", encoding="utf-8")
        self.sequence = 0
        self.event_cursor = 0

    def write(self, kind, **data):
        record = {
            "sequence": self.sequence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": kind,
            **data,
        }
        self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.stream.flush()
        self.sequence += 1

    def events(self, memory):
        for event in memory.E[self.event_cursor:]:
            self.write("event", event=event.as_dict())
        self.event_cursor = len(memory.E)

    def close(self):
        self.stream.close()

