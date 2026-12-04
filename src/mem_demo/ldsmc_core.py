"""LDSMC memory state and event-stream operations."""
from __future__ import annotations
import hashlib, json
from copy import deepcopy
from dataclasses import dataclass, field

from .g_ledger import validate_g_action_value

@dataclass
class Event:
    event_id: str; episode_id: str; step: int; type: str; observation_digest: str = ''
    action: dict | None = None; result_ref: str | None = None; state_delta: dict = field(default_factory=dict)
    outcome: str = ''; parent_event_ids: list[str] = field(default_factory=list); payload: dict = field(default_factory=dict)
    def as_dict(self): return self.__dict__

@dataclass
class Memory:
    goal: str; criteria: list[dict] = field(default_factory=list); H: dict = field(default_factory=dict); G: dict = field(default_factory=dict); E: list[Event] = field(default_factory=list)
    budgets: dict = field(default_factory=lambda: dict(BUDGETS))
    def append(self, typ, digest, **kw):
        ev = Event(f"evt_{len(self.E)+1:05d}", self.episode_id, len(self.E), typ, digest, **kw); self.E.append(ev); return ev
    @property
    def episode_id(self): return self.H.get('_episode_id', 'ep_001')
    def snapshot(self):
        return deepcopy({'goal': self.goal, 'criteria': self.criteria, 'H': self.H, 'G': self.G, 'events': [e.as_dict() for e in self.E]})
    def event_hash(self): return hashlib.sha256(json.dumps([e.as_dict() for e in self.E], sort_keys=True).encode()).hexdigest()

OPS = {'KEEP', 'WRITE_H', 'WRITE_G'}
# The prompt states these budgets are hard; enforce them so an over-budget write
# is rejected and retried losslessly instead of silently growing H without bound.
BUDGETS = {'WRITE_H': 1200, 'WRITE_G': 900}

def apply_action(mem: Memory, action: dict):
    op = action.get('op', 'KEEP')
    if not isinstance(op, str) or op not in OPS: return False, 'unknown operation'
    render = None
    ledger = None
    rendered_value = None
    if op in ('WRITE_H', 'WRITE_G'):
        evidence_ids = action.get('evidence_ids')
        if evidence_ids is None and action.get('evidence_id'):
            evidence_ids = [action['evidence_id']]
        value = action.get('value')
        if (not isinstance(evidence_ids, list) or not evidence_ids
                or not all(isinstance(eid, str) and any(e.event_id == eid for e in mem.E) for eid in evidence_ids)):
            return False, 'evidence event does not exist'
        budget = mem.budgets[op]
        if op == 'WRITE_H':
            if not isinstance(value, str) or not value.strip():
                return False, 'missing memory value'
            if len(value) > budget:
                return False, f'{op} value is {len(value)} characters, over the {budget} budget'
            rendered_value = value
        elif isinstance(value, dict):
            ledger = deepcopy(value)
            try:
                render = validate_g_action_value(
                    ledger, events=mem.E, action_evidence_ids=evidence_ids,
                    max_chars=budget,
                )
            except ValueError as exc:
                return False, str(exc)
            if not render.valid:
                return False, render.reason
            rendered_value = render.text
        else:
            # Legacy joint mode retains its string-valued G for upstream comparison.
            if not isinstance(value, str) or not value.strip():
                return False, 'missing memory value'
            if len(value) > budget:
                return False, f'{op} value is {len(value)} characters, over the {budget} budget'
            rendered_value = value
    if op == 'WRITE_H':
        mem.H = {'value': rendered_value, 'evidence': list(evidence_ids)}
    elif op == 'WRITE_G':
        mem.G = {'value': rendered_value, 'evidence': list(evidence_ids)}
        if ledger is not None:
            mem.G['ledger'] = ledger
    payload = {'evidence_ids': list(evidence_ids) if op in ('WRITE_H', 'WRITE_G') else []}
    if op == 'WRITE_G' and ledger is not None:
        payload.update({
            'ledger': deepcopy(ledger),
            'rendered_value': rendered_value,
            'rendered_chars': render.rendered_chars,
            'unresolved_chars': render.unresolved_chars,
            'unresolved_count': render.unresolved_count,
            'done_count': render.done_count,
            'done_compacted': render.done_compacted,
            'done_compaction': render.done_compaction,
            'ledger_chars': render.ledger_chars,
        })
    for key in ('call', 'role', 'keep_kind', 'schema_version'):
        if key in action:
            payload[key] = action[key]
    payload['valid'] = True
    payload['op'] = op
    mem.append('MEMORY_UPDATE', f'{op} applied', action=action, payload=payload)
    return True, 'ok'

def replay(events: list[Event], goal: str, criteria: list[dict]):
    m = Memory(goal, criteria, H={}, G={}, E=[])
    for ev in events:
        m.E.append(ev)
        if ev.type != 'MEMORY_UPDATE': continue
        a = ev.action or {}
        evidence_ids = a.get('evidence_ids')
        if evidence_ids is None and a.get('evidence_id'):
            evidence_ids = [a['evidence_id']]
        if a.get('op') == 'WRITE_H':
            m.H = {'value': a.get('value', ''), 'evidence': evidence_ids or []}
        elif a.get('op') == 'WRITE_G':
            m.G = {'value': a.get('value', ''), 'evidence': evidence_ids or []}
    m.append('RECOVERY', 'rebuilt H/G from immutable event stream'); return m
