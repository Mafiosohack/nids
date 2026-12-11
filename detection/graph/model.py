"""Graph data model.

Node   = an entity. Today an IP address; `type` leaves room for hosts,
         sessions or flows once sensors send them (docs/FOLLOWUPS.md).
Edge   = (src, dst, relationship) with first/last seen, count, ports, origins.
Alerts = referenced by id only, capped. The full alert stays in the alerts
         table (nids_users.db) and the pipeline's AlertStore.

Activity on a node is summarised per kill-chain stage, in three roles:
  as_actor   the node was the attributable source (src_semantics "actor")
  as_target  the node was the destination of someone else's alert
  on_host    behaviour observed ON the node, filed under it as the victim
             (src_semantics "target": a new listening port, data staging)
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Optional, Set

from detection.rules import severity_rank

UNSTAGED = "unstaged"     # alerts with no kill-chain stage (floods, ML, ...)

# Edge relationship per stage: what the edge says src did to dst.
_REL = {
    "reconnaissance": "scanned",
    "credential_access": "credential_attack",
    "initial_access": "accessed",
    "privilege_escalation": "escalated_on",
    "persistence": "persisted_on",
    "command_and_control": "c2_with",
    "lateral_movement": "lateral_to",
    "collection": "collected_from",
    "exfiltration": "exfil_to",
}


def edge_rel(stage: str) -> str:
    return _REL.get(stage, "flagged")


def ip_node_id(ip: str) -> str:
    return f"ip:{ip}"


@dataclass(frozen=True)
class Observation:
    """One published alert (or a repeat of one), normalised for the graph."""
    alert_id: Optional[int]
    ts: float
    rule_id: str
    stage: str
    severity: str
    src: str
    dst: Optional[str]
    role: str                  # "actor" | "target"
    strong: bool               # not producible by one spoofed packet
    origin: str                # sensor name (reported_by) or "packet"
    port: Optional[int] = None
    attach_id: bool = True     # False for repeats: same alert, count only


@dataclass
class StageStat:
    first_ts: float
    last_ts: float
    count: int = 0
    strong: bool = False
    max_severity: int = 0
    alert_ids: Deque[int] = field(default_factory=lambda: deque(maxlen=10))

    def update(self, obs: Observation) -> None:
        self.first_ts = min(self.first_ts, obs.ts)
        self.last_ts = max(self.last_ts, obs.ts)
        self.count += 1
        self.strong = self.strong or obs.strong
        self.max_severity = max(self.max_severity, severity_rank(obs.severity))
        if obs.attach_id and obs.alert_id is not None:
            self.alert_ids.append(obs.alert_id)

    def to_dict(self) -> Dict[str, Any]:
        return {"first_ts": self.first_ts, "last_ts": self.last_ts, "count": self.count,
                "strong": self.strong, "alert_ids": list(self.alert_ids)}


@dataclass
class Node:
    id: str
    type: str
    key: str
    first_seen: float
    last_seen: float
    alert_ids: Deque[int]
    attrs: Dict[str, Any] = field(default_factory=dict)
    alert_ids_dropped: int = 0
    as_actor: Dict[str, StageStat] = field(default_factory=dict)
    as_target: Dict[str, StageStat] = field(default_factory=dict)
    on_host: Dict[str, StageStat] = field(default_factory=dict)
    max_severity: int = 0          # eviction-policy input
    in_chain: bool = False         # eviction-policy input

    def touch(self, ts: float) -> None:
        self.first_seen = min(self.first_seen, ts)
        self.last_seen = max(self.last_seen, ts)

    def attach(self, alert_id: int) -> None:
        if alert_id in self.alert_ids:
            return
        if len(self.alert_ids) == self.alert_ids.maxlen:
            self.alert_ids_dropped += 1
        self.alert_ids.append(alert_id)

    def stat_tables(self):
        return (self.as_actor, self.as_target, self.on_host)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "type": self.type, "key": self.key,
            "first_seen": self.first_seen, "last_seen": self.last_seen,
            "attrs": dict(self.attrs),
            "alert_ids": list(self.alert_ids),
            "alert_ids_dropped": self.alert_ids_dropped,
            "as_actor": {s: st.to_dict() for s, st in self.as_actor.items()},
            "as_target": {s: st.to_dict() for s, st in self.as_target.items()},
            "on_host": {s: st.to_dict() for s, st in self.on_host.items()},
            "in_chain": self.in_chain,
        }


@dataclass
class Edge:
    src: str
    dst: str
    rel: str
    stage: str
    first_seen: float
    last_seen: float
    alert_ids: Deque[int]
    count: int = 0
    ports: Set[int] = field(default_factory=set)
    origins: Set[str] = field(default_factory=set)
    strong: bool = False
    max_severity: int = 0
    in_chain: bool = False

    @property
    def key(self):
        return (self.src, self.dst, self.rel)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src": self.src, "dst": self.dst, "rel": self.rel, "stage": self.stage,
            "first_seen": self.first_seen, "last_seen": self.last_seen,
            "count": self.count, "alert_ids": list(self.alert_ids),
            "ports": sorted(self.ports), "origins": sorted(self.origins),
            "strong": self.strong,
        }
