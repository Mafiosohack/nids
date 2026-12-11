"""Seed attack-chain patterns: deterministic subgraph matching over live state.

The per-source CorrelationEngine (detection/correlation.py) already answers
"is ONE source advancing through the kill chain" and deliberately groups by
source IP only. These patterns cover what that design cannot see - chains
that cross entities:

  pivot    X -[recon | credential_access | initial_access]-> Y   (Y internal)
           then Y shows post-access behaviour: as the actor (lateral movement,
           C2, exfiltration...) or on the host itself (a new listening port,
           data staging). Y is now the attacker's foothold.
           Fires once per window per (X, Y).
  fan_in   >= fan_in_min_sources distinct sources -[recon | credential_access |
           initial_access]-> one target D. Fires once per window per D.

Patterns match kill-chain STAGES from the rule catalogue, never type strings.
Each is evaluated only around the nodes an alert touched, so per-alert cost is
bounded by those nodes' degree, not by graph size.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from detection.correlation import POST_ACCESS_STAGES

from .eviction import EvictionPolicy
from .model import Edge, Node
from .store import EntityGraph

INBOUND = frozenset({"reconnaissance", "credential_access", "initial_access"})
ONWARD = frozenset(POST_ACCESS_STAGES)
FAN_IN = INBOUND

RULE_IDS = {"pivot": "GRAPH_PIVOT_CHAIN", "fan_in": "GRAPH_FAN_IN"}
SEVERITY = {"pivot": "critical", "fan_in": "high"}


@dataclass
class Chain:
    pattern: str
    key: Tuple[str, ...]          # suppression key
    src: str                      # IP used as the chain alert's src
    dst: Optional[str]
    entities: List[str]           # node ids
    edges: List[Tuple[str, str, str]]
    stages: List[str]
    alert_ids: List[int]
    strong: bool
    origins: List[str]
    first_ts: float
    last_ts: float
    description: str
    extra: Dict = field(default_factory=dict)

    @property
    def rule_id(self) -> str:
        return RULE_IDS[self.pattern]

    @property
    def severity(self) -> str:
        return SEVERITY[self.pattern]

    def details(self) -> Dict:
        return {
            "pattern": self.pattern, "suppression_key": list(self.key),
            "entities": self.entities, "edges": [list(e) for e in self.edges],
            "stages": self.stages, "alert_ids": self.alert_ids,
            "strong": self.strong, "origins": self.origins,
            "first_ts": self.first_ts, "last_ts": self.last_ts, **self.extra,
        }


def _ip(node_id: str) -> str:
    return node_id.split(":", 1)[1]


class PatternMatcher:
    def __init__(self, policy: EvictionPolicy, fan_in_min_sources: int = 3,
                 pivot_require_internal: bool = True):
        self.policy = policy
        self.fan_in_min = fan_in_min_sources
        self.require_internal = pivot_require_internal

    def evaluate(self, graph: EntityGraph, node_ids: Iterable[str], now: float) -> List[Chain]:
        chains: List[Chain] = []
        seen: Set[Tuple] = set()
        for nid in node_ids:
            node = graph.get_node(nid)
            if node is None:
                continue
            for c in self._pivot(graph, node, now) + self._fan_in(graph, node, now):
                if c.key not in seen:
                    seen.add(c.key)
                    chains.append(c)
        return chains

    def _inbound(self, graph: EntityGraph, node: Node, stages, now) -> List[Edge]:
        return [e for e in graph.edges_to(node.id)
                if e.stage in stages and e.src != node.id and self.policy.edge_live(e, now)]

    # ── pivot ─────────────────────────────────────────────────────────────────
    def _pivot(self, graph: EntityGraph, y: Node, now: float) -> List[Chain]:
        if self.require_internal and not y.attrs.get("internal"):
            return []
        onward = {}
        for table in (y.as_actor, y.on_host):
            for stage, st in table.items():
                if stage in ONWARD and self.policy.stat_live(y, st, now):
                    onward.setdefault(stage, []).append(st)
        if not onward:
            return []
        out_edges = [e for e in graph.edges_from(y.id)
                     if e.stage in ONWARD and self.policy.edge_live(e, now)]
        by_attacker: Dict[str, List[Edge]] = {}
        for e in self._inbound(graph, y, INBOUND, now):
            by_attacker.setdefault(e.src, []).append(e)

        chains = []
        for x_id in sorted(by_attacker):
            ins = by_attacker[x_id]
            start = min(e.first_seen for e in ins)
            # Order: Y's post-access activity must come after X reached it.
            later = {s: sts for s, sts in onward.items()
                     if max(st.last_ts for st in sts) >= start}
            if not later:
                continue
            stats = [st for sts in later.values() for st in sts]
            outs = [e for e in out_edges if e.dst != x_id and e.last_seen >= start]
            ids = {i for e in ins for i in e.alert_ids}
            for st in stats:
                ids.update(st.alert_ids)
            for e in outs:
                ids.update(e.alert_ids)
            entities = [x_id, y.id] + sorted({e.dst for e in outs} - {x_id, y.id})
            chains.append(Chain(
                pattern="pivot", key=("pivot", x_id, y.id),
                src=_ip(x_id), dst=_ip(y.id), entities=entities,
                edges=[e.key for e in ins] + [e.key for e in outs],
                stages=sorted({e.stage for e in ins} | set(later)),
                alert_ids=sorted(ids),
                strong=any(e.strong for e in ins) or any(st.strong for st in stats),
                origins=sorted({o for e in ins + outs for o in e.origins}),
                first_ts=start, last_ts=max(st.last_ts for st in stats),
                description=(f"{_ip(x_id)} reached internal host {_ip(y.id)} "
                             f"({', '.join(sorted({e.stage for e in ins}))}), then "
                             f"{_ip(y.id)} showed {', '.join(sorted(later))}"),
            ))
        return chains

    # ── fan-in ────────────────────────────────────────────────────────────────
    def _fan_in(self, graph: EntityGraph, d: Node, now: float) -> List[Chain]:
        edges = self._inbound(graph, d, FAN_IN, now)
        sources = {e.src for e in edges}
        if len(sources) < self.fan_in_min:
            return []
        top = max(edges, key=lambda e: (e.count, e.last_seen))
        return [Chain(
            pattern="fan_in", key=("fan_in", d.id),
            src=_ip(top.src), dst=_ip(d.id),
            entities=[d.id] + sorted(sources),
            edges=sorted(e.key for e in edges),
            stages=sorted({e.stage for e in edges}),
            alert_ids=sorted({i for e in edges for i in e.alert_ids}),
            strong=any(e.strong for e in edges),
            origins=sorted({o for e in edges for o in e.origins}),
            first_ts=min(e.first_seen for e in edges),
            last_ts=max(e.last_seen for e in edges),
            description=f"{len(sources)} sources attacked {_ip(d.id)}",
            extra={"source_count": len(sources)},
        )]
