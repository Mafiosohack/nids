"""Eviction policies: how long graph state stays correlatable.

The graph only ever holds a bounded recent window; this module decides what
"recent" means. Policies are pluggable (EvictionPolicy); main.py picks one from
NIDS_GRAPH_RETENTION, and GraphCorrelator(policy=...) accepts any other.

  FlatWindowPolicy         everything expires window_sec after its last activity
  PriorityRetentionPolicy  as flat, plus extra_ttl_sec for state touched by an
                           alert at or above min_severity, or by a matched chain

WINDOW TRADEOFF (NIDS_GRAPH_WINDOW, default 600 s):
  longer  -> deeper correlation (slower chains connect), more memory, slower
             traversal and pattern evaluation
  shorter -> cheaper and faster, but misses chains whose steps are further
             apart than the window

LOW-AND-SLOW LIMITATION (by design, written down on purpose):
  An attacker who spaces steps further apart than the retention horizon
  (window, or window + extra TTL for priority state) is never correlated here:
  the earlier step is evicted before the later one arrives. Example: one probe
  every 15 minutes, an exploit an hour later, exfiltration the next day.
  Priority retention narrows the gap only for entities that already raised a
  high-severity alert; activity quiet enough to stay low-severity is not
  extended. Low-and-slow campaigns need a different tool - long-horizon queries
  over the alerts table (indexed on created_at) or the SCAN_SLOW_RATE detector -
  not a bigger in-memory window.
"""

from abc import ABC, abstractmethod

from detection.rules import severity_rank

from .model import Edge, Node, StageStat


class EvictionPolicy(ABC):
    """Decides when graph objects expire. Must be cheap and side-effect free."""

    name = "abstract"

    @property
    @abstractmethod
    def horizon_sec(self) -> float:
        """Longest any object can be retained. Bounds the replay on restart."""

    @abstractmethod
    def node_expires_at(self, node: Node) -> float: ...

    @abstractmethod
    def edge_expires_at(self, edge: Edge) -> float: ...

    @abstractmethod
    def stat_expires_at(self, node: Node, stat: StageStat) -> float: ...

    def node_live(self, node: Node, now: float) -> bool:
        return self.node_expires_at(node) > now

    def edge_live(self, edge: Edge, now: float) -> bool:
        return self.edge_expires_at(edge) > now

    def stat_live(self, node: Node, stat: StageStat, now: float) -> bool:
        return self.stat_expires_at(node, stat) > now

    def describe(self) -> dict:
        return {"policy": self.name, "horizon_seconds": self.horizon_sec}


class FlatWindowPolicy(EvictionPolicy):
    name = "flat_window"

    def __init__(self, window_sec: float):
        if window_sec <= 0:
            raise ValueError("window_sec must be > 0")
        self.window = float(window_sec)

    @property
    def horizon_sec(self) -> float:
        return self.window

    def node_expires_at(self, node: Node) -> float:
        return node.last_seen + self.window

    def edge_expires_at(self, edge: Edge) -> float:
        return edge.last_seen + self.window

    def stat_expires_at(self, node: Node, stat: StageStat) -> float:
        return stat.last_ts + self.window

    def describe(self) -> dict:
        return dict(super().describe(), window_seconds=self.window)


class PriorityRetentionPolicy(FlatWindowPolicy):
    """Flat window plus extra_ttl_sec for suspicious or confirmed state:
    severity >= min_severity (default "critical" - most packet rules are
    already "high", so "high" would extend nearly everything and multiply
    memory by about (window + extra) / window), or part of a matched chain.
    Memory bound: base rate x window + priority rate x (window + extra)."""

    name = "priority_retention"

    def __init__(self, window_sec: float, extra_ttl_sec: float,
                 min_severity: str = "critical"):
        super().__init__(window_sec)
        if extra_ttl_sec < 0:
            raise ValueError("extra_ttl_sec must be >= 0")
        self.min_rank = severity_rank(min_severity)
        if self.min_rank == 0:
            raise ValueError(f"min_severity must be low..critical, not {min_severity!r}")
        self.extra = float(extra_ttl_sec)
        self.min_severity = min_severity

    @property
    def horizon_sec(self) -> float:
        return self.window + self.extra

    def _bonus(self, priority: bool) -> float:
        return self.extra if priority else 0.0

    def node_expires_at(self, node: Node) -> float:
        prio = node.in_chain or node.max_severity >= self.min_rank
        return node.last_seen + self.window + self._bonus(prio)

    def edge_expires_at(self, edge: Edge) -> float:
        prio = edge.in_chain or edge.max_severity >= self.min_rank
        return edge.last_seen + self.window + self._bonus(prio)

    def stat_expires_at(self, node: Node, stat: StageStat) -> float:
        prio = node.in_chain or stat.max_severity >= self.min_rank
        return stat.last_ts + self.window + self._bonus(prio)

    def describe(self) -> dict:
        return dict(super().describe(), extra_ttl_seconds=self.extra,
                    min_severity=self.min_severity)
