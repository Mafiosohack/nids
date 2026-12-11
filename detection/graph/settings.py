"""Graph-layer settings. Every knob is an environment variable, like the rest
of main.py, so changing the window is a restart, never a code edit.

  NIDS_GRAPH_MODE            off | shadow (default) | emit
                             shadow: would-fire chains go to the shadow log only
                             emit:   chains are published as GRAPH_* alerts
  NIDS_GRAPH_WINDOW          sliding window, seconds (default: NIDS_CORRELATION_WINDOW, 600)
  NIDS_GRAPH_SWEEP_SEC       how often expired state is evicted (default 30)
  NIDS_GRAPH_MAX_NODES       hard cap; least-recently-seen evicted beyond it (100000)
  NIDS_GRAPH_MAX_HOPS        cap on the query API's hops (3)
  NIDS_GRAPH_FAN_IN_MIN      distinct sources for a fan-in chain (3)
  NIDS_GRAPH_FORGEABLE       suppress (default) | downgrade - chains whose every
                             step a spoofed packet could produce
  NIDS_GRAPH_RETENTION       flat (default) | priority
  NIDS_GRAPH_EXTRA_TTL       priority retention bonus, seconds (1800)
  NIDS_GRAPH_PRIORITY_MIN    severity that earns the bonus (critical)
  NIDS_GRAPH_SHADOW_LOG      JSONL path ("" disables) (logs/graph_shadow.jsonl)

WINDOW TRADEOFF: longer = deeper correlation (slower chains connect), more
memory, slower queries; shorter = cheaper, misses chains whose steps are
further apart. Memory is bounded by (distinct entities per window) plus the
per-node / per-edge id caps and NIDS_GRAPH_MAX_NODES. See eviction.py for the
low-and-slow limitation that no window size removes.
"""

from dataclasses import dataclass
from typing import Mapping, Optional

from detection.rules import SEVERITY_ORDER

MODES = ("off", "shadow", "emit")


@dataclass
class GraphSettings:
    mode: str = "shadow"
    window_sec: float = 600.0
    sweep_interval_sec: float = 30.0
    max_nodes: int = 100_000
    max_alert_ids_per_node: int = 50
    max_alert_ids_per_edge: int = 20
    max_ports_per_edge: int = 32
    max_hops: int = 3
    fan_in_min_sources: int = 3
    pivot_require_internal: bool = True
    forgeable_policy: str = "suppress"
    retention: str = "flat"
    extra_ttl_sec: float = 1800.0
    priority_min_severity: str = "critical"
    shadow_log: Optional[str] = "logs/graph_shadow.jsonl"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"NIDS_GRAPH_MODE must be one of {MODES}, not {self.mode!r}")
        if self.window_sec <= 0:
            raise ValueError("NIDS_GRAPH_WINDOW must be > 0")
        if self.sweep_interval_sec <= 0:
            raise ValueError("NIDS_GRAPH_SWEEP_SEC must be > 0")
        for name in ("max_nodes", "max_alert_ids_per_node", "max_alert_ids_per_edge",
                     "max_hops", "fan_in_min_sources"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.forgeable_policy not in ("suppress", "downgrade"):
            raise ValueError("NIDS_GRAPH_FORGEABLE must be suppress or downgrade")
        if self.retention not in ("flat", "priority"):
            raise ValueError("NIDS_GRAPH_RETENTION must be flat or priority")
        if self.extra_ttl_sec < 0:
            raise ValueError("NIDS_GRAPH_EXTRA_TTL must be >= 0")
        if self.priority_min_severity not in SEVERITY_ORDER or \
                SEVERITY_ORDER[self.priority_min_severity] == 0:
            raise ValueError("NIDS_GRAPH_PRIORITY_MIN must be low|medium|high|critical")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None,
                 default_window: float = 600.0) -> "GraphSettings":
        import os
        env = os.environ if env is None else env

        def get(name, default, conv=str):
            raw = env.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            try:
                return conv(str(raw).strip())
            except ValueError:
                raise ValueError(f"{name}={raw!r} is not valid") from None

        shadow = env.get("NIDS_GRAPH_SHADOW_LOG")
        return cls(
            mode=get("NIDS_GRAPH_MODE", "shadow").lower(),
            window_sec=get("NIDS_GRAPH_WINDOW", float(default_window), float),
            sweep_interval_sec=get("NIDS_GRAPH_SWEEP_SEC", 30.0, float),
            max_nodes=get("NIDS_GRAPH_MAX_NODES", 100_000, int),
            max_hops=get("NIDS_GRAPH_MAX_HOPS", 3, int),
            fan_in_min_sources=get("NIDS_GRAPH_FAN_IN_MIN", 3, int),
            forgeable_policy=get("NIDS_GRAPH_FORGEABLE", "suppress").lower(),
            retention=get("NIDS_GRAPH_RETENTION", "flat").lower(),
            extra_ttl_sec=get("NIDS_GRAPH_EXTRA_TTL", 1800.0, float),
            priority_min_severity=get("NIDS_GRAPH_PRIORITY_MIN", "critical").lower(),
            shadow_log=("logs/graph_shadow.jsonl" if shadow is None else (shadow.strip() or None)),
        )
