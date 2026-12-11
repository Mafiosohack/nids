"""Published alert -> graph Observation. Decides what enters the graph.

The graph consumes the pipeline's OUTPUT (after dedup, suppression and
attribution) and applies the same trust rules the per-source CorrelationEngine
does, so a forged packet cannot get further here than it can there:

  * correlation-tier alerts (CORRELATED_INCIDENT, ACTIVE_INTRUSION, GRAPH_*)
    are derived, never input - output must not become input
  * analyst-suppressed alerts (triage false_positive) stay out
  * src_semantics "unknown" (ARP, distributed scans) and exploit payloads whose
    source the handshake check could not verify stay out
  * src_semantics "target": the alert is filed under the victim, so it is
    recorded as behaviour ON that host, never as that host attacking someone
  * src / dst must be IP addresses (hostnames only through `resolve`)

STRENGTH. A chain needs at least one step a single spoofed packet cannot
produce (see GraphCorrelator._decide). Weak evidence:
  - signature-tier rules: one packet, any source address
  - rules that count SYNs (or bare packets) and never see a handshake: SYN /
    slow / distributed / fragmented scans, brute force, floods, the
    outbound-SYN rule, the traffic-rate anomaly
  - the ML sensor: flow features built from packets
Strong: rules that need a completed handshake or a verified payload source,
and the log-based sensors (host, cloud), whose evidence is not a packet.
"""

import ipaddress
from typing import Callable, Optional

from detection.rules import (EXTERNAL_SENSOR_STAGES, RULES, TIER_CORRELATION,
                             TIER_ML, TIER_SIGNATURE, resolve_rule)

from .model import UNSTAGED, Observation

WEAK_RULES = frozenset({
    "TCP_SYN_SCAN", "SCAN_SLOW_RATE", "SCAN_DISTRIBUTED", "SCAN_FRAGMENTED",
    "BRUTEFORCE_STANDARD_RATE", "BRUTEFORCE_LOW_RATE",
    "FLOOD_SYN", "FLOOD_PACKET_RATE", "FLOOD_UDP_AMPLIFICATION",
    "BEHAVIOR_UNEXPECTED_OUTBOUND", "ANOMALY_TRAFFIC_BASELINE",
})
WEAK_SENSORS = frozenset({"ml"})

DERIVED = "derived"


def normalize_ip(value) -> Optional[str]:
    if not value or not isinstance(value, str):
        return None
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def stage_of(alert: dict) -> str:
    """The alert's kill-chain stage. Live alerts carry `kill_chain_stage`; rows
    read back from the alerts table do not (the column does not exist), so it
    is re-derived exactly as main.generate_alert / _mitre_for derive it."""
    stage = alert.get("kill_chain_stage")
    if stage:
        return stage
    rule = resolve_rule(alert.get("rule_id"), alert.get("type"))
    if rule is not None and rule.stage:
        return rule.stage
    ext = EXTERNAL_SENSOR_STAGES.get(alert.get("type") or "")
    return ext[0] if ext else UNSTAGED


def is_derived(alert: dict) -> bool:
    rule = RULES.get(alert.get("rule_id") or "")
    return (rule is not None and rule.tier == TIER_CORRELATION) or \
        alert.get("tier") == TIER_CORRELATION


class Evidence:
    def __init__(self, is_internal: Callable[[str], bool],
                 resolve: Optional[Callable[[str], Optional[str]]] = None):
        self.is_internal = is_internal
        self.resolve = resolve          # hostname -> IP (main.HOST_ADDRESSES)
        self.last_skip = ""

    def _ip(self, value) -> Optional[str]:
        ip = normalize_ip(value)
        if ip is None and value and self.resolve is not None:
            ip = normalize_ip(self.resolve(value))
        return ip

    def strong(self, alert: dict) -> bool:
        reporter = (alert.get("details") or {}).get("reported_by")
        if reporter:
            return reporter not in WEAK_SENSORS
        rule = RULES.get(alert.get("rule_id") or "")
        if rule is None:
            return False
        return rule.tier not in (TIER_SIGNATURE, TIER_ML) and rule.rule_id not in WEAK_RULES

    def observe(self, alert: dict, ts: float, attach_id: bool = True) -> Optional[Observation]:
        """The Observation for `alert`, or None (reason in self.last_skip)."""
        if is_derived(alert):
            self.last_skip = DERIVED
            return None
        if (alert.get("triage_status") or "").lower() == "false_positive":
            self.last_skip = "analyst-suppressed"
            return None
        details = alert.get("details") or {}
        rule = RULES.get(alert.get("rule_id") or "")
        semantics = rule.src_semantics if rule else "actor"
        if details.get("source_verified") is False:
            semantics = "unknown"
        if semantics == "unknown":
            self.last_skip = "source not attributable"
            return None
        src = self._ip(alert.get("src"))
        if src is None:
            self.last_skip = "src is not an IP"
            return None
        dst = self._ip(alert.get("dst"))
        port = None
        for k in ("dst_port", "listening_port", "target_port"):
            if isinstance(details.get(k), int):
                port = details[k]
                break
        self.last_skip = ""
        return Observation(
            alert_id=alert.get("id"), ts=float(ts),
            rule_id=alert.get("rule_id") or alert.get("type") or "?",
            stage=stage_of(alert),
            severity=(alert.get("severity") or "medium").lower(),
            src=src, dst=dst if dst != src else None,
            role="target" if semantics == "target" else "actor",
            strong=self.strong(alert),
            origin=details.get("reported_by") or "packet",
            port=port, attach_id=attach_id,
        )
