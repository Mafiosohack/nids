# Entity-graph correlation: operator notes

`detection/graph/` adds cross-entity correlation over a sliding window. It
**complements** the per-source correlation engine (`detection/correlation.py`,
`GET /incidents`); it does not replace it.

| | Per-source engine (`/incidents`) | Entity graph (`/graph/...`) |
|---|---|---|
| Groups by | source IP only (by design) | relationships between entities |
| Answers | "is ONE source advancing through the kill chain?" | "did an attack cross from one host to another?" "are many sources converging on one target?" |
| Raises | `CORRELATED_INCIDENT`, `ACTIVE_INTRUSION` | `GRAPH_PIVOT_CHAIN`, `GRAPH_FAN_IN` |

## Where it sits

```
detectors / POST /alert -> DetectionPipeline.publish()
                             | dedup, analyst suppression, attribution
                             |-> per-source CorrelationEngine   (unchanged)
                             '-> main._on_published_alert -> alerts table
                                                        '-> GRAPH.on_alert
                                 main._on_repeat_alert ----> GRAPH.on_repeat
GRAPH pattern match -> (emit mode) publish_finding(GRAPH_*) -> same pipeline
```

The graph consumes **published alerts only**. It never sees packets and never
changes detection, dedup or the per-source engine. Its `GRAPH_*` alerts are
correlation-tier, so neither engine takes them back as input. It holds entity
ids, relationships, counts and **alert ids**. The full alerts stay in the alerts
table and the pipeline's AlertStore. No LLM, no planner, no network access.

## What enters the graph

The same trust rules the per-source engine applies (`detection/graph/evidence.py`):

- Correlation-tier alerts are never input.
- Alerts an analyst suppressed (triage `false_positive`) stay out.
- `src_semantics = unknown` stays out: ARP spoofing, distributed scans, and
  exploit payloads whose source the handshake check could not verify.
- `src_semantics = target` (a new listening port, data staging) is recorded as
  behaviour **on** that host, never as that host attacking someone.
- src/dst must be IPs. Hostnames from the host sensor resolve through
  `assets.json` `host_addresses`, or are dropped.

## Patterns

| Pattern | Shape | Severity | Fires once per window per |
|---|---|---|---|
| Pivot Chain | X does recon, credential access or initial access against **internal** Y; then Y shows post-access behaviour (lateral movement, C2, staging, exfil, a new listening port...) | critical | (X, Y) |
| Fan-In Attack | ≥ `NIDS_GRAPH_FAN_IN_MIN` (3) distinct sources do recon, credential access or initial access against one target | high | target |

**Forgeable gating.** A chain needs at least one step a single spoofed packet
cannot produce. Signature rules, SYN-counting rules (SYN, slow, distributed and
fragmented scans, brute force, floods), the outbound-SYN rule and the ML sensor
are weak. Handshake- or payload-based rules and the host/cloud log sensors are
strong. With every step weak, the chain is logged as `gated` and not raised
(`NIDS_GRAPH_FORGEABLE=suppress`). With `=downgrade` it is raised at medium
instead.

## Rollout

1. Run with the default `NIDS_GRAPH_MODE=shadow`. Chains are decided and written
   to `logs/graph_shadow.jsonl`, and nothing is published.
2. Review: `python -m detection.graph.shadow logs/graph_shadow.jsonl`. Check a
   few pivot / fan-in entities by hand with `GET /graph/entity/<ip>`, and against
   `GET /incidents`.
3. Set `NIDS_GRAPH_MODE=emit` and restart. Chains are now published as
   `GRAPH_*` alerts alongside the per-source incidents.

## API (role: `view_alerts`)

- `GET /graph/entity/{ip}?hops=2&include_alerts=true`: the N-hop
  neighbourhood inside the window, the chains it currently matches, and the
  full alerts (from the AlertStore, else the alerts table).
- `GET /graph/stats`: graph size, counters, skip reasons, active policy.
- `GET /status` includes `graph`. `DELETE /alerts` also clears the graph.

## Restart

On startup the graph is rebuilt from the alerts table. It reads every row whose
`created_at` (last seen) is inside the retention horizon, using the existing
`idx_alerts_created` index. Each row is replayed at first-seen (`timestamp`)
and again at last-seen, so order-dependent patterns see what they saw live.
Suppression is restored from stored `GRAPH_*` rows, and one evaluation pass
recovers a chain lost to a crash, once.

## Window and memory

All settings are environment variables (`detection/graph/settings.py`).
`NIDS_GRAPH_WINDOW` (default `NIDS_CORRELATION_WINDOW`, 600 s) is the main knob:

- **Longer:** deeper correlation, more memory, slower queries.
- **Shorter:** cheaper, but misses chains whose steps are further apart.

Memory is bounded by the distinct entities per window, plus per-node/edge id
caps and `NIDS_GRAPH_MAX_NODES`. A soak test (`tests/test_graph_layer.py`)
measures it as flat under sustained traffic of ever-new IPs.

`NIDS_GRAPH_RETENTION=priority` keeps entities touched by a
`NIDS_GRAPH_PRIORITY_MIN` (critical) alert, or by a matched chain, for
`NIDS_GRAPH_EXTRA_TTL` beyond the window. Other policies plug in through
`EvictionPolicy`.

**Low-and-slow limitation.** Steps spaced further apart than the retention
horizon are never correlated here; see `detection/graph/eviction.py`. That
needs long-horizon queries over the alerts table, not a bigger in-memory
window.
