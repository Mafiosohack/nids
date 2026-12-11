"""GraphCorrelator - the graph layer's single entry point.

Where it sits (main.py wiring):

    detectors -> DetectionPipeline.publish() -> dedup -> AlertStore
                   |  on_alert(alert)  -> persisted -> GraphCorrelator.on_alert
                   |  on_repeat(rec)   -> persisted -> GraphCorrelator.on_repeat
                   '- per-source CorrelationEngine (unchanged, upstream of us)

It consumes published alerts only: it never sees packets, never changes
detection, dedup or the per-source engine, and its own GRAPH_* alerts are
correlation-tier, so neither engine takes them back as input. Reactive: each
alert is applied to the graph and patterns are evaluated around the entities it
touched. Deterministic: no planner, no LLM, no network access.

Modes (NIDS_GRAPH_MODE):
  off     nothing is recorded
  shadow  the graph is built and chains are decided, but only written to the
          shadow log (default - evaluate on real traffic first)
  emit    chains are published through `emit` as GRAPH_* alerts

Suppression: a chain fires once per window for the same pattern + anchor
entities. Gated (all-forgeable) chains use a separate key, so a strong version
of the same chain can still fire later.
"""

import threading
import time
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .eviction import EvictionPolicy, FlatWindowPolicy, PriorityRetentionPolicy
from .evidence import DERIVED, Evidence, is_derived, normalize_ip
from .model import ip_node_id
from .patterns import RULE_IDS, Chain, PatternMatcher
from .settings import GraphSettings
from .shadow import ShadowLog
from .store import EntityGraph

Emit = Callable[[Chain, str, bool], Any]        # (chain, severity, gated)

# A repeat (the same alert again) re-evaluates patterns at most this often per
# entity: repeats arrive at packet rate on the capture thread.
REPEAT_EVAL_INTERVAL_SEC = 1.0
_TS_FORMAT = "%Y-%m-%d %H:%M:%S"


def build_policy(s: GraphSettings) -> EvictionPolicy:
    if s.retention == "priority":
        return PriorityRetentionPolicy(s.window_sec, s.extra_ttl_sec, s.priority_min_severity)
    return FlatWindowPolicy(s.window_sec)


class GraphCorrelator:
    def __init__(self, settings: GraphSettings, is_internal: Callable[[str], bool],
                 resolve: Optional[Callable[[str], Optional[str]]] = None,
                 emit: Optional[Emit] = None, clock: Callable[[], float] = time.time,
                 policy: Optional[EvictionPolicy] = None,
                 shadow: Optional[ShadowLog] = None):
        self.settings = settings
        self.clock = clock
        self.emit = emit
        self.policy = policy or build_policy(settings)
        self.graph = EntityGraph(is_internal, settings.max_alert_ids_per_node,
                                 settings.max_alert_ids_per_edge,
                                 settings.max_ports_per_edge, settings.max_nodes)
        self.evidence = Evidence(is_internal, resolve)
        self.matcher = PatternMatcher(self.policy, settings.fan_in_min_sources,
                                      settings.pivot_require_internal)
        self.shadow = shadow if shadow is not None else ShadowLog(settings.shadow_log)
        self.suppressed: Dict[Tuple, float] = {}        # key -> expires at
        self._repeat_eval: Dict[str, float] = {}        # node id -> last evaluated
        self.counters = {"ingested": 0, "repeats": 0, "skipped": 0,
                         "chains_emitted": 0, "chains_shadow": 0, "chains_gated": 0,
                         "chains_suppressed": 0, "emit_errors": 0,
                         "evicted_nodes": 0, "evicted_edges": 0, "sweeps": 0}
        self.skip_reasons: Counter = Counter()
        self._sweeper: Optional[threading.Thread] = None
        self._stop = threading.Event()

    @property
    def mode(self) -> str:
        return self.settings.mode

    @property
    def horizon_sec(self) -> float:
        return self.policy.horizon_sec

    # ── live input ────────────────────────────────────────────────────────────
    def on_alert(self, alert: Dict[str, Any], ts: Optional[float] = None) -> List[Chain]:
        """A new alert survived dedup. Returns the chains emitted because of it."""
        if self.mode == "off":
            return []
        ts = self.clock() if ts is None else ts
        decided = []
        with self.graph.lock:
            touched = self._apply(alert, ts, attach=True)
            if touched:
                decided = self._evaluate(touched, ts, replay=False)
        return self._emit(decided)                      # outside the lock

    def on_repeat(self, rec: Dict[str, Any], ts: Optional[float] = None) -> List[Chain]:
        """The same alert again (folded into its record by dedup): keeps its
        entities alive and counts on the edge; adds no alert id."""
        if self.mode == "off":
            return []
        ts = self.clock() if ts is None else ts
        decided = []
        with self.graph.lock:
            touched = self._apply(rec, ts, attach=False)
            if touched:
                self.counters["repeats"] += 1
                due = [n for n in touched
                       if ts - self._repeat_eval.get(n, float("-inf")) >= REPEAT_EVAL_INTERVAL_SEC]
                for n in due:
                    self._repeat_eval[n] = ts
                if due:
                    decided = self._evaluate(due, ts, replay=False)
        return self._emit(decided)

    def _apply(self, alert: Dict[str, Any], ts: float, attach: bool) -> Tuple[str, ...]:
        obs = self.evidence.observe(alert, ts, attach_id=attach)
        if obs is None:
            if self.evidence.last_skip == DERIVED:
                self._note_derived(alert, ts)
            elif attach:
                self.counters["skipped"] += 1
                self.skip_reasons[self.evidence.last_skip] += 1
            return ()
        if attach:
            self.counters["ingested"] += 1
        return self.graph.add(obs)

    # ── decisions ─────────────────────────────────────────────────────────────
    def _evaluate(self, node_ids: Iterable[str], now: float, replay: bool) -> list:
        out = []
        for chain in self.matcher.evaluate(self.graph, node_ids, now):
            d = self._decide(chain, now, replay)
            if d:
                out.append(d)
        return out

    def _decide(self, chain: Chain, now: float, replay: bool):
        gated = not chain.strong
        key = chain.key + (("gated",) if gated else ())
        if self.suppressed.get(key, 0) > now:
            self.counters["chains_suppressed"] += 1
            return None
        self.suppressed[key] = now + self.settings.window_sec
        self._mark_chain(chain.entities, chain.edges)
        severity = chain.severity
        emit = self.mode == "emit" and self.emit is not None
        if gated:
            self.counters["chains_gated"] += 1
            if self.settings.forgeable_policy == "suppress":
                emit = False
            else:
                severity = "medium"
        self.shadow.decision(dict(chain.details(), rule_id=chain.rule_id, src=chain.src,
                                  dst=chain.dst, description=chain.description),
                             mode=self.mode, emitted=emit, gated=gated,
                             severity=severity, replay=replay)
        if not emit:
            self.counters["chains_shadow"] += 1
            return None
        return chain, severity, gated

    def _emit(self, decided) -> List[Chain]:
        # Outside the graph lock: emit re-enters the alert pipeline, whose
        # on_alert comes straight back here (as derived input).
        out = []
        for chain, severity, gated in decided:
            try:
                self.emit(chain, severity, gated)
                self.counters["chains_emitted"] += 1
                out.append(chain)
            except Exception as e:                       # never break publishing
                self.counters["emit_errors"] += 1
                print(f"[GRAPH][WARN] could not publish {chain.rule_id}: {e!r}")
        return out

    def _note_derived(self, alert: Dict[str, Any], ts: float) -> None:
        """A GRAPH_* alert came back (live, or a stored row on replay): restore
        its suppression and mark its entities. Other derived alerts are ignored."""
        if alert.get("rule_id") not in RULE_IDS.values():
            return
        d = alert.get("details") or {}
        key = d.get("suppression_key")
        if isinstance(key, list) and key:
            k = tuple(str(x) for x in key) + (("gated",) if d.get("gated") else ())
            self.suppressed[k] = max(self.suppressed.get(k, 0), ts + self.settings.window_sec)
        self._mark_chain(d.get("entities") or [], [tuple(e) for e in d.get("edges") or []])

    def _mark_chain(self, entities, edges) -> None:
        for nid in entities:
            node = self.graph.get_node(nid)
            if node is not None:
                node.in_chain = True
        for key in edges:
            if len(key) == 3:
                edge = self.graph.get_edge(tuple(key))
                if edge is not None:
                    edge.in_chain = True

    # ── eviction ──────────────────────────────────────────────────────────────
    def sweep(self, now: Optional[float] = None) -> Dict[str, int]:
        now = self.clock() if now is None else now
        p = self.policy
        ev_edges = ev_nodes = 0
        with self.graph.lock:
            for edge in [e for e in self.graph.all_edges() if not p.edge_live(e, now)]:
                self.graph.remove_edge(edge.key)
                ev_edges += 1
            for node in list(self.graph.nodes.values()):
                for table in node.stat_tables():
                    for stage in [s for s, st in table.items() if not p.stat_live(node, st, now)]:
                        del table[stage]
                if not p.node_live(node, now) and not self.graph.out.get(node.id) \
                        and not self.graph.inn.get(node.id):
                    self.graph.remove_node(node.id)
                    ev_nodes += 1
            for key in [k for k, exp in self.suppressed.items() if exp <= now]:
                del self.suppressed[key]
            for nid in [n for n in self._repeat_eval if n not in self.graph.nodes]:
                del self._repeat_eval[nid]
        self.counters["evicted_nodes"] += ev_nodes
        self.counters["evicted_edges"] += ev_edges
        self.counters["sweeps"] += 1
        return {"nodes": ev_nodes, "edges": ev_edges}

    def start_sweeper(self) -> None:
        if self.mode == "off" or self._sweeper is not None:
            return
        self._stop.clear()

        def run():
            while not self._stop.wait(self.settings.sweep_interval_sec):
                try:
                    self.sweep()
                except Exception as e:
                    print(f"[GRAPH][WARN] sweep failed: {e!r}")

        self._sweeper = threading.Thread(target=run, name="graph-sweeper", daemon=True)
        self._sweeper.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sweeper is not None:
            self._sweeper.join(timeout=5)
            self._sweeper = None
        self.shadow.close()

    # ── persistence / replay ──────────────────────────────────────────────────
    def replay(self, rows: Iterable[Dict[str, Any]], now: Optional[float] = None) -> Dict:
        """Rebuild from the alerts table (rows inside the retention horizon).

        `timestamp` is when the alert was first seen, `created_at` when it was
        last seen (repeats move it). Each row is replayed at first-seen and
        touched again at last-seen, in time order, so pattern ORDER checks see
        the same sequence they saw live. Nothing fires during the rebuild; then
        one evaluation pass (suppression restored from stored GRAPH_* rows)
        recovers chains lost in a crash, without repeating ones that fired."""
        now = self.clock() if now is None else now
        if self.mode == "off":
            return {"replayed": 0, "recovered_chains": 0, **self.graph.stats()}
        events = []
        n = 0
        for row in rows:
            n += 1
            last = float(row.get("created_at") or now)
            first = _parse_ts(row.get("timestamp"), default=last)
            first = min(first, last)
            events.append((first, 0, n, row, True))
            if last > first:
                events.append((last, 1, n, row, False))
        events.sort(key=lambda e: (e[0], e[1], e[2]))
        with self.graph.lock:
            derived = []
            for ts, _, _, row, first_seen in events:
                if is_derived(row):
                    derived.append((row, ts))
                elif first_seen:
                    self._apply(row, ts, attach=True)
                else:
                    obs = self.evidence.observe(row, ts, attach_id=False)
                    if obs is not None:
                        self.graph.add(obs)
            for row, ts in derived:          # after entities exist, so marks land
                self._note_derived(row, ts)
        self.sweep(now)
        with self.graph.lock:
            decided = self._evaluate(list(self.graph.nodes), now, replay=True)
        recovered = self._emit(decided)
        return {"replayed": n, "recovered_chains": len(recovered), **self.graph.stats()}

    # ── queries ───────────────────────────────────────────────────────────────
    def query(self, entity: str, hops: int = 2, now: Optional[float] = None) -> Dict:
        """N-hop neighbourhood of one entity inside the window, plus the chains
        it currently matches. Alert ids only; the caller loads the alerts."""
        now = self.clock() if now is None else now
        ip = normalize_ip(entity)
        if ip is None:
            raise ValueError(f"not an IP address: {entity!r}")
        hops = max(1, min(int(hops), self.settings.max_hops))
        with self.graph.lock:
            sub = self.graph.subgraph(ip_node_id(ip), hops,
                                      edge_ok=lambda e: self.policy.edge_live(e, now))
            chains = self.matcher.evaluate(self.graph, [n["id"] for n in sub["nodes"]], now)
        sub["chains"] = [dict(c.details(), rule_id=c.rule_id, src=c.src, dst=c.dst,
                              description=c.description) for c in chains]
        sub["window"] = self.policy.describe()
        sub["mode"] = self.mode
        return sub

    def clear(self) -> None:
        with self.graph.lock:
            self.graph.clear()
            self.suppressed.clear()
            self._repeat_eval.clear()

    def stats(self) -> Dict:
        with self.graph.lock:
            sup = len(self.suppressed)
        return dict(self.counters, **self.graph.stats(), mode=self.mode,
                    suppression_keys=sup, skip_reasons=dict(self.skip_reasons),
                    **self.policy.describe())


def _parse_ts(value, default: float) -> float:
    try:
        return time.mktime(time.strptime(str(value), _TS_FORMAT))
    except (TypeError, ValueError, OverflowError):
        return default
