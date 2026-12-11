"""Entity-graph correlation layer (detection/graph) - unit level.

The graph sits AFTER the pipeline: it consumes published alerts (dicts shaped
like DetectionPipeline.publish() output) and never sees packets. The per-source
CorrelationEngine is upstream of it and untouched; these tests cover what that
engine cannot see by design - chains that cross entities.
"""

import gc
import os
import shutil
import tempfile
import time
import tracemalloc
import unittest

from helpers import FakeClock

from detection.graph import GraphCorrelator, GraphSettings
from detection.graph.eviction import FlatWindowPolicy, PriorityRetentionPolicy
from detection.graph.evidence import Evidence
from detection.rules import RULES

ATTACKER = "203.0.113.5"
PIVOT = "192.168.56.20"
TARGET2 = "192.168.56.30"
OUTSIDE = "198.51.100.9"


def internal(ip: str) -> bool:
    return ip.startswith(("192.168.", "10."))


_ids = iter(range(1, 10_000_000))


def alert(rule_id, src, dst=None, *, severity=None, stage="__rule__",
          reported_by=None, triage="new", aid=None, **details):
    """A published alert, shaped like DetectionPipeline.publish() output."""
    rule = RULES.get(rule_id)
    d = dict(details)
    if reported_by:
        d["reported_by"] = reported_by
    return {
        "id": next(_ids) if aid is None else aid,
        "rule_id": rule_id,
        "type": rule.title if rule else rule_id,
        "severity": severity or (rule.severity if rule else "medium"),
        "src": src, "dst": dst, "protocol": "TCP", "message": "m",
        "timestamp": "2026-12-11 10:00:00",
        "details": d,
        "tier": rule.tier if rule else None,
        "kill_chain_stage": (rule.stage if rule else None) if stage == "__rule__" else stage,
        "triage_status": triage,
    }


class GraphCase(unittest.TestCase):
    def make(self, emit=True, **overrides):
        self.clock = FakeClock()
        self.emitted = []
        cfg = dict(mode="emit" if emit else "shadow", window_sec=600,
                   sweep_interval_sec=30, shadow_log=None)
        cfg.update(overrides)
        self.g = GraphCorrelator(GraphSettings(**cfg), is_internal=internal,
                                 emit=lambda c, sev, gated: self.emitted.append((c, sev, gated)),
                                 clock=self.clock)
        return self.g

    def feed(self, *alerts):
        for a in alerts:
            self.g.on_alert(a)
            self.clock.advance(1)

    def patterns(self):
        return [c.pattern for c, _, _ in self.emitted]


# ── Phase 1: data model + store ──────────────────────────────────────────────
class TestStore(GraphCase):
    def test_alert_creates_nodes_edge_and_attachments(self):
        g = self.make()
        a = alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True)
        self.feed(a)
        src, dst = g.graph.get_node(f"ip:{ATTACKER}"), g.graph.get_node(f"ip:{PIVOT}")
        self.assertIn(a["id"], src.alert_ids)
        self.assertIn(a["id"], dst.alert_ids)
        [edge] = g.graph.edges_from(src.id)
        self.assertEqual((edge.dst, edge.stage, edge.count), (dst.id, "initial_access", 1))
        self.assertTrue(dst.attrs["internal"])
        self.assertFalse(src.attrs["internal"])

    def test_full_alert_is_not_copied_into_the_graph(self):
        g = self.make()
        self.feed(alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, payload="x" * 5000))
        node = g.graph.get_node(f"ip:{ATTACKER}").to_dict()
        self.assertNotIn("x" * 100, repr(node), "the graph holds ids, not alerts")

    def test_repeat_counts_on_the_edge_without_a_new_id(self):
        g = self.make()
        a = alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT)
        self.feed(a)
        g.on_repeat(dict(a, count=2))
        self.clock.advance(5)
        g.on_repeat(dict(a, count=3))
        [edge] = g.graph.edges_from(f"ip:{ATTACKER}")
        self.assertEqual(edge.count, 3)
        self.assertEqual(list(edge.alert_ids), [a["id"]])
        self.assertEqual(edge.last_seen, self.clock.now)

    def test_alert_id_caps_hold(self):
        g = self.make(max_alert_ids_per_node=5, max_alert_ids_per_edge=3)
        for port in range(20):
            self.feed(alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT, dst_port=port))
        node = g.graph.get_node(f"ip:{ATTACKER}")
        [edge] = g.graph.edges_from(node.id)
        self.assertEqual(len(node.alert_ids), 5)
        self.assertEqual(node.alert_ids_dropped, 15)
        self.assertEqual(len(edge.alert_ids), 3)
        self.assertEqual(edge.count, 20)

    def test_subgraph_n_hops(self):
        g = self.make()
        self.feed(alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT),
                  alert("LATERAL_ADMIN_SWEEP", PIVOT, TARGET2),
                  alert("EXFIL_BULK_OUTBOUND", TARGET2, OUTSIDE))
        one = g.graph.subgraph(f"ip:{ATTACKER}", 1)
        two = g.graph.subgraph(f"ip:{ATTACKER}", 2)
        three = g.graph.subgraph(f"ip:{ATTACKER}", 3)
        self.assertEqual({n["id"] for n in one["nodes"]}, {f"ip:{ATTACKER}", f"ip:{PIVOT}"})
        self.assertIn(f"ip:{TARGET2}", {n["id"] for n in two["nodes"]})
        self.assertIn(f"ip:{OUTSIDE}", {n["id"] for n in three["nodes"]})

    def test_max_nodes_cap_evicts_least_recently_seen(self):
        g = self.make(max_nodes=50)
        for i in range(200):
            self.feed(alert("TCP_CONNECT_SCAN", f"203.0.113.{i % 250}", f"10.0.{i}.1"))
        self.assertLessEqual(len(g.graph.nodes), 50)
        self.assertGreater(g.graph.cap_evictions, 0)
        self.assertIn("ip:10.0.199.1", g.graph.nodes, "the newest survive")


# ── Phase 2: what enters the graph ───────────────────────────────────────────
class TestEvidence(GraphCase):
    def test_correlation_output_is_never_input(self):
        g = self.make()
        self.feed(alert("CORRELATED_INCIDENT", ATTACKER, None),
                  alert("ACTIVE_INTRUSION", ATTACKER, None))
        self.assertEqual(len(g.graph.nodes), 0)

    def test_unattributable_sources_stay_out(self):
        g = self.make()
        self.feed(alert("MITM_ARP_SPOOF", ATTACKER, PIVOT),                   # unknown
                  alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT,
                        source_verified=False))                             # unverified
        self.assertEqual(len(g.graph.nodes), 0)

    def test_analyst_suppressed_alerts_stay_out(self):
        g = self.make()
        self.feed(alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT, triage="false_positive"))
        self.assertEqual(len(g.graph.nodes), 0)

    def test_hostnames_need_a_resolver(self):
        g = self.make()
        self.feed(alert("Host Brute Force", ATTACKER, "web-prod-01",
                        stage="credential_access", reported_by="host"))
        self.assertEqual(set(g.graph.nodes), {f"ip:{ATTACKER}"}, "unresolvable dst dropped")
        g.evidence.resolve = {"web-prod-01": PIVOT}.get
        self.feed(alert("Host Brute Force", ATTACKER, "web-prod-01",
                        stage="credential_access", reported_by="host"))
        self.assertIn(f"ip:{PIVOT}", g.graph.nodes)

    def test_target_semantics_mark_the_host_not_an_attacker(self):
        g = self.make()
        self.feed(alert("BEHAVIOR_NEW_LISTENING_PORT", PIVOT, None, listening_port=4444))
        node = g.graph.get_node(f"ip:{PIVOT}")
        self.assertIn("persistence", node.on_host)
        self.assertEqual(node.as_actor, {})

    def test_strength(self):
        ev = Evidence(is_internal=internal)
        weak = ev.observe(alert("TCP_SYN_SCAN", ATTACKER, PIVOT), ts=1.0)
        sig = ev.observe(alert("TCP_NULL_SCAN", ATTACKER, PIVOT), ts=1.0)
        strong = ev.observe(alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT,
                                  source_verified=True), ts=1.0)
        cloud = ev.observe(alert("Cloud Brute Force", ATTACKER, PIVOT,
                                 stage="credential_access", reported_by="cloud"), ts=1.0)
        ml = ev.observe(alert("ML_FLOW_ANOMALY", ATTACKER, PIVOT, reported_by="ml"), ts=1.0)
        self.assertEqual((weak.strong, sig.strong, strong.strong, cloud.strong, ml.strong),
                         (False, False, True, True, False))


# ── Phase 3: eviction ────────────────────────────────────────────────────────
class TestEviction(GraphCase):
    def test_evicted_at_the_window_edge(self):
        g = self.make(window_sec=600)
        self.feed(alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT))
        g.sweep(self.clock.now + 598)
        self.assertEqual(len(g.graph.nodes), 2)
        g.sweep(self.clock.now + 601)
        self.assertEqual(len(g.graph.nodes), 0)
        self.assertEqual(g.stats()["edges"], 0)

    def test_activity_refreshes_an_entity(self):
        g = self.make(window_sec=600)
        a = alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT)
        self.feed(a)
        self.clock.advance(500)
        g.on_repeat(dict(a, count=2))
        g.sweep(self.clock.now + 400)
        self.assertEqual(len(g.graph.nodes), 2)

    def test_queries_ignore_expired_edges_between_sweeps(self):
        g = self.make(window_sec=600)
        self.feed(alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT))
        self.clock.advance(700)
        self.assertEqual(g.query(ATTACKER)["edges"], [])

    def test_window_comes_from_config_not_code(self):
        s = GraphSettings.from_env({"NIDS_GRAPH_WINDOW": "120", "NIDS_GRAPH_SWEEP_SEC": "5",
                                    "NIDS_GRAPH_MODE": "emit"})
        self.assertEqual((s.window_sec, s.sweep_interval_sec, s.mode), (120.0, 5.0, "emit"))
        self.assertEqual(GraphSettings.from_env({}, default_window=900).window_sec, 900.0)
        with self.assertRaises(ValueError):
            GraphSettings.from_env({"NIDS_GRAPH_WINDOW": "0"})
        with self.assertRaises(ValueError):
            GraphSettings.from_env({"NIDS_GRAPH_MODE": "sometimes"})

    def test_memory_flat_under_sustained_traffic(self):
        """Acceptance: fixed window, sustained traffic of ever-new IPs, memory
        stays flat. Measured, not assumed: object counts AND traced bytes."""
        g = self.make(window_sec=60, max_nodes=1_000_000)
        n = 0

        def run(seconds):
            nonlocal n
            for _ in range(seconds):
                for _ in range(20):                       # 20 alerts/s
                    n += 1
                    g.on_alert(alert("TCP_CONNECT_SCAN", f"203.0.{(n // 250) % 250}.{n % 250}",
                                     f"10.{(n // 62500) % 250}.{(n // 250) % 250}.{n % 250}"))
                self.clock.advance(1)
                if int(self.clock.now) % 10 == 0:
                    g.sweep()

        # Trace from the start: tracemalloc only sees allocations made after
        # start(), so starting it after warm-up counts the steady-state live set
        # (which replaced untraced objects) as "growth".
        tracemalloc.start()
        run(120)                                          # fill + reach steady state
        gc.collect()
        nodes_a, base = len(g.graph.nodes), tracemalloc.take_snapshot()
        run(600)                                          # 10x the window, 12k more alerts
        gc.collect()
        grown = sum(s.size_diff for s in tracemalloc.take_snapshot().compare_to(base, "filename"))
        tracemalloc.stop()
        nodes_b = len(g.graph.nodes)
        self.assertLess(nodes_b, 20 * 2 * 75, "bounded by rate x window, not by total")
        self.assertLess(abs(nodes_b - nodes_a), nodes_a * 0.2)
        self.assertLess(grown, 512 * 1024, f"memory grew {grown} bytes")


# ── Phase 4: patterns + one-query retrieval ──────────────────────────────────
class TestPatterns(GraphCase):
    def pivot_alerts(self):
        return (alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True),
                alert("EXFIL_BULK_OUTBOUND", PIVOT, OUTSIDE))

    def test_pivot_chain_fires_once_and_is_retrievable_by_one_query(self):
        """Acceptance: a multi-alert chain across >= 2 entities in the window
        comes back from ONE correlation query."""
        g = self.make()
        a1, a2 = self.pivot_alerts()
        self.feed(a1, a2)
        self.assertEqual(self.patterns(), ["pivot"])
        chain, sev, gated = self.emitted[0]
        self.assertEqual((chain.src, chain.dst, sev, gated), (ATTACKER, PIVOT, "critical", False))
        q = g.query(PIVOT, hops=1)
        self.assertEqual({a1["id"], a2["id"]} - set(q["alert_ids"]), set())
        self.assertEqual({n["id"] for n in q["nodes"]},
                         {f"ip:{ATTACKER}", f"ip:{PIVOT}", f"ip:{OUTSIDE}"})
        self.assertEqual([c["pattern"] for c in q["chains"]], ["pivot"])
        self.feed(alert("EXFIL_BULK_OUTBOUND", PIVOT, "198.51.100.10"))
        self.assertEqual(self.patterns(), ["pivot"], "suppressed for the window")

    def test_pivot_requires_order(self):
        self.make()
        a1, a2 = self.pivot_alerts()
        self.feed(a2)
        self.clock.advance(30)
        self.feed(a1)
        self.assertEqual(self.patterns(), [])

    def test_pivot_outside_the_window_does_not_fire(self):
        self.make(window_sec=600)
        a1, a2 = self.pivot_alerts()
        self.feed(a1)
        self.clock.advance(700)
        self.feed(a2)
        self.assertEqual(self.patterns(), [])

    def test_pivot_requires_an_internal_pivot(self):
        self.make()
        self.feed(alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, "198.51.100.50", source_verified=True),
                  alert("EXFIL_BULK_OUTBOUND", "198.51.100.50", OUTSIDE))
        self.assertEqual(self.patterns(), [])

    def test_pivot_via_behaviour_seen_on_the_host(self):
        """A bind shell opening on the exploited host is the pivot's second
        half even though the rule files it under the victim."""
        self.make()
        self.feed(alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True),
                  alert("BEHAVIOR_NEW_LISTENING_PORT", PIVOT, None, listening_port=6200))
        self.assertEqual(self.patterns(), ["pivot"])

    def test_fan_in_fires_once_per_window(self):
        self.make()
        for i in range(3):
            self.feed(alert("Cloud Brute Force", f"198.51.100.{20 + i}", TARGET2,
                            stage="credential_access", reported_by="cloud"))
        self.assertEqual(self.patterns(), ["fan_in"])
        self.assertEqual(self.emitted[0][1], "high")
        self.feed(alert("Cloud Brute Force", "198.51.100.99", TARGET2,
                        stage="credential_access", reported_by="cloud"))
        self.assertEqual(self.patterns(), ["fan_in"])

    def test_all_forgeable_chain_is_gated(self):
        g = self.make()
        for i in range(3):
            self.feed(alert("TCP_SYN_SCAN", f"198.51.100.{20 + i}", TARGET2))
        self.assertEqual(self.emitted, [])
        self.assertEqual(g.stats()["chains_gated"], 1)

    def test_downgrade_policy_emits_gated_chains_at_medium(self):
        self.make(forgeable_policy="downgrade")
        for i in range(3):
            self.feed(alert("TCP_SYN_SCAN", f"198.51.100.{20 + i}", TARGET2))
        self.assertEqual([(c.pattern, s, gated) for c, s, gated in self.emitted],
                         [("fan_in", "medium", True)])

    def test_shadow_mode_never_emits_but_logs(self):
        tmp = tempfile.mkdtemp()
        try:
            log = os.path.join(tmp, "shadow.jsonl")
            g = self.make(emit=False, shadow_log=log)
            self.feed(*self.pivot_alerts())
            self.assertEqual(self.emitted, [])
            self.assertEqual(g.stats()["chains_shadow"], 1)
            from detection.graph.shadow import summarize
            g.shadow.close()
            self.assertIn("pivot", summarize(log))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_mode_off_does_nothing(self):
        g = self.make(mode="off")
        self.feed(*self.pivot_alerts())
        self.assertEqual((len(g.graph.nodes), self.emitted), (0, []))

    def test_query_rejects_non_ip(self):
        g = self.make()
        with self.assertRaises(ValueError):
            g.query("not-an-ip")

    def test_hops_are_capped(self):
        g = self.make(max_hops=2)
        self.feed(alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT))
        self.assertEqual(g.query(ATTACKER, hops=50)["hops"], 2)


# ── Phase 5: rebuild from the raw store ──────────────────────────────────────
# Columns of the alerts table (main.init_db). A replayed row has ONLY these:
# no kill_chain_stage, tier or MITRE fields - the graph must re-derive them.
DB_COLUMNS = {"id", "type", "severity", "src", "dst", "protocol", "message", "timestamp",
              "details", "created_at", "rule_id", "count", "triage_status", "triage_by",
              "triage_at", "triage_note"}


def as_row(a, first, last):
    """An alerts-table row as main.db_alerts_since() returns it."""
    r = {k: v for k, v in a.items() if k in DB_COLUMNS}
    r["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(first))
    r["created_at"] = last
    return r


class TestReplay(GraphCase):
    def test_replay_rebuilds_the_same_graph(self):
        live = self.make()
        start = self.clock.now
        a1, a2 = (alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True),
                  alert("LATERAL_ADMIN_SWEEP", PIVOT, TARGET2))
        self.feed(a1, a2)
        rows = [as_row(a1, start, start), as_row(a2, start + 1, start + 1)]
        before = live.stats()

        rebuilt = self.make()
        self.clock.now = start + 2
        summary = rebuilt.replay(rows)
        self.assertEqual((summary["nodes"], summary["edges"]), (before["nodes"], before["edges"]))
        self.assertEqual(rebuilt.query(PIVOT)["alert_ids"], live.query(PIVOT)["alert_ids"])

    def test_no_duplicate_chain_after_restart(self):
        self.make()
        start = self.clock.now
        a1 = alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True)
        a2 = alert("EXFIL_BULK_OUTBOUND", PIVOT, OUTSIDE)
        self.feed(a1, a2)
        chain, sev, _ = self.emitted[0]
        chain_row = alert(chain.rule_id, chain.src, chain.dst, severity=sev,
                          stage=None, **chain.details())
        rows = [as_row(a1, start, start), as_row(a2, start + 1, start + 1),
                as_row(chain_row, start + 1, start + 1)]

        restarted = self.make()
        self.clock.now = start + 5
        restarted.replay(rows)
        self.feed(alert("EXFIL_BULK_OUTBOUND", PIVOT, "198.51.100.77"))
        self.assertEqual(self.emitted, [], "suppression restored from the chain row")

    def test_crash_before_the_chain_was_written_is_recovered_once(self):
        self.make()
        start = self.clock.now
        a1 = alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True)
        a2 = alert("EXFIL_BULK_OUTBOUND", PIVOT, OUTSIDE)
        rows = [as_row(a1, start, start), as_row(a2, start + 1, start + 1)]
        self.clock.now = start + 5
        summary = self.g.replay(rows)
        self.assertEqual((summary["recovered_chains"], self.patterns()), (1, ["pivot"]))

    def test_stage_is_rederived_for_rows_from_the_database(self):
        """The alerts table stores no kill_chain_stage. Found by the live smoke
        test: after a restart the pivot chain no longer matched."""
        g = self.make()
        start = self.clock.now
        a1 = alert("Cloud Brute Force", ATTACKER, PIVOT, stage="credential_access",
                   reported_by="cloud")
        a2 = alert("EXFIL_BULK_OUTBOUND", PIVOT, OUTSIDE, reported_by="cloud")
        self.clock.now = start + 5
        g.replay([as_row(a1, start, start), as_row(a2, start + 1, start + 1)])
        self.assertEqual([c["pattern"] for c in g.query(PIVOT)["chains"]], ["pivot"])
        node = g.graph.get_node(f"ip:{PIVOT}")
        self.assertIn("credential_access", node.as_target)
        self.assertIn("exfiltration", node.as_actor)

    def test_replay_keeps_first_seen_order_for_repeated_alerts(self):
        """created_at is LAST seen (repeats move it). Replaying on it alone
        would put a still-repeating scan after the exfil and lose the pivot."""
        self.make()
        start = self.clock.now
        a1 = alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True)
        a2 = alert("EXFIL_BULK_OUTBOUND", PIVOT, OUTSIDE)
        rows = [as_row(a1, start, start + 60), as_row(a2, start + 10, start + 10)]
        self.clock.now = start + 61
        self.g.replay(rows)
        self.assertEqual(self.patterns(), ["pivot"])


# ── Phase 6: pluggable eviction + priority retention ─────────────────────────
class TestPriorityRetention(GraphCase):
    def test_config_selects_the_policy(self):
        self.assertIsInstance(self.make().policy, FlatWindowPolicy)
        self.assertNotIsInstance(self.g.policy, PriorityRetentionPolicy)
        self.assertIsInstance(self.make(retention="priority").policy, PriorityRetentionPolicy)

    def test_priority_entity_outlives_the_window_a_normal_one_does_not(self):
        g = self.make(retention="priority", extra_ttl_sec=1800, priority_min_severity="critical")
        self.feed(alert("EXPLOIT_VSFTPD_BACKDOOR", ATTACKER, PIVOT, source_verified=True,
                        severity="critical"),
                  alert("TCP_CONNECT_SCAN", "203.0.113.77", "192.168.56.99", severity="medium"))
        g.sweep(self.clock.now + 900)
        self.assertIn(f"ip:{ATTACKER}", g.graph.nodes)
        self.assertNotIn("ip:203.0.113.77", g.graph.nodes)
        g.sweep(self.clock.now + 600 + 1800 + 5)
        self.assertNotIn(f"ip:{ATTACKER}", g.graph.nodes)

    def test_chain_membership_extends_retention(self):
        g = self.make(retention="priority", extra_ttl_sec=1800)
        for i in range(3):
            self.feed(alert("Cloud Brute Force", f"198.51.100.{20 + i}", TARGET2,
                            stage="credential_access", reported_by="cloud", severity="high"))
        g.sweep(self.clock.now + 900)
        self.assertIn(f"ip:{TARGET2}", g.graph.nodes)

    def test_replay_horizon_follows_the_policy(self):
        self.assertEqual(self.make().horizon_sec, 600)
        self.assertEqual(self.make(retention="priority", extra_ttl_sec=1800).horizon_sec, 2400)

    def test_a_custom_policy_plugs_in(self):
        class KeepInternal(FlatWindowPolicy):
            name = "keep_internal"

            def node_expires_at(self, node):
                return float("inf") if node.attrs.get("internal") else super().node_expires_at(node)

        self.clock = FakeClock()
        g = GraphCorrelator(GraphSettings(window_sec=60, shadow_log=None), is_internal=internal,
                            clock=self.clock, policy=KeepInternal(60))
        g.on_alert(alert("TCP_CONNECT_SCAN", ATTACKER, PIVOT))
        g.sweep(self.clock.now + 10_000)
        self.assertEqual(set(g.graph.nodes), {f"ip:{PIVOT}"})

    def test_bad_priority_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            GraphSettings(retention="priority", extra_ttl_sec=-1)
        with self.assertRaises(ValueError):
            GraphSettings(retention="priority", priority_min_severity="spicy")


if __name__ == "__main__":
    unittest.main()
