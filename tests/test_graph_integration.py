"""Entity-graph layer wired into main.py, exercised through the real server.

Covers the acceptance criteria end to end: alerts the pipeline publishes reach
the graph; a cross-entity chain comes back from one query; shadow mode never
publishes; emit mode publishes a correlation-tier alert that neither engine
takes back as input; a restart rebuilds the graph from the alerts table; Clear
Alerts clears it.
"""

import os
import unittest

from utils import sensor_keys as sk

try:
    import scapy  # noqa: F401
    SCAPY = True
except ImportError:
    SCAPY = False

ATTACKER, PIVOT, OUTSIDE = "203.0.113.5", "192.168.56.20", "198.51.100.9"


@unittest.skipUnless(SCAPY, "main.py needs scapy")
class GraphServerCase(unittest.TestCase):
    MODE = "shadow"

    def setUp(self):
        from apiharness import LiveServer
        self.srv = LiveServer(env={"NIDS_GRAPH_MODE": self.MODE}).__enter__()
        self.main = self.srv.main
        self.keys = sk.load_or_create(str(self.main.SENSOR_KEYS_PATH))
        self.token = self.srv.login()

    def tearDown(self):
        self.srv.__exit__(None, None, None)

    def cloud(self, alert_type, src, dst, **kw):
        body = {"src": src, "dst": dst, "alert_type": alert_type,
                "severity": kw.pop("severity", "high"), "message": "test"}
        body.update(kw)
        r = self.srv.post("/alert", body, headers={"X-Sensor-Key": self.keys["cloud"]})
        self.assertEqual(r.status, 200, r.body)
        return r.json()

    def pivot(self):
        a = self.cloud("Cloud Brute Force", ATTACKER, PIVOT)
        b = self.cloud("Data Exfiltration", PIVOT, OUTSIDE)
        return a["alert_id"], b["alert_id"]

    def graph_alerts(self):
        return [a for a in self.main.PIPELINE.published if a["rule_id"].startswith("GRAPH_")]


class TestShadowMode(GraphServerCase):
    MODE = "shadow"

    def test_published_alerts_reach_the_graph_and_one_query_returns_the_chain(self):
        a, b = self.pivot()
        r = self.srv.get(f"/graph/entity/{PIVOT}?hops=1", token=self.token)
        self.assertEqual(r.status, 200, r.body)
        q = r.json()
        self.assertEqual([c["pattern"] for c in q["chains"]], ["pivot"])
        self.assertEqual({x["id"] for x in q["alerts"]} >= {a, b}, True)
        self.assertEqual({n["id"] for n in q["nodes"]},
                         {f"ip:{ATTACKER}", f"ip:{PIVOT}", f"ip:{OUTSIDE}"})

    def test_shadow_mode_never_publishes(self):
        self.pivot()
        self.assertEqual(self.graph_alerts(), [])
        stats = self.srv.get("/graph/stats", token=self.token).json()
        self.assertEqual((stats["mode"], stats["chains_shadow"]), ("shadow", 1))

    def test_shadow_log_stays_inside_the_test_sandbox(self):
        self.pivot()
        self.assertTrue(str(self.main.GRAPH.shadow.path).startswith(self.srv.tmp))
        self.assertTrue(os.path.exists(self.main.GRAPH.shadow.path))

    def test_query_needs_view_alerts_and_an_ip(self):
        self.assertEqual(self.srv.get(f"/graph/entity/{PIVOT}").status, 401)
        self.assertEqual(self.srv.get("/graph/entity/not-an-ip", token=self.token).status, 400)

    def test_status_reports_the_graph(self):
        st = self.srv.get("/status", token=self.token).json()
        self.assertEqual(st["graph"]["mode"], "shadow")

    def test_clear_alerts_clears_the_graph(self):
        self.pivot()
        self.assertEqual(self.srv.delete("/alerts", token=self.token).status, 200)
        self.assertEqual(self.main.GRAPH.stats()["nodes"], 0)


class TestEmitMode(GraphServerCase):
    MODE = "emit"

    def test_chain_is_published_once_as_a_correlation_alert(self):
        a, b = self.pivot()
        [chain] = self.graph_alerts()
        self.assertEqual((chain["rule_id"], chain["src"], chain["dst"], chain["severity"]),
                         ("GRAPH_PIVOT_CHAIN", ATTACKER, PIVOT, "critical"))
        self.assertEqual(set(chain["details"]["alert_ids"]) >= {a, b}, True)
        self.assertEqual(self.main.PIPELINE.alerts.get(chain["id"])["rule_id"],
                         "GRAPH_PIVOT_CHAIN", "stored like any alert")
        self.cloud("Data Exfiltration", PIVOT, "198.51.100.10")
        self.assertEqual(len(self.graph_alerts()), 1, "suppressed for the window")

    def test_chain_alert_is_not_fed_back_into_either_engine(self):
        self.pivot()
        stats = self.main.PIPELINE.correlator.snapshot_stats()
        ingested_rules = {e.rule_id for inc in self.main.PIPELINE.correlator._incidents
                          for e in inc.events}
        self.assertNotIn("GRAPH_PIVOT_CHAIN", ingested_rules)
        self.assertEqual(self.main.GRAPH.stats()["ingested"], 2,
                         "the chain alert is not graph input either")
        self.assertGreaterEqual(stats["ingested"], 2)

    def test_restart_rebuilds_the_graph_without_a_duplicate_chain(self):
        self.pivot()
        before = self.main.GRAPH.stats()
        self.main.flush_repeat_writes()
        # A restart: fresh graph, then the startup path replays the alerts table.
        self.main.GRAPH = self.main.build_graph(shadow_log=os.path.join(self.srv.tmp, "g2.jsonl"))
        summary = self.main.rebuild_graph()
        self.assertEqual((summary["nodes"], summary["edges"]), (before["nodes"], before["edges"]))
        self.assertEqual(summary["recovered_chains"], 0)
        q = self.srv.get(f"/graph/entity/{PIVOT}?hops=1", token=self.token).json()
        self.assertEqual([c["pattern"] for c in q["chains"]], ["pivot"],
                         "rows from the alerts table carry no stage; it is re-derived")
        self.cloud("Data Exfiltration", PIVOT, "198.51.100.11")
        self.assertEqual(len(self.graph_alerts()), 1, "no duplicate after restart")


if __name__ == "__main__":
    unittest.main()
