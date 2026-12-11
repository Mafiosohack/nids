"""In-memory entity graph. A correlation layer over recent state, NOT storage.

Bounded by construction:
  - one node per entity seen inside the retention horizon (eviction.py)
  - one edge per (src, dst, relationship); repeats aggregate into its count
  - alert ids capped per node, per edge and per stage summary
  - a hard `max_nodes` cap evicts least-recently-seen nodes in batches
"""

import heapq
import threading
from collections import deque
from typing import Callable, Dict, Iterable, List, Optional, Set

from detection.rules import severity_rank

from .model import Edge, Node, Observation, StageStat, edge_rel, ip_node_id

EdgeFilter = Callable[[Edge], bool]


class EntityGraph:
    def __init__(self, is_internal: Callable[[str], bool],
                 max_alert_ids_per_node: int = 50, max_alert_ids_per_edge: int = 20,
                 max_ports_per_edge: int = 32, max_nodes: int = 100_000):
        self.is_internal = is_internal
        self.max_ids_node = max_alert_ids_per_node
        self.max_ids_edge = max_alert_ids_per_edge
        self.max_ports = max_ports_per_edge
        self.max_nodes = max_nodes
        self.lock = threading.RLock()
        self.nodes: Dict[str, Node] = {}
        self.out: Dict[str, Dict[tuple, Edge]] = {}
        self.inn: Dict[str, Set[tuple]] = {}
        self.cap_evictions = 0

    # ── writes ────────────────────────────────────────────────────────────────
    def _upsert_ip(self, ip: str, ts: float) -> Node:
        nid = ip_node_id(ip)
        node = self.nodes.get(nid)
        if node is None:
            node = Node(id=nid, type="ip", key=ip, first_seen=ts, last_seen=ts,
                        alert_ids=deque(maxlen=self.max_ids_node),
                        attrs={"internal": bool(self.is_internal(ip))})
            self.nodes[nid] = node
        else:
            node.touch(ts)
        return node

    def add(self, obs: Observation) -> tuple:
        """Apply one observation. Returns the ids of the nodes it touched."""
        with self.lock:
            sev = severity_rank(obs.severity)
            src = self._upsert_ip(obs.src, obs.ts)
            src.max_severity = max(src.max_severity, sev)
            if obs.attach_id and obs.alert_id is not None:
                src.attach(obs.alert_id)
            _stat(src.as_actor if obs.role == "actor" else src.on_host, obs)
            touched = [src.id]

            # Target semantics: `src` is the victim and the direction of any
            # relationship is unknown, so no edge is drawn.
            if obs.role == "actor" and obs.dst and obs.dst != obs.src:
                dst = self._upsert_ip(obs.dst, obs.ts)
                dst.max_severity = max(dst.max_severity, sev)
                if obs.attach_id and obs.alert_id is not None:
                    dst.attach(obs.alert_id)
                _stat(dst.as_target, obs)
                self._upsert_edge(src.id, dst.id, obs, sev)
                touched.append(dst.id)

            if len(self.nodes) > self.max_nodes:
                self._evict_lru()
            return tuple(touched)

    def _upsert_edge(self, src_id: str, dst_id: str, obs: Observation, sev: int) -> Edge:
        rel = edge_rel(obs.stage)
        key = (src_id, dst_id, rel)
        bucket = self.out.setdefault(src_id, {})
        edge = bucket.get(key)
        if edge is None:
            edge = Edge(src=src_id, dst=dst_id, rel=rel, stage=obs.stage,
                        first_seen=obs.ts, last_seen=obs.ts,
                        alert_ids=deque(maxlen=self.max_ids_edge))
            bucket[key] = edge
            self.inn.setdefault(dst_id, set()).add(key)
        edge.first_seen = min(edge.first_seen, obs.ts)
        edge.last_seen = max(edge.last_seen, obs.ts)
        edge.count += 1
        edge.strong = edge.strong or obs.strong
        edge.max_severity = max(edge.max_severity, sev)
        edge.origins.add(obs.origin)
        if obs.port is not None and len(edge.ports) < self.max_ports:
            edge.ports.add(obs.port)
        if obs.attach_id and obs.alert_id is not None and obs.alert_id not in edge.alert_ids:
            edge.alert_ids.append(obs.alert_id)
        return edge

    def remove_edge(self, key: tuple) -> None:
        with self.lock:
            src_id, dst_id, _ = key
            bucket = self.out.get(src_id)
            if bucket and key in bucket:
                del bucket[key]
                if not bucket:
                    del self.out[src_id]
            ins = self.inn.get(dst_id)
            if ins:
                ins.discard(key)
                if not ins:
                    del self.inn[dst_id]

    def remove_node(self, node_id: str) -> None:
        with self.lock:
            for key in list(self.out.get(node_id, {})):
                self.remove_edge(key)
            for key in list(self.inn.get(node_id, ())):
                self.remove_edge(key)
            self.nodes.pop(node_id, None)

    def _evict_lru(self) -> None:
        # ~10% beyond the cap in one batch, so a flood of new IPs stays
        # O(n log n) amortised instead of a heap pass per alert.
        excess = len(self.nodes) - self.max_nodes
        n = max(excess, self.max_nodes // 10, 1)
        victims = heapq.nsmallest(n, self.nodes.values(), key=lambda nd: nd.last_seen)
        for nd in victims:
            self.remove_node(nd.id)
        self.cap_evictions += len(victims)

    def clear(self) -> None:
        with self.lock:
            self.nodes.clear()
            self.out.clear()
            self.inn.clear()

    # ── reads ─────────────────────────────────────────────────────────────────
    def get_node(self, node_id: str) -> Optional[Node]:
        return self.nodes.get(node_id)

    def get_edge(self, key: tuple) -> Optional[Edge]:
        return self.out.get(key[0], {}).get(tuple(key))

    def edges_from(self, node_id: str) -> List[Edge]:
        return list(self.out.get(node_id, {}).values())

    def edges_to(self, node_id: str) -> List[Edge]:
        out = []
        for key in sorted(self.inn.get(node_id, ())):        # deterministic order
            edge = self.out.get(key[0], {}).get(key)
            if edge is not None:
                out.append(edge)
        return out

    def all_edges(self) -> Iterable[Edge]:
        for bucket in self.out.values():
            yield from bucket.values()

    def subgraph(self, root_id: str, hops: int, edge_ok: Optional[EdgeFilter] = None) -> Dict:
        """Breadth-first N-hop neighbourhood, edges in either direction."""
        with self.lock:
            if root_id not in self.nodes:
                return {"root": root_id, "found": False, "hops": hops,
                        "nodes": [], "edges": [], "alert_ids": []}
            seen = {root_id: 0}
            frontier = [root_id]
            edges: Dict[tuple, Edge] = {}
            for depth in range(1, hops + 1):
                nxt = []
                for nid in frontier:
                    for e in self.edges_from(nid) + self.edges_to(nid):
                        if edge_ok is not None and not edge_ok(e):
                            continue
                        edges[e.key] = e
                        other = e.dst if e.src == nid else e.src
                        if other not in seen and other in self.nodes:
                            seen[other] = depth
                            nxt.append(other)
                frontier = nxt
                if not frontier:
                    break
            ids: Set[int] = set()
            for n in seen:
                ids.update(self.nodes[n].alert_ids)
            for e in edges.values():
                ids.update(e.alert_ids)
            nodes = [dict(self.nodes[n].to_dict(), hop=d) for n, d in seen.items()]
            return {
                "root": root_id, "found": True, "hops": hops,
                "nodes": sorted(nodes, key=lambda d: (d["hop"], d["id"])),
                "edges": [e.to_dict() for e in sorted(edges.values(), key=lambda e: e.key)],
                "alert_ids": sorted(ids),
            }

    def stats(self) -> Dict[str, int]:
        with self.lock:
            return {"nodes": len(self.nodes),
                    "edges": sum(len(b) for b in self.out.values()),
                    "cap_evictions": self.cap_evictions}


def _stat(table: Dict[str, StageStat], obs: Observation) -> None:
    st = table.get(obs.stage)
    if st is None:
        st = table[obs.stage] = StageStat(first_ts=obs.ts, last_ts=obs.ts)
    st.update(obs)
