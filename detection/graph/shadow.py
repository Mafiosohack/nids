"""Shadow log: every chain decision the graph makes, as JSON lines.

In NIDS_GRAPH_MODE=shadow (the default) nothing is published; this file is how
the graph is evaluated against real traffic before it is allowed to raise
alerts. Summary:

    python -m detection.graph.shadow logs/graph_shadow.jsonl

The file is opened on the first write, not at import, so importing main.py
(tests, tools) never creates logs/.
"""

import json
import sys
import threading
import time
from collections import Counter
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional
import logging


class ShadowLog:
    def __init__(self, path: Optional[str], max_bytes: int = 10 * 1024 * 1024,
                 backups: int = 3):
        self.path = path
        self.max_bytes = max_bytes
        self.backups = backups
        self._handler: Optional[RotatingFileHandler] = None
        self._lock = threading.Lock()

    def write(self, record: Dict[str, Any]) -> None:
        if not self.path:
            return
        record.setdefault("logged_at", time.time())
        line = json.dumps(record, default=str, sort_keys=True)
        with self._lock:
            if self._handler is None:
                p = Path(self.path)
                p.parent.mkdir(parents=True, exist_ok=True)
                self._handler = RotatingFileHandler(p, maxBytes=self.max_bytes,
                                                    backupCount=self.backups,
                                                    encoding="utf-8")
                self._handler.setFormatter(logging.Formatter("%(message)s"))
            self._handler.emit(logging.makeLogRecord({"msg": line, "levelno": logging.INFO}))

    def decision(self, details: Dict[str, Any], *, mode: str, emitted: bool,
                 gated: bool, severity: str, replay: bool = False) -> None:
        self.write(dict(details, mode=mode, emitted=emitted, gated=gated,
                        severity=severity, replay=replay))

    def close(self) -> None:
        with self._lock:
            if self._handler is not None:
                self._handler.close()
                self._handler = None


def summarize(path: str) -> str:
    counts: Counter = Counter()
    anchors: Dict[str, set] = {}
    replays = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("replay") and not r.get("emitted"):
            replays += 1      # post-restart re-evaluation of an already-logged chain
            continue
        tag = (r.get("pattern") or "?") + (" (gated)" if r.get("gated") else "") + \
            (" [emitted]" if r.get("emitted") else "")
        counts[tag] += 1
        anchors.setdefault(tag, set()).update(r.get("entities") or [])
    out = ["Graph chain decisions:"]
    out += [f"  {k:32s} {v:6d}   entities: {len(anchors[k])}" for k, v in counts.most_common()]
    if not counts:
        out.append("  (none)")
    out += [f"Skipped {replays} replay re-evaluation(s) after restarts.",
            "",
            "(gated) = every step could come from one spoofed packet; held back by",
            "NIDS_GRAPH_FORGEABLE=suppress. Compare pivot/fan_in entities with",
            "GET /incidents: the per-source engine cannot produce cross-entity chains."]
    return "\n".join(out)


if __name__ == "__main__":
    print(summarize(sys.argv[1] if len(sys.argv) > 1 else "logs/graph_shadow.jsonl"))
