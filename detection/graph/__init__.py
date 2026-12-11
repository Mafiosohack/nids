"""Entity-graph correlation layer: cross-entity chains over a sliding window.

A correlation layer over recent state, never storage: it consumes alerts the
pipeline has already published (detection/pipeline.py) and keeps only the
entities and relationships of the last NIDS_GRAPH_WINDOW seconds. See
engine.py for where it sits and docs/GRAPH_CORRELATION.md for operating it.
"""

from .engine import GraphCorrelator
from .settings import GraphSettings

__all__ = ["GraphCorrelator", "GraphSettings"]
