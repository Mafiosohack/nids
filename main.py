"""
REAL-TIME NETWORK INTRUSION DETECTION SYSTEM (NIDS)
main.py — Rule-Based Engine + FastAPI Server

Responsibilities:
  - Signature detection (NULL/XMAS/FIN/SYN scans)
  - Behavioral detection (port scan, SYN flood, brute force, DDoS, UDP amp)
  - Correlation engine (attack chain detection)
  - REST API (alerts, status, control)
  - Receives ML alerts from live_ids_v2.py via POST /alert

ML detection is intentionally NOT done here.
live_ids_v2.py handles flow-based ML and forwards alerts to /alert.
"""

import base64
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.staticfiles import StaticFiles
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, field_validator

try:
    from scapy.all import ARP, DNS, ICMP, IP, TCP, UDP, sniff
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    ARP = DNS = ICMP = IP = TCP = UDP = None  # referenced defensively below
    print("[WARN] Scapy not available. Packet capture disabled.")

# Detection logic lives in `detection/` — pure, clock-injectable, unit-tested.
# This file is the wiring layer: capture in, HTTP out.
from detection.findings import Finding
from detection.graph import GraphCorrelator, GraphSettings
from detection.pipeline import DetectionPipeline, PipelineConfig
from detection.reassembly import ScapyDefragmenter
from detection.response import playbook as response_playbook
from detection.rules import (EXTERNAL_SENSOR_STAGES, KILL_CHAIN_ORDER,
                             SENSOR_ALERT_TYPES, SEVERITY_ORDER, STAGE_LABELS,
                             coverage_report, resolve_rule)
from detection.triage import SETTABLE_STATUSES
from utils import sensor_keys
from utils.bounded import BoundedDict
from utils.auth_throttle import LoginThrottle

# ─────────────────────────────────────────────
#  CONFIG  (tune these to your environment)
# ─────────────────────────────────────────────
# Capture interface. Override per-host with NIDS_IFACE — the lab default (ens37)
# only exists on the Ubuntu sensor VM, so a hardcoded value silently captures
# nothing anywhere else. Empty/"auto" lets scapy pick its default interface.
NETWORK_INTERFACE = os.environ.get("NIDS_IFACE", "ens37").strip()

PORT_SCAN_THRESHOLD     = 6      # distinct ports within window -> alert
PORT_SCAN_WINDOW        = 5      # seconds

# (STEALTH_SCAN_* removed. Stealth variants are no longer one bucket: -sF/-sN/-sX
#  are per-packet flag signatures with their own rule IDs, and long-horizon recon
#  is SCAN_SLOW_RATE below.)

DDOS_PACKET_THRESHOLD   = 200    # packets within window -> alert
DDOS_WINDOW             = 3      # seconds

SYN_FLOOD_THRESHOLD     = 100    # SYN packets without ACKs
SYN_FLOOD_WINDOW        = 5      # seconds
SYN_ACK_RATIO_LIMIT     = 5      # SYN:ACK ratio that indicates flood

BRUTE_FORCE_THRESHOLD   = 8      # attempts before classifying the rate
# (BRUTE_FORCE_WINDOW/PORTS moved to detection/scan_rules.py — a single long
#  window is used and the STANDARD/LOW rate split comes from the measured rate.)

UDP_AMP_PORTS           = {53, 123, 1900, 11211, 19, 17}
UDP_AMP_THRESHOLD       = 50     # requests within window -> alert
UDP_AMP_WINDOW          = 10     # seconds

MAX_ALERTS_STORED       = 5000   # records held in memory (post-dedup)

# ── Correlation ───────────────────────────────
# Events from one source inside this window can form one incident. See
# docs/CORRELATION_DIAGNOSIS.md for why the previous engine had no window at all.
CORRELATION_WINDOW_SEC  = float(os.environ.get("NIDS_CORRELATION_WINDOW", "600"))

# ── Alert retention ───────────────────────────
# Identical alerts (same rule/src/dst/port/severity) inside this window collapse
# into one record with a count instead of N records.
ALERT_DEDUP_WINDOW_SEC  = float(os.environ.get("NIDS_ALERT_DEDUP_WINDOW", "300"))

# ── Scan / brute-force thresholds ─────────────
BRUTE_FORCE_RATE_SPLIT  = 0.2    # attempts/sec dividing STANDARD_RATE from LOW_RATE
BRUTE_FORCE_LONG_WINDOW = 900    # seconds of history kept, so low-and-slow is visible

# Hosts allowed to run reconnaissance (vuln scanners, monitoring). Their recon
# alerts are recorded at INFO instead of HIGH — still auditable, not paging.
# Comma-separated in NIDS_AUTHORIZED_SCANNERS.
AUTHORIZED_SCANNERS = {ip.strip() for ip in
                       os.environ.get("NIDS_AUTHORIZED_SCANNERS", "").split(",")
                       if ip.strip()}

# ─────────────────────────────────────────────
#  POST-COMPROMISE DETECTION  (the "attacker is inside" layer)
# ─────────────────────────────────────────────
# What counts as "our" network. Anything else is external/Internet.
INTERNAL_PREFIXES = ("192.168.", "10.", "172.16.", "172.17.", "172.18.",
                     "172.19.", "172.20.", "172.21.", "172.22.", "172.23.",
                     "172.24.", "172.25.", "172.26.", "172.27.", "172.28.",
                     "172.29.", "172.30.", "172.31.")

# Breach / foothold: a source that brute-forced an auth port and then
# successfully established a session on that same host:port = they got in.
BREACH_MEMORY_SEC       = 180    # how long a brute-forced target stays "hot"

# Lateral movement: one internal host reaching many internal hosts on admin ports.
LATERAL_PORTS           = {22, 23, 135, 139, 445, 1433, 3306, 3389, 5432,
                           5985, 5986, 5900}
LATERAL_THRESHOLD       = 6      # distinct internal targets -> alert
LATERAL_WINDOW          = 120    # seconds

# Data exfiltration (network): sustained outbound bytes from an internal host
# to an external IP. This is OUR packet-based detector (separate from the
# cloud VPC-flow-log one in cloud_log_sensor.py).
EXFIL_BYTES_THRESHOLD   = 50_000_000   # 50 MB internal->external in window
EXFIL_WINDOW            = 300          # seconds

# C2 beaconing: repeated, regularly-timed outbound connections to one external IP.
BEACON_MIN_HITS         = 6      # connections needed to judge periodicity
BEACON_WINDOW           = 900    # seconds of history kept per (src,dst)
BEACON_MAX_CV           = 0.25   # coeff. of variation of intervals below this = regular
BEACON_MIN_INTERVAL     = 2.0    # ignore bursts faster than this (not a beacon)

# Reverse shell: an internal host initiating an OUTBOUND session on a port that
# is not normal client traffic — the hallmark of a callback to the attacker.
COMMON_OUTBOUND_PORTS   = {80, 443, 53, 123, 22, 25, 587, 465, 993, 995,
                           110, 143, 8080, 8443, 3128}

# Data staging (collection): one internal host pulling large data FROM many
# internal hosts before exfiltration.
STAGING_SRC_THRESHOLD   = 5              # distinct internal sources feeding it
STAGING_BYTES_THRESHOLD = 20_000_000     # total bytes aggregated in window
STAGING_WINDOW          = 300            # seconds

# Handshake table housekeeping (pending SYNs waiting for SYN-ACK).
HANDSHAKE_TTL_SEC       = 30
HANDSHAKE_MAX_ENTRIES   = 20000

# ─────────────────────────────────────────────
#  PROTOCOL / TRUST-BOUNDARY ATTACKS
#  Pentesters abuse a protocol's implicit trust rather than force the door.
# ─────────────────────────────────────────────
# Cloud instance metadata endpoints (IMDS). A workload tricked via SSRF into
# hitting these can read the instance's IAM role credentials — the classic
# cloud trust-boundary attack. Link-local, so packet capture sees it even
# though AWS VPC Flow Logs do NOT (that's why this lives in the packet sensor).
METADATA_IPS            = {"169.254.169.254", "fd00:ec2::254",
                          "100.100.100.200"}   # AWS/GCP/Azure, Alibaba
IMDS_BURST_THRESHOLD    = 6      # rapid metadata hits = credential harvesting
IMDS_WINDOW             = 20     # seconds

# DNS tunneling: DNS is almost always allowed egress, so it becomes a covert
# channel for data exfil / C2. We flag sustained long / high-entropy queries.
DNS_WINDOW              = 60     # seconds
DNS_TUNNEL_THRESHOLD    = 15     # suspicious queries to one parent domain -> alert
DNS_LONG_LABEL          = 45     # a single DNS label longer than this is odd
DNS_QNAME_LEN           = 60     # total query-name length considered long
DNS_ENTROPY_MIN         = 3.6    # Shannon bits/char of the subdomain (random-looking)
DNS_SUSPICIOUS_QTYPES   = {10, 16, 251, 252}   # NULL, TXT, IXFR, AXFR

# ARP spoofing / MITM: layer-2 has no authentication. One IP suddenly claimed
# by a different MAC = poisoning / man-in-the-middle positioning.
ARP_COOLDOWN            = 60     # seconds between repeat alerts per IP

# ─────────────────────────────────────────────
#  ADAPTIVE BASELINING + ASSET INVENTORY
#  Closes the evasions a red-teamer uses against static per-source thresholds.
# ─────────────────────────────────────────────
# Optional asset inventory (known IP↔MAC + authorised hosts). When present it
# gives ARP detection a TRUST ANCHOR (so we know which MAC is the impostor,
# not just that one changed) and enables rogue-device detection.
ASSETS_PATH             = Path(os.environ.get("NIDS_ASSETS", "assets.json"))

# Per-host behavioural profiles (detection/host_profile.py). Where assets.json
# is what an operator DECLARES about the network, this is what the sensor has
# OBSERVED about it: peers, ports, volume, direction, active hours. It is not a
# detector - it is the memory the novelty rules will compare against.
#
# The file records who talks to whom on the monitored segment, so it is internal
# topology and is gitignored for the same reason assets.json is.
HOST_PROFILE_PATH       = Path(os.environ.get("NIDS_PROFILES", "host_profiles.json"))
# Warm-up gates. Both must pass before the store will call anything "new" with
# confidence; until then it answers, but marks the answer degraded.
HOST_PROFILE_MIN_OBS    = int(os.environ.get("NIDS_PROFILE_MIN_OBS", "20"))
HOST_PROFILE_MIN_AGE    = float(os.environ.get("NIDS_PROFILE_MIN_AGE", "900"))
# Accounting period for volume and direction ratio. One day, so a slow drip is
# measured against the day's total rather than a 300-second window it never fills.
HOST_PROFILE_PERIOD     = float(os.environ.get("NIDS_PROFILE_PERIOD", "86400"))
HOST_PROFILE_MAX_HOSTS  = int(os.environ.get("NIDS_PROFILE_MAX_HOSTS", "4096"))
# How often the learned profiles are flushed to disk. A baseline that dies with
# the process is not a baseline: every restart would put every host back into
# warm-up and blind the novelty rules for the length of it.
HOST_PROFILE_SAVE_SEC   = float(os.environ.get("NIDS_PROFILE_SAVE_SEC", "300"))

# Distributed scan: many sources each probing one destination (each staying
# under the per-source port-scan threshold) — a botnet / coordinated sweep.
DISTRIBUTED_WINDOW      = 20     # seconds
DISTRIBUTED_SRC_MIN     = 4      # distinct scanning sources -> alert
DISTRIBUTED_PORTS_MIN   = 3      # ports a source must hit to count as "scanning"

# Slow / low-and-slow scan: distinct ports probed by one source over a LONG
# horizon, defeating the short stealth-scan window.
SLOWSCAN_WINDOW         = 1800   # 30 minutes
SLOWSCAN_THRESHOLD      = 12     # distinct ports over the long horizon -> alert

# Adaptive baseline: per-source connection-rate EWMA. Flags a source whose
# activity spikes far above ITS OWN learned normal — no fixed threshold.
BASELINE_BUCKET         = 10     # seconds per rate sample
BASELINE_ALPHA          = 0.3    # EWMA smoothing (higher = adapts faster)
BASELINE_MIN_SAMPLES    = 6      # learn this many buckets before flagging
BASELINE_K              = 4.0    # sigmas above the mean to consider anomalous
BASELINE_MIN_COUNT      = 20     # ignore trivially small buckets (noise floor)

# ─────────────────────────────────────────────
#  AUTH CONFIG
# ─────────────────────────────────────────────
# Sensor identity: one key per sensor, each scoped to the alert types that
# sensor exists to report (utils/sensor_keys.py). Generated on first start into
# SENSOR_KEYS_PATH; local sensors read their key from it by name.
#
# This replaced a single shared key that was published in this repository as a
# default. That key let anyone forge any alert - including an "SSH Login" that
# silenced shell detection between two hosts - so it is refused outright now.
SENSOR_KEYS_PATH = Path(sensor_keys.DEFAULT_PATH)
# name -> key, filled at startup and REPLACED (never mutated) on reload, so a
# request thread iterating it never sees it change size. "shared" appears only
# when the operator set NIDS_SHARED_SENSOR_KEY.
_SENSOR_KEYS: Dict[str, str] = {}
_SENSOR_KEYS_MTIME: Optional[int] = None
_SENSOR_KEYS_LOCK = threading.Lock()
SHARED_SENSOR = "shared"

# Initial admin password, used ONLY to seed a brand-new DB.
#
# TESTING PHASE - deliberate, owner decision (2026-12-11): the admin account is
# seeded with a STATIC password, admin / nids@admin123, so the lab can be
# rebuilt, scripted and tested without hunting for a one-time random password.
# NIDS_ADMIN_PASSWORD overrides it. It is still stored PBKDF2-hashed.
#
# This password is published in this repository. Before any non-lab
# deployment, replace it (set NIDS_ADMIN_PASSWORD, or change it with
# POST /auth/change-password) - tracked in docs/FOLLOWUPS.md.
STATIC_TESTING_ADMIN_PASSWORD = "nids@admin123"


def admin_seed_password(env=None) -> str:
    env = os.environ if env is None else env
    return env.get("NIDS_ADMIN_PASSWORD") or STATIC_TESTING_ADMIN_PASSWORD


ADMIN_SEED_PASSWORD = admin_seed_password()

# Password hashing (PBKDF2-HMAC-SHA256). Stdlib only; salted + iterated.
PBKDF2_ITERATIONS = 200_000

# CORS: restrict to the dashboard's own origin(s). Override via env
# NIDS_ALLOWED_ORIGINS (comma-separated) for remote dashboards.
ALLOWED_ORIGINS = os.environ.get(
    "NIDS_ALLOWED_ORIGINS",
    "https://127.0.0.1:8000,https://localhost:8000,"
    "http://127.0.0.1:8000,http://localhost:8000",   # NIDS_INSECURE_HTTP=1
).split(",")

# Session token expiry (hours)
TOKEN_EXPIRY_HOURS = 8

# SQLite database path
DB_PATH = Path("nids_users.db")

# ─────────────────────────────────────────────
#  ROLES AND PERMISSIONS
# ─────────────────────────────────────────────
# Three roles — each is a frozenset of allowed actions.
ROLES = {
    "admin": frozenset([
        "view_alerts",
        "export_alerts",
        "delete_alerts",
        "control_sniffer",
        "manage_users",
        "triage_alerts",
        # Suppressing is tuning the sensor, not judging one alert: it silences
        # a rule for a source from now on, so it stays with admins.
        "manage_suppressions",
        "view_audit",
    ]),
    "analyst": frozenset([
        "view_alerts",
        "export_alerts",
        "triage_alerts",
    ]),
    "viewer": frozenset([
        "view_alerts",
    ]),
}

# ─────────────────────────────────────────────
#  DATABASE  (SQLite — persistent across restarts)
# ─────────────────────────────────────────────
db_lock = threading.Lock()

@contextmanager
def get_db():
    """Thread-safe SQLite connection context manager."""
    with db_lock:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db():
    """
    Create tables and seed a default admin account if the DB is new.
    Safe to call on every startup — uses CREATE IF NOT EXISTS.
    """
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                username   TEXT UNIQUE NOT NULL,
                password   TEXT NOT NULL,
                role       TEXT NOT NULL DEFAULT 'viewer',
                created_at TEXT NOT NULL,
                last_login TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token      TEXT PRIMARY KEY,
                username   TEXT NOT NULL,
                role       TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_token
            ON sessions(token)
        """)
        # Schema v1: sessions.token holds SHA-256(token), never the token itself.
        # Rows written by older builds hold raw bearer tokens, which can neither
        # be verified against a hash nor left lying in the file, so they are
        # dropped once. Effect for the operator: log in again after upgrading.
        if conn.execute("PRAGMA user_version").fetchone()[0] < 1:
            dropped = conn.execute("DELETE FROM sessions").rowcount
            conn.execute("PRAGMA user_version = 1")
            if dropped:
                print(f"[AUTH] Session storage upgraded to hashed tokens; "
                      f"{dropped} existing session(s) ended - please log in again.")
        # Durable record of privileged actions. With a stolen admin token this is
        # the only account of what the token was used for, so it lives in the DB
        # rather than on stdout.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                ts      REAL NOT NULL,
                actor   TEXT NOT NULL,
                action  TEXT NOT NULL,
                target  TEXT NOT NULL DEFAULT '',
                detail  TEXT NOT NULL DEFAULT '',
                ip      TEXT
            )
        """)
        # Persistent alert store — survives restarts (was in-memory only).
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id         INTEGER PRIMARY KEY,
                type       TEXT NOT NULL,
                severity   TEXT NOT NULL,
                src        TEXT,
                dst        TEXT,
                protocol   TEXT,
                message    TEXT,
                timestamp  TEXT NOT NULL,
                details    TEXT,
                created_at REAL NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at)")
        # rule_id was added when generic bucket labels were replaced with unique
        # rule IDs. ALTER rather than recreate so existing databases keep history.
        cols = {r[1] for r in conn.execute("PRAGMA table_info(alerts)").fetchall()}
        if "rule_id" not in cols:
            conn.execute("ALTER TABLE alerts ADD COLUMN rule_id TEXT")
            print("[DB] Added alerts.rule_id column (existing rows keep NULL).")
        if "count" not in cols:
            conn.execute("ALTER TABLE alerts ADD COLUMN count INTEGER DEFAULT 1")
        # Analyst triage (detection/triage.py). Existing rows stay NULL = "new".
        for col, decl in (("triage_status", "TEXT"), ("triage_by", "TEXT"),
                          ("triage_at", "REAL"), ("triage_note", "TEXT")):
            if col not in cols:
                conn.execute(f"ALTER TABLE alerts ADD COLUMN {col} {decl}")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_rule ON alerts(rule_id)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS suppressions (
                id         INTEGER PRIMARY KEY,
                rule_id    TEXT NOT NULL,
                src        TEXT NOT NULL,
                created_by TEXT NOT NULL,
                created_at REAL NOT NULL,
                note       TEXT,
                UNIQUE (rule_id, src)
            )
        """)

        # Seed admin only if no users exist yet.
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0:
            password = ADMIN_SEED_PASSWORD or STATIC_TESTING_ADMIN_PASSWORD
            conn.execute(
                "INSERT INTO users (username, password, role, created_at) VALUES (?,?,?,?)",
                ("admin", _hash_password(password), "admin",
                 datetime.now().isoformat()),
            )
            if password == STATIC_TESTING_ADMIN_PASSWORD:
                safe_print("[AUTH] Seeded admin with the static TESTING password "
                           "(admin / nids@admin123). Replace it before any non-lab "
                           "deployment - see docs/FOLLOWUPS.md.")
            else:
                print("[AUTH] Seeded admin from NIDS_ADMIN_PASSWORD.")


def _hash_password(password: str) -> str:
    """Salted PBKDF2-HMAC-SHA256. Format: pbkdf2$sha256$<iters>$<salt>$<hash>."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2$sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    """Constant-time verify. Supports current PBKDF2 hashes AND legacy unsalted
    SHA-256 hashes (64 hex chars) so pre-existing DBs keep working until the
    user's next login transparently upgrades them (see login())."""
    if stored.startswith("pbkdf2$"):
        try:
            _, _algo, iters, salt_hex, hash_hex = stored.split("$")
            dk = hashlib.pbkdf2_hmac(
                "sha256", password.encode(), bytes.fromhex(salt_hex), int(iters))
            return hmac.compare_digest(dk.hex(), hash_hex)
        except (ValueError, TypeError):
            return False
    # Legacy: unsalted SHA-256 hex digest.
    return hmac.compare_digest(hashlib.sha256(password.encode()).hexdigest(), stored)


def _is_legacy_hash(stored: str) -> bool:
    return not stored.startswith("pbkdf2$")


def db_get_user(username: str) -> Optional[sqlite3.Row]:
    with get_db() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()


def _token_hash(token: str) -> str:
    """What the sessions table stores. A bearer token is a password with an
    expiry: whoever reads the DB file or a backup of it should get nothing
    usable. Plain SHA-256 is enough (unlike for passwords) because the token
    is 256 random bits, so there is nothing to brute-force."""
    return hashlib.sha256((token or "").encode()).hexdigest()


def db_create_session(username: str, role: str) -> str:
    token = secrets.token_hex(32)
    expires = (datetime.now() + timedelta(hours=TOKEN_EXPIRY_HOURS)).isoformat()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO sessions (token, username, role, expires_at, created_at) VALUES (?,?,?,?,?)",
            (_token_hash(token), username, role, expires, datetime.now().isoformat()),
        )
        # Update last_login
        conn.execute(
            "UPDATE users SET last_login = ? WHERE username = ?",
            (datetime.now().isoformat(), username),
        )
    return token


def db_get_session(token: str) -> Optional[sqlite3.Row]:
    with get_db() as conn:
        return conn.execute(
            "SELECT * FROM sessions WHERE token = ?", (_token_hash(token),)
        ).fetchone()


def db_revoke_session(token: str):
    with get_db() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (_token_hash(token),))


def db_revoke_other_sessions(username: str, keep_token: str) -> int:
    """End every session of `username` except the caller's own."""
    with get_db() as conn:
        return conn.execute(
            "DELETE FROM sessions WHERE username = ? AND token != ?",
            (username, _token_hash(keep_token)),
        ).rowcount


# ── Audit log ──
AUDIT_RETENTION = 20_000


def audit(actor: str, action: str, target: str = "", detail: str = "",
          ip: Optional[str] = None) -> None:
    """Record a privileged action. Never raises: an audit failure must not
    turn into a failed (or half-applied) admin action - it is reported instead."""
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, actor, action, target, detail, ip) "
                "VALUES (?,?,?,?,?,?)",
                (time.time(), actor or "?", action, (target or "")[:200],
                 (detail or "")[:500], ip),
            )
            conn.execute(
                "DELETE FROM audit_log WHERE id <= (SELECT MAX(id) FROM audit_log) - ?",
                (AUDIT_RETENTION,),
            )
    except Exception as e:                      # noqa: BLE001
        safe_print(f"[AUDIT][WARN] could not record {action} by {actor}: {e}")


def db_audit_entries(limit: int) -> List[Dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT ts, actor, action, target, detail, ip FROM audit_log "
            "ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def db_purge_expired_sessions():
    with get_db() as conn:
        conn.execute(
            "DELETE FROM sessions WHERE expires_at < ?",
            (datetime.now().isoformat(),),
        )


def db_list_users() -> list:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, username, role, created_at, last_login FROM users ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


# ── Alert persistence (durable across restarts) ──
ALERT_RETENTION = 50_000   # keep at most this many alerts on disk


def db_insert_alert(alert: Dict):
    """Persist one alert. Details are stored as JSON text."""
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO alerts "
            "(id, rule_id, type, severity, src, dst, protocol, message, "
            " timestamp, details, count, created_at, "
            " triage_status, triage_by, triage_at, triage_note) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (alert["id"], alert.get("rule_id"), alert["type"], alert["severity"],
             alert.get("src"), alert.get("dst"), alert.get("protocol"),
             alert.get("message"), alert["timestamp"],
             json.dumps(alert.get("details", {})), alert.get("count", 1),
             time.time(),
             alert.get("triage_status"), alert.get("triage_by"),
             alert.get("triage_at"), alert.get("triage_note")),
        )


def db_touch_alert(rec: Dict):
    """Persist a repeat folded into an existing alert: its count and when it
    was last seen. Triage fields are written only when the repeat reopened a
    resolved alert; otherwise `rec` may be a copy taken before an analyst's
    verdict landed, and writing it would undo that verdict on disk."""
    with get_db() as conn:
        if rec.get("reopened"):
            conn.execute(
                "UPDATE alerts SET count=?, triage_status=?, triage_by=?, triage_at=?, "
                "triage_note=?, created_at=? WHERE id=?",
                (rec.get("count", 1), rec.get("triage_status"), rec.get("triage_by"),
                 rec.get("triage_at"), rec.get("triage_note"), time.time(), rec["id"]),
            )
        else:
            conn.execute("UPDATE alerts SET count=MAX(COALESCE(count,1), ?), created_at=? "
                         "WHERE id=?", (rec.get("count", 1), time.time(), rec["id"]))


def db_touch_counts(pending: List[Tuple[int, float, int]]):
    """Write deferred repeat counts: (count, seen_at, id) rows, one transaction."""
    with get_db() as conn:
        conn.executemany("UPDATE alerts SET count=MAX(COALESCE(count,1), ?), created_at=? "
                         "WHERE id=?", pending)


def db_update_triage(records: List[Dict]):
    """Persist analyst verdicts so they survive a restart."""
    with get_db() as conn:
        conn.executemany(
            "UPDATE alerts SET triage_status=?, triage_by=?, triage_at=?, "
            "triage_note=? WHERE id=?",
            [(r.get("triage_status"), r.get("triage_by"), r.get("triage_at"),
              r.get("triage_note"), r["id"]) for r in records],
        )


def db_set_triage(ids: List[int], status: str, by: str, at: float,
                  note: str) -> List[Dict]:
    """Verdict on alerts that exist only in the database (the live store has
    already evicted them). Returns {id, rule_id, type, src} for each id found,
    so the caller can build suppressions from them like live records."""
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    with get_db() as conn:
        conn.execute(f"UPDATE alerts SET triage_status=?, triage_by=?, triage_at=?, "
                     f"triage_note=? WHERE id IN ({marks})",
                     [status, by, at, note] + list(ids))
        rows = conn.execute(f"SELECT id, rule_id, type, src FROM alerts "
                            f"WHERE id IN ({marks})", list(ids)).fetchall()
    return [dict(r) for r in rows]


def db_insert_suppression(rec: Dict):
    with get_db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO suppressions "
            "(id, rule_id, src, created_by, created_at, note) VALUES (?,?,?,?,?,?)",
            (rec["id"], rec["rule_id"], rec["src"], rec["created_by"],
             rec["created_at"], rec.get("note", "")),
        )


def db_delete_suppression(suppression_id: int):
    with get_db() as conn:
        conn.execute("DELETE FROM suppressions WHERE id=?", (suppression_id,))


def db_load_suppressions() -> List[Dict]:
    with get_db() as conn:
        return [dict(r) for r in
                conn.execute("SELECT * FROM suppressions ORDER BY id").fetchall()]


def db_load_recent_alerts(limit: int) -> List[Dict]:
    """Load the most recent alerts (oldest->newest) to warm the in-memory cache."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in reversed(rows):
        d = dict(r)
        try:
            d["details"] = json.loads(d.get("details") or "{}")
        except (ValueError, TypeError):
            d["details"] = {}
        d.pop("created_at", None)
        out.append(d)
    return out


HISTORY_SEVERITIES = ("critical", "high", "medium", "low", "info")
_SEVERITY_RANK_SQL = ("CASE lower(severity) WHEN 'critical' THEN 5 WHEN 'high' THEN 4 "
                      "WHEN 'medium' THEN 3 WHEN 'low' THEN 2 WHEN 'info' THEN 1 "
                      "ELSE 0 END")


def _like_literal(text: str) -> str:
    """Escape LIKE wildcards so user text matches only itself (ESCAPE '\\')."""
    return (text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_"))


def db_query_alert_history(status: str = "all",
                           severities: Optional[List[str]] = None,
                           since: Optional[float] = None,
                           ip: Optional[str] = None,
                           rule_id: Optional[str] = None,
                           q: Optional[str] = None,
                           sort: str = "newest",
                           offset: int = 0,
                           limit: int = 100) -> Tuple[int, List[Dict]]:
    """One page of the durable alert record, plus the total matching count.

    Every value is a bound parameter; the WHERE clause is joined only from the
    fixed fragments below. Rows written before triage existed have a NULL
    triage_status and count as "new". `created_at` is the last time the row
    was written (insert or repeat), returned as `last_seen`.
    """
    where, params = [], []
    if status == "new":
        where.append("(triage_status IS NULL OR triage_status = 'new')")
    elif status != "all":
        where.append("triage_status = ?")
        params.append(status)
    if severities:
        where.append("lower(severity) IN (%s)" % ",".join("?" * len(severities)))
        params.extend(s.lower() for s in severities)
    if since is not None:
        where.append("created_at >= ?")
        params.append(float(since))
    if ip:
        where.append("(src = ? OR dst = ?)")
        params.extend([ip, ip])
    if rule_id:
        where.append("rule_id = ?")
        params.append(rule_id)
    if q:
        where.append("message LIKE ? ESCAPE '\\'")
        params.append("%" + _like_literal(q) + "%")
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    order = (f"{_SEVERITY_RANK_SQL} DESC, id DESC" if sort == "worst" else "id DESC")
    with get_db() as conn:
        total = int(conn.execute("SELECT COUNT(*) FROM alerts" + clause,
                                 params).fetchone()[0])
        rows = conn.execute(f"SELECT * FROM alerts{clause} ORDER BY {order} "
                            "LIMIT ? OFFSET ?", params + [limit, offset]).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["details"] = json.loads(d.get("details") or "{}")
        except (ValueError, TypeError):
            d["details"] = {}
        d["last_seen"] = d.pop("created_at", None)
        d["count"] = d.get("count") or 1
        d["triage_status"] = d.get("triage_status") or "new"
        out.append(d)
    return total, out


def _alert_rows(rows) -> List[Dict]:
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["details"] = json.loads(d.get("details") or "{}")
        except (ValueError, TypeError):
            d["details"] = {}
        out.append(d)
    return out


def db_alerts_since(ts: float) -> List[Dict]:
    """Rows last seen at or after `ts` (created_at moves on every repeat), for
    the graph rebuild. Uses idx_alerts_created. Keeps created_at, which the
    graph replays as the last-seen time."""
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM alerts WHERE created_at >= ? ORDER BY id",
                            (ts,)).fetchall()
    return _alert_rows(rows)


def db_get_alerts(ids: List[int]) -> List[Dict]:
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    with get_db() as conn:
        rows = conn.execute(f"SELECT * FROM alerts WHERE id IN ({marks}) ORDER BY id",
                            list(ids)).fetchall()
    return _alert_rows(rows)


def db_max_alert_id() -> int:
    with get_db() as conn:
        row = conn.execute("SELECT MAX(id) FROM alerts").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def db_alert_count() -> int:
    with get_db() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])


def db_prune_alerts():
    """Enforce ALERT_RETENTION by dropping the oldest rows beyond the cap."""
    with get_db() as conn:
        conn.execute(
            "DELETE FROM alerts WHERE id <= "
            "(SELECT MAX(id) FROM alerts) - ?", (ALERT_RETENTION,),
        )


def db_clear_alerts():
    with get_db() as conn:
        conn.execute("DELETE FROM alerts")


# ─────────────────────────────────────────────
#  GLOBAL STATE
# ─────────────────────────────────────────────
alerts_lock  = threading.Lock()

# The detection pipeline owns the alert store, the correlation engine and every
# packet-level detector. main.py routes findings into it and publishes whatever
# comes out. `on_alert` is set in `_wire_pipeline()` once generate_alert exists.
PIPELINE = DetectionPipeline(
    PipelineConfig(
        correlation_window_sec=CORRELATION_WINDOW_SEC,
        scan_port_threshold=PORT_SCAN_THRESHOLD,
        scan_window_sec=PORT_SCAN_WINDOW,
        bruteforce_min_attempts=BRUTE_FORCE_THRESHOLD,
        bruteforce_window_sec=BRUTE_FORCE_LONG_WINDOW,
        bruteforce_rate_split=BRUTE_FORCE_RATE_SPLIT,
        beacon_min_hits=BEACON_MIN_HITS,
        beacon_max_cv=BEACON_MAX_CV,
        alert_capacity=MAX_ALERTS_STORED,
        dedup_window_sec=ALERT_DEDUP_WINDOW_SEC,
        authorized_scanners=set(AUTHORIZED_SCANNERS),
        profile_min_observations=HOST_PROFILE_MIN_OBS,
        profile_min_age_sec=HOST_PROFILE_MIN_AGE,
        profile_period_sec=HOST_PROFILE_PERIOD,
        profile_max_hosts=HOST_PROFILE_MAX_HOSTS,
        # Profile the network being defended, not every address on the Internet
        # that ever sent a packet at it. Wrapped in a lambda because is_internal
        # is defined further down the file than this construction.
        profile_host_filter=lambda ip: is_internal(ip),
    )
)

# IP fragment reassembly. Runs before any rule sees a packet, so `nmap -f`
# normalises to the same signature as an unfragmented scan.
defragmenter = ScapyDefragmenter()

# Per-source trackers. Keys are created on first access (like defaultdict), but
# every table has a ceiling: the key is usually a source address, the one field
# an attacker sets for free, and pruning that waits for the same key to return
# never frees a spoofed one (measured ~1 KB/packet, unbounded). Least recently
# seen goes first; evictions are counted in GET /status -> state_tables.
# (Port-scan and brute-force tracking live in PIPELINE; these are the detectors
#  main.py still owns.)
TRACKER_MAX_KEYS = int(os.environ.get("NIDS_MAX_TRACKED", "50000"))
_TRACKERS: Dict[str, BoundedDict] = {}


def _tracker(name: str, factory=None, max_keys: Optional[int] = None) -> BoundedDict:
    t = BoundedDict(factory, max_keys=max_keys or TRACKER_MAX_KEYS, name=name)
    _TRACKERS[name] = t
    return t


def _inner(factory, max_keys: int = 4096):
    """Factory for a bounded table nested inside a tracker entry (e.g. the
    per-destination set of sources: those sources are spoofable too)."""
    return lambda: BoundedDict(factory, max_keys=max_keys)


ddos_tracker       = _tracker("ddos", lambda: {"timestamps": []})
syn_tracker        = _tracker("syn", lambda: {"syn": 0, "ack": 0})
udp_amp_tracker    = _tracker("udp_amp", lambda: {"timestamps": []})

# ── Post-compromise trackers ──────────────────
# src → {(dst, port): last_bruteforce_ts}  — targets this src recently brute-forced
breach_hot_targets  = _tracker("breach_hot_targets", dict)
# Pending TCP handshakes: (initiator, target, target_port) → syn_ts
handshake_tracker   = _tracker("handshakes")
# internal src → {"dests": set(), "timestamps": []}
lateral_tracker     = _tracker("lateral", lambda: {"dests": set(), "timestamps": []})
# internal src → {"bytes": int, "timestamps": [], "top_dst": str}
exfil_tracker       = _tracker("exfil", lambda: {"bytes": 0, "timestamps": [], "top": None})
# src → dst(external) → [connection timestamps]
beacon_tracker      = _tracker("beacon", _inner(list, 1024))
# internal dst → {"srcs": {src: bytes}, "timestamps": []}
staging_tracker     = _tracker("staging", lambda: {"srcs": BoundedDict(int, max_keys=4096),
                                                   "timestamps": []})
# de-dupe: don't re-fire the same post-compromise verdict every packet
_recent_pc_alerts   = _tracker("recent_pc_alerts")
pc_lock             = threading.Lock()

# ── Protocol / trust-boundary trackers ────────
metadata_tracker    = _tracker("metadata", list)                     # src -> [ts] of IMDS hits
dns_tracker         = _tracker("dns", lambda: {"timestamps": []})    # (src,parent) -> ts list
arp_ip_mac: Dict[str, str] = {}                            # ip -> last-seen MAC

# ── Asset inventory + adaptive-baseline trackers ──
TRUSTED_ARP: Dict[str, str] = {}      # ip -> known-good MAC (from assets.json)
KNOWN_HOSTS: set = set()              # authorised host IPs
_rogue_seen: set = set()             # rogue IPs already alerted (de-dupe)
# dst → {"srcs": {src: set(ports)}, "start": ts}  — distributed-scan aggregation
distributed_tracker = _tracker("distributed", lambda: {"srcs": BoundedDict(set, max_keys=4096),
                                                       "start": 0.0})
# src → {port: last_ts}  — long-horizon slow-scan accumulator
slowscan_tracker    = _tracker("slowscan", dict)
# src → EWMA baseline state for connection rate
baseline_tracker    = _tracker("baseline", lambda: {"ewma": None, "ewvar": 0.0,
                                                    "bucket": None, "count": 0, "samples": 0})


def state_table_sizes() -> Dict[str, Dict]:
    """Every per-key table that spoofed traffic can grow, with its ceiling."""
    out = {f"main.{k}": t.stats() for k, t in _TRACKERS.items()}
    ps = PIPELINE.port_scan
    out["port_scan.handshakes"] = ps._handshakes.stats()
    out["handshake_verifier"] = PIPELINE.handshakes.stats()
    out["port_scan.sources"] = {"size": len(ps._state), "limit": ps.max_sources,
                                "evictions": ps.evictions}
    sh = PIPELINE.shell
    out["shell.flows"] = {"size": len(sh._flows), "limit": sh.max_flows,
                          "evictions": sh.evictions}
    return out


def state_evictions() -> Dict[str, int]:
    return {k: v["evictions"] for k, v in state_table_sizes().items()}


def tracker_limit() -> int:
    return TRACKER_MAX_KEYS


def set_tracker_limit(n: int) -> None:
    """Change every main.py tracker's ceiling (NIDS_MAX_TRACKED at startup)."""
    global TRACKER_MAX_KEYS
    TRACKER_MAX_KEYS = int(n)
    for t in _TRACKERS.values():
        t.set_limit(TRACKER_MAX_KEYS)


def load_asset_inventory():
    """Load assets.json if present: trusted IP↔MAC + authorised hosts.

    Optional — without it, ARP detection still works (learn-on-first-sight) but
    cannot tell the real host from the impostor. With it, attribution is exact.
    """
    TRUSTED_ARP.clear()
    KNOWN_HOSTS.clear()
    HOST_ADDRESSES.clear()
    if not ASSETS_PATH.exists():
        # This is the common fresh-deployment case, so it is also the moment the
        # operator most needs to know what is switched OFF. The early return used
        # to skip the Tier 2 warning below, which meant a sensor could run with
        # its strongest post-compromise rules silently doing nothing.
        print(f"[ASSETS] No inventory at {ASSETS_PATH}. Running with reduced detection:")
        print("[ASSETS]   - ARP uses learn-on-first-sight (no trust anchor), so it "
              "can see a MAC change but cannot say which host is the impostor.")
        print("[ASSETS]   - Rogue-host detection is off.")
        print("[ASSETS]   - Tier 2 exploit detection has no baseline: "
              "BEHAVIOR_UNEXPECTED_OUTBOUND watches no hosts and "
              "BEHAVIOR_NEW_LISTENING_PORT has nothing to diff against. A reverse "
              "shell to an allowed port (443) will only be caught once someone "
              "types into it (BEHAVIOR_INTERACTIVE_SHELL).")
        print("[ASSETS] Fix: copy assets.example.json to assets.json, or generate "
              "one with:  python baseline_assets.py --pcap <capture>")
        return
    try:
        data = json.loads(ASSETS_PATH.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        print(f"[ASSETS][WARN] Could not read {ASSETS_PATH}: {e}")
        return
    gw = data.get("gateway") or {}
    if gw.get("ip") and gw.get("mac"):
        TRUSTED_ARP[gw["ip"]] = gw["mac"].lower()
        KNOWN_HOSTS.add(gw["ip"])
    for ip, mac in (data.get("trusted_arp") or {}).items():
        TRUSTED_ARP[ip] = str(mac).lower()
        KNOWN_HOSTS.add(ip)
    for ip in (data.get("known_hosts") or []):
        KNOWN_HOSTS.add(ip)
    for name, ip in (data.get("host_addresses") or {}).items():
        try:
            HOST_ADDRESSES[str(name)] = str(ipaddress.ip_address(str(ip)))
        except ValueError:
            print(f"[ASSETS][WARN] host_addresses: {name!r} -> {ip!r} is not an IP")

    # ── Tier 2 baselines ──────────────────────────────────────────────────────
    # These are what "unexpected" is measured against. Without them Tier 2 falls
    # back to a learning window, which bakes in whatever was happening at the
    # time — fine for a lab, not something to rely on for a host that might
    # already be compromised.
    #
    # `hosts` is the general form and takes ANY machine, not just servers. That
    # matters: BEHAVIOR_UNEXPECTED_OUTBOUND is the only rule that catches a
    # reverse shell on an allowed port (443), and it only watches hosts that
    # have a baseline. A workstation with no entry here falls back to the port
    # heuristic, which exempts exactly the ports an attacker would choose.
    # `servers` is kept as an alias so existing inventories keep working.
    hosts = dict(data.get("servers") or {})
    hosts.update(data.get("hosts") or {})

    learning, strict = [], []
    for host, spec in hosts.items():
        spec = spec or {}
        ports = [int(p) for p in (spec.get("listening_ports") or [])]
        if ports:
            PIPELINE.listening.seed_baseline(host, ports)

        if spec.get("learn_outbound"):
            # Explicitly opted in to learn-on-first-sight. Findings will be
            # tagged baseline_source="learned" so they read with that caveat.
            PIPELINE.outbound.monitored.add(host)
            learning.append(host)
        else:
            allowed = set()
            for entry in (spec.get("allowed_outbound") or []):
                try:
                    ip, port = entry
                    allowed.add((ip, int(port)))
                except (TypeError, ValueError):
                    print(f"[ASSETS][WARN] Bad allowed_outbound entry for "
                          f"{host}: {entry!r} (expected [ip_or_null, port])")
            PIPELINE.outbound.seed_baseline(host, allowed)
            strict.append(host)
        KNOWN_HOSTS.add(host)

    scanners = {str(ip) for ip in (data.get("authorized_scanners") or [])}
    if scanners:
        PIPELINE.cfg.authorized_scanners |= scanners

    # Standing exemptions for BEHAVIOR_INTERACTIVE_SHELL. Needed only where
    # host_log_sensor.py is NOT deployed: without either, every legitimate SSH
    # session to that host raises a medium "cannot confirm this login" alert.
    shell_pairs = 0
    for entry in (data.get("authorized_shell_sessions") or []):
        try:
            client, server = entry
            PIPELINE.shell.authorize_pair(str(client), str(server))
            shell_pairs += 1
        except (TypeError, ValueError):
            print(f"[ASSETS][WARN] Bad authorized_shell_sessions entry: "
                  f"{entry!r} (expected [client_ip, server_ip])")

    print(f"[ASSETS] Loaded inventory: {len(TRUSTED_ARP)} trusted ARP entries, "
          f"{len(KNOWN_HOSTS)} known hosts, {len(strict)} host(s) with a strict "
          f"outbound baseline, {len(learning)} learning, "
          f"{len(PIPELINE.listening.baseline)} with a listening-port snapshot, "
          f"{len(PIPELINE.cfg.authorized_scanners)} authorized scanner(s), "
          f"{shell_pairs} authorized shell session pair(s).")
    if not hosts:
        print("[ASSETS] No 'hosts'/'servers' block - the strongest reverse-shell "
              "rule (BEHAVIOR_UNEXPECTED_OUTBOUND) watches nothing, and a "
              "callback on an allowed port like 443 will only be caught by "
              "BEHAVIOR_INTERACTIVE_SHELL once someone types into it. "
              "Generate a starter inventory with baseline_assets.py.")


# ─────────────────────────────────────────────
#  HOST PROFILE PERSISTENCE
# ─────────────────────────────────────────────
_profile_save_lock = threading.Lock()
# Its own stop event, deliberately NOT sniffer_stop_event: /control/stop pauses
# capture but must not throw away the profiles learned so far, and the saver has
# to keep running so the last of them reaches disk.
_profile_saver_stop = threading.Event()


def load_host_profiles() -> int:
    """Restore learned per-host profiles from disk. Returns profiles loaded.

    Optional and non-fatal in every failure mode. A missing file is the normal
    first-run case; a corrupt one costs the warm-up period, not the sensor.
    """
    if not HOST_PROFILE_PATH.exists():
        print(f"[PROFILES] No profile store at {HOST_PROFILE_PATH}. Every host "
              f"starts in warm-up ({HOST_PROFILE_MIN_OBS} connections and "
              f"{HOST_PROFILE_MIN_AGE:.0f}s before novelty answers are trusted).")
        return 0
    try:
        with open(HOST_PROFILE_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        print(f"[PROFILES][WARN] Could not read {HOST_PROFILE_PATH}: {e}. "
              f"Starting with empty profiles.")
        return 0
    loaded = PIPELINE.profiles.load(data)
    stats = PIPELINE.profiles.stats()
    print(f"[PROFILES] Restored {loaded} host profile(s) from "
          f"{HOST_PROFILE_PATH} - {stats['established']} established, "
          f"{stats['peers']} peer relationships.")
    return loaded


def save_host_profiles() -> bool:
    """Flush profiles to disk. Written to a temp file and renamed, so a crash
    mid-write leaves the previous baseline intact rather than a truncated one."""
    tmp = HOST_PROFILE_PATH.with_suffix(HOST_PROFILE_PATH.suffix + ".tmp")
    try:
        with _profile_save_lock:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(PIPELINE.profiles.to_dict(), fh)
            os.replace(tmp, HOST_PROFILE_PATH)
        return True
    except (OSError, TypeError, ValueError) as e:
        print(f"[PROFILES][WARN] Could not save profiles: {e}")
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def _profile_saver_worker():
    """Periodic flush. Daemon thread, so it never holds up shutdown; the
    shutdown handler takes the final snapshot."""
    while not _profile_saver_stop.wait(HOST_PROFILE_SAVE_SEC):
        save_host_profiles()


system_stats = {
    "packets_captured": 0,
    "alerts_generated": 0,
    "start_time": None,
    "running": False,
    # Last capture failure, surfaced through /status so a dead sniffer is
    # visible on the dashboard instead of looking like an idle network.
    "sniffer_error": None,
    # Packets whose processing raised (see process_packet). Non-zero means a
    # detector has a parsing bug or someone is sending packets crafted to hit one.
    "packet_errors": 0,
    "last_packet_error": None,
}

sniffer_thread: Optional[threading.Thread] = None
sniffer_stop_event = threading.Event()

# ─────────────────────────────────────────────
#  MITRE ATT&CK MAPPING + KILL-CHAIN MODEL
# ─────────────────────────────────────────────
# Kill-chain state lives in ONE place: the correlation engine in
# detection/correlation.py (windowed, per source, LRU-capped). main.py used to
# keep a second, unwindowed per-host tracker that answered the same question
# differently; it was removed, and "Active Intrusion" is now raised by the engine.
#
# Per-rule stage/tactic/technique now live on the Rule objects in the catalogue.
# EXTERNAL_SENSOR_STAGES covers the host/cloud log sensors, whose alert types are
# not packet rules but still belong on the same chain.


def _mitre_for(alert_type: str, rule_id: Optional[str] = None):
    """Return (stage, tactic, technique) for an alert, or (None, None, None)."""
    rule = resolve_rule(rule_id, alert_type)
    if rule is not None and rule.stage:
        return (rule.stage, rule.tactic, rule.technique)
    return EXTERNAL_SENSOR_STAGES.get(alert_type, (None, None, None))


# ─────────────────────────────────────────────
#  ALERT ENGINE
# ─────────────────────────────────────────────
# Every alert takes ONE path: Finding -> PIPELINE.publish -> _on_published_alert.
# The pipeline handles dedup/retention and correlation; this callback handles the
# side effects that only make sense in the server (persist, log, kill-chain
# state). Keeping it to a single path is what removes the old engine's
# re-entrancy hazard, where correlation called back into alert generation.
def safe_print(text: str) -> None:
    """Print that cannot raise on a non-UTF-8 stdout.

    Windows cp1252 and Linux LANG=C under systemd/nohup cannot encode the arrows
    and box characters that keep finding their way into alert text. Previously
    that raised UnicodeEncodeError *inside* the capture thread, which killed the
    alert and, on the API path, returned a 500. Alert text is operator-facing
    prose from many call sites, so the encoding guarantee belongs here at the
    one place it is written out — not in a promise that every future f-string
    stays ASCII.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        enc = (getattr(sys.stdout, "encoding", None) or "ascii")
        print(text.encode(enc, "replace").decode(enc, "replace"))
    except Exception:
        pass          # logging must never take down capture


def _on_published_alert(alert: Dict) -> None:
    """Called by the pipeline for each alert that survives deduplication."""
    with alerts_lock:
        system_stats["alerts_generated"] += 1

    try:
        db_insert_alert(alert)
        if alert["id"] % 1000 == 0:
            db_prune_alerts()
    except Exception as e:
        safe_print(f"[DB][WARN] Could not persist alert {alert['id']}: {e}")

    safe_print(f"[{alert['severity'].upper():8s}] "
               f"{alert.get('rule_id') or alert['type']} -> {alert['message']}")

    # Entity-graph layer: consumes what the pipeline published, after it is
    # persisted. Its failures are logged, never raised into the capture path.
    try:
        GRAPH.on_alert(alert)
    except Exception as e:
        safe_print(f"[GRAPH][WARN] could not ingest alert {alert.get('id')}: {e!r}")


_alert_id_lock = threading.Lock()
_alert_id_counter = [0]


def _next_alert_id() -> int:
    """Monotonic IDs that continue past whatever is already persisted."""
    with _alert_id_lock:
        _alert_id_counter[0] += 1
        return _alert_id_counter[0]


# Repeats arrive at the attacker's packet rate (a replayed exploit packet fires
# its signature every time) and this hook runs on the capture thread, so it
# must not cost a SQLite commit per repeat. A record is written on a reopen, at
# the same count milestones the dedup log uses, or at most once per
# REPEAT_PERSIST_SEC; everything in between waits in _repeat_pending and is
# flushed before History is read, so History still shows the exact count.
# A background thread also flushes it every REPEAT_FLUSH_SEC, off the capture
# thread, so readers of the database file (the Active Response Engine) see the
# end of a burst without waiting for someone to open History.
REPEAT_PERSIST_SEC = 5.0
REPEAT_FLUSH_SEC = float(os.environ.get("NIDS_REPEAT_FLUSH_SEC", "1"))
_REPEAT_TRACK_MAX = 20_000
_repeat_flusher_stop = threading.Event()
_repeat_lock = threading.Lock()
_repeat_written_at: Dict[int, float] = {}            # id -> monotonic time of last write
_repeat_pending: Dict[int, Tuple[int, float]] = {}   # id -> (count, wall time seen)


def _on_repeat_alert(rec: Dict) -> None:
    """Called by the pipeline when a finding folds into an existing alert."""
    try:
        GRAPH.on_repeat(rec)            # keeps the entities alive; no new alert id
    except Exception as e:
        safe_print(f"[GRAPH][WARN] could not apply repeat of {rec.get('id')}: {e!r}")
    try:
        aid, count = rec["id"], int(rec.get("count") or 1)
        now = time.monotonic()
        with _repeat_lock:
            last = _repeat_written_at.get(aid)
            due = (rec.get("reopened") or last is None
                   or count in (2, 10, 100, 1000) or count % 1000 == 0
                   or now - last >= REPEAT_PERSIST_SEC)
            if not due:
                _repeat_pending[aid] = (count, time.time())
                return
            if len(_repeat_written_at) >= _REPEAT_TRACK_MAX:
                _repeat_written_at.clear()     # worst case: one extra write per id
            _repeat_written_at[aid] = now
            _repeat_pending.pop(aid, None)
        db_touch_alert(rec)
    except Exception as e:
        safe_print(f"[DB][WARN] Could not persist repeat of alert {rec.get('id')}: {e}")


def flush_repeat_writes() -> None:
    """Write every deferred repeat count. Called before History reads the DB
    and at shutdown; runs on the caller's thread, never the capture thread."""
    with _repeat_lock:
        pending = [(c, seen, aid) for aid, (c, seen) in _repeat_pending.items()]
        _repeat_pending.clear()
    if not pending:
        return
    try:
        db_touch_counts(pending)
    except Exception as e:
        safe_print(f"[DB][WARN] Could not persist {len(pending)} repeat count(s): {e}")


def _repeat_flusher_worker():
    """Write deferred repeat counts every REPEAT_FLUSH_SEC. Daemon thread; the
    shutdown handler does the final flush."""
    while not _repeat_flusher_stop.wait(REPEAT_FLUSH_SEC):
        flush_repeat_writes()


def _wire_pipeline() -> None:
    PIPELINE.on_alert = _on_published_alert
    PIPELINE.on_repeat = _on_repeat_alert
    PIPELINE.next_alert_id = _next_alert_id


_wire_pipeline()


def publish_finding(finding: Finding) -> Optional[Dict]:
    """Route a detector's Finding into the single alert path."""
    return PIPELINE.publish(finding)


# Hostname -> IP for hosts the host sensor reports on. auth.log names the server
# by its syslog hostname, but flows are keyed by IP, so without this mapping a
# confirmed login could never match the session it confirms. assets.json key:
# "host_addresses": {"web-prod-01": "192.168.56.101"}
HOST_ADDRESSES: Dict[str, str] = {}
_unmapped_hosts_warned: set = set()


def _host_address(name: str) -> Optional[str]:
    """An IP for `name`: itself if it is one, else the assets.json mapping."""
    try:
        return str(ipaddress.ip_address(name))
    except ValueError:
        pass
    ip = HOST_ADDRESSES.get(name)
    if ip is None and name not in _unmapped_hosts_warned:
        _unmapped_hosts_warned.add(name)
        print(f"[ASSETS] Host sensor reported a login on '{name}', which has no IP "
              f"in assets.json 'host_addresses'. Its SSH sessions cannot be "
              f"matched to the login, so they will raise a medium shell alert. "
              f"Fix: add \"{name}\": \"<its IP>\" under host_addresses.")
    return ip


def generate_alert(
    alert_type: str,
    severity: str,
    src: str,
    dst: Optional[str],
    protocol: str,
    message: str,
    details: Optional[Dict] = None,
    rule_id: Optional[str] = None,
    _from_correlation: bool = False,   # kept for call-site compatibility; unused
    vouch_for_login: bool = False,
) -> Optional[Dict]:
    """Legacy entry point, kept so the host/cloud sensors and POST /alert work.

    Resolves the alert to a catalogue rule where one exists (by explicit
    `rule_id`, else by legacy type name) so that even alerts raised the old way
    carry a rule_id, a kill-chain stage and MITRE mapping.

    Returns None when the alert was deduplicated into an existing record — the
    event is still counted on that record, it just is not a new alert.
    """
    rule = resolve_rule(rule_id, alert_type)
    stage, tactic, technique = _mitre_for(alert_type, rule_id)

    # A confirmed login from the host auth-log sensor is the ONLY thing that can
    # tell a legitimate SSH session from a shell that merely looks like one — the
    # two are identical on the wire because they are the same kind of session.
    # Feeding it back suppresses BEHAVIOR_INTERACTIVE_SHELL for the matching
    # session (same pair, SSH port, started near the login - see
    # InteractiveShellDetector._is_authorized).
    #
    # Only a sensor with the authority to vouch (the host sensor) can do this;
    # it used to be any holder of the shared key.
    if alert_type == "SSH Login" and src and dst and vouch_for_login:
        server = _host_address(dst)
        if server:
            PIPELINE.shell.note_authorized_session(src, server)

    return publish_finding(Finding(
        rule_id=(rule.rule_id if rule else (rule_id or alert_type)),
        src=src, dst=dst, protocol=protocol, message=message,
        details=dict(details or {}),
        severity_override=severity,
        title_override=alert_type,
        stage_override=stage,
        tactic_override=tactic,
        technique_override=technique,
    ))

# ─────────────────────────────────────────────
#  DETECTION MODULES
# ─────────────────────────────────────────────
# Port-scan and stealth-scan detection moved to detection/scan_rules.py
# (PortScanDetector). The old `detect_stealth_scan` collapsed -sF/-sN/-sX into a
# single "Stealth Scan" label with no distinguishing detail; each variant now has
# its own rule ID and carries its decoded flags. Long-horizon low-and-slow recon
# is still handled by `detect_slow_scan` below (rule SCAN_SLOW_RATE).


def detect_ddos(src: str, dst: str):
    t = ddos_tracker[src]
    now = time.time()

    t["timestamps"] = [ts for ts in t["timestamps"] if now - ts < DDOS_WINDOW]
    t["timestamps"].append(now)

    if len(t["timestamps"]) > DDOS_PACKET_THRESHOLD:
        count = len(t["timestamps"])
        generate_alert(
            "Packet Flood / DDoS", "critical", src, dst, "Multiple",
            f"DDoS: {src} -> {dst}, {count} pkts in {DDOS_WINDOW}s",
            {"packet_count": count, "window_seconds": DDOS_WINDOW,
             "packets_per_sec": round(count / DDOS_WINDOW, 1)},
            rule_id="FLOOD_PACKET_RATE",
        )
        t["timestamps"].clear()


def detect_syn_flood(src: str, dst: str):
    t = syn_tracker[src]
    t["syn"] += 1

    if t["syn"] > SYN_FLOOD_THRESHOLD:
        ratio = t["syn"] / max(t["ack"], 1)
        if ratio > SYN_ACK_RATIO_LIMIT:
            generate_alert(
                "SYN Flood", "critical", src, dst, "TCP",
                f"SYN flood: {src} -> {dst}, {t['syn']} SYNs, ratio={ratio:.1f}",
                {"syn_count": t["syn"], "ack_count": t["ack"],
                 "syn_ack_ratio": round(ratio, 2), "window_seconds": SYN_FLOOD_WINDOW},
                rule_id="FLOOD_SYN",
            )
            t["syn"] = 0
            t["ack"] = 0


# Brute-force detection moved to detection/scan_rules.py (BruteForceDetector).
# It now splits BRUTEFORCE_STANDARD_RATE from BRUTEFORCE_LOW_RATE on the measured
# attempts/sec and records that figure on the alert, instead of emitting one
# generic "Brute Force Attempt" for both.


def detect_udp_amplification(src: str, dst: str, dst_port: int, pkt_len: int):
    if dst_port not in UDP_AMP_PORTS:
        return

    t = udp_amp_tracker[src]
    now = time.time()

    t["timestamps"] = [ts for ts in t["timestamps"] if now - ts < UDP_AMP_WINDOW]
    t["timestamps"].append(now)

    if len(t["timestamps"]) > UDP_AMP_THRESHOLD:
        generate_alert(
            "UDP Amplification", "high", src, dst, "UDP",
            f"UDP amp: {src} -> {dst}:{dst_port}, {len(t['timestamps'])} reqs in {UDP_AMP_WINDOW}s",
            {"dst_port": dst_port, "request_count": len(t["timestamps"]), "pkt_size": pkt_len},
        )
        t["timestamps"].clear()

# ─────────────────────────────────────────────
#  POST-COMPROMISE DETECTION HELPERS
# ─────────────────────────────────────────────
def is_internal(ip: str) -> bool:
    """True if an IP belongs to our network (RFC1918 / configured prefixes)."""
    return ip.startswith(INTERNAL_PREFIXES)


# ─────────────────────────────────────────────
#  ENTITY-GRAPH CORRELATION (detection/graph)
# ─────────────────────────────────────────────
# Cross-entity chains (pivot, fan-in) over a sliding window, built from the
# alerts the pipeline publishes. Runs BESIDE the per-source CorrelationEngine,
# not instead of it. NIDS_GRAPH_MODE=shadow (default) decides chains but only
# logs them; =emit publishes them. All knobs: detection/graph/settings.py.
def _emit_graph_chain(chain, severity: str, gated: bool) -> None:
    publish_finding(Finding(
        rule_id=chain.rule_id, src=chain.src, dst=chain.dst, protocol="Multiple",
        message=chain.description + (" [every step forgeable - downgraded]" if gated else ""),
        details=dict(chain.details(), gated=gated),
        severity_override=severity,
    ))


def build_graph(shadow_log: Optional[str] = None) -> GraphCorrelator:
    settings = GraphSettings.from_env(default_window=CORRELATION_WINDOW_SEC)
    if shadow_log is not None:
        settings.shadow_log = shadow_log
    return GraphCorrelator(settings, is_internal=is_internal,
                           resolve=lambda name: HOST_ADDRESSES.get(name),
                           emit=_emit_graph_chain)


GRAPH = build_graph()


def rebuild_graph() -> Dict:
    """Rebuild the graph from the alerts table: every row last seen inside the
    graph's retention horizon (indexed on created_at)."""
    since = time.time() - GRAPH.horizon_sec
    return GRAPH.replay(db_alerts_since(since))


def _prune(timestamps: list, window: float, now: float) -> list:
    return [t for t in timestamps if now - t < window]


def _coeff_of_variation(intervals: List[float]) -> float:
    """Std-dev / mean of inter-arrival gaps. Low = very regular = beacon-like."""
    if len(intervals) < 2:
        return 999.0
    mean = sum(intervals) / len(intervals)
    if mean <= 0:
        return 999.0
    var = sum((x - mean) ** 2 for x in intervals) / len(intervals)
    return (var ** 0.5) / mean


def _pc_should_fire(key: str, cooldown: float = 60.0) -> bool:
    """Rate-limit a post-compromise verdict so it fires once per cooldown."""
    now = time.time()
    with pc_lock:
        last = _recent_pc_alerts.get(key, 0.0)
        if now - last < cooldown:
            return False
        _recent_pc_alerts[key] = now
        return True


# A session with a just-brute-forced service that moves clearly more data than a
# failed-auth teardown = the login worked. Tuned above a couple of SSH banners.
BREACH_SESSION_BYTES = 12000


def note_bruteforce_target(src: str, dst: str, port: int):
    """Remember that `src` brute-forced `dst:port`. We then watch traffic with
    that target: a sustained, data-heavy session there implies the login worked.

    (TCP completes even for FAILED logins — auth is above TCP — so mere
    connection establishment is not proof. Byte volume of the session is the
    honest packet-level discriminator between a failed attempt and a breach.)"""
    breach_hot_targets[src][(dst, port)] = {"ts": time.time(), "bytes": 0, "fired": False}


# ─────────────────────────────────────────────
#  POST-COMPROMISE DETECTORS
# ─────────────────────────────────────────────
def track_hot_target_traffic(src: str, dst: str, sport: int, dport: int, plen: int):
    """Accumulate bytes exchanged with a brute-forced ("hot") target. When a
    single session there grows past BREACH_SESSION_BYTES, treat it as a breach.

    Matches traffic in either direction of the session with the hot target."""
    now = time.time()
    initiator = server = None
    port = 0
    rec = None
    # client → server:  src=attacker, dst=target, dport=service port
    r = breach_hot_targets.get(src, {}).get((dst, dport))
    if r is not None:
        initiator, server, port, rec = src, dst, dport, r
    else:
        # server → client:  src=target(service), dst=attacker, sport=service port
        r = breach_hot_targets.get(dst, {}).get((src, sport))
        if r is not None:
            initiator, server, port, rec = dst, src, sport, r
    if rec is None:
        return
    if now - rec["ts"] > BREACH_MEMORY_SEC:
        breach_hot_targets[initiator].pop((server, port), None)
        return
    rec["bytes"] += plen
    if rec["bytes"] >= BREACH_SESSION_BYTES and not rec["fired"] and \
            _pc_should_fire(f"breach:{initiator}:{server}:{port}", cooldown=180):
        rec["fired"] = True
        kb = round(rec["bytes"] / 1024, 1)
        generate_alert(
            "Breach", "critical", initiator, server, "TCP",
            f"SUSPECTED COMPROMISE: {initiator} opened a sustained session on "
            f"{server}:{port} ({kb} KB) right after brute-forcing it - "
            f"attacker appears to be INSIDE",
            {"target_port": port, "session_bytes": rec["bytes"],
             "evidence": "data-heavy session immediately after brute-force storm",
             "confidence": "medium (network-inferred; confirm via host auth logs — Phase 2)"},
        )


def detect_lateral_movement_net(initiator: str, target: str, tport: int):
    """Internal host establishing sessions to many internal hosts on admin ports."""
    if tport not in LATERAL_PORTS:
        return
    if not (is_internal(initiator) and is_internal(target)):
        return
    now = time.time()
    t = lateral_tracker[initiator]
    t["timestamps"] = _prune(t["timestamps"], LATERAL_WINDOW, now)
    t["timestamps"].append(now)
    t["dests"].add(target)
    if len(t["dests"]) >= LATERAL_THRESHOLD and \
            _pc_should_fire(f"lateral:{initiator}", cooldown=90):
        generate_alert(
            "Lateral Movement", "critical", initiator, None, "TCP",
            f"Lateral movement: internal host {initiator} opened sessions to "
            f"{len(t['dests'])} internal hosts on admin ports in {LATERAL_WINDOW}s",
            {"internal_targets": len(t["dests"]), "window_seconds": LATERAL_WINDOW,
             "targets": sorted(t["dests"])[:12]},
        )
        lateral_tracker[initiator] = {"dests": set(), "timestamps": []}


def detect_reverse_shell(initiator: str, target: str, tport: int):
    """Internal host initiating an OUTBOUND session to the Internet on a port
    that is not normal client traffic — a callback to the attacker.

    This is the FALLBACK for hosts with no baseline in assets.json. For hosts
    that do have one, Tier 2's BEHAVIOR_UNEXPECTED_OUTBOUND is strictly better:
    it compares against that host's own normal behaviour instead of a global
    port list, so it also catches a callback on tcp/443.
    """
    if not (is_internal(initiator) and not is_internal(target)):
        return
    if tport in COMMON_OUTBOUND_PORTS:
        return
    if initiator in PIPELINE.outbound.monitored:
        return   # a baselined host: the stronger Tier 2 rule owns it
    if _pc_should_fire(f"revshell:{initiator}:{target}:{tport}", cooldown=120):
        generate_alert(
            "Uncommon Egress Port", "high", initiator, target, "TCP",
            f"Reverse-shell indicator: internal host {initiator} called OUT to "
            f"{target}:{tport} (non-standard port) - possible attacker callback",
            {"dst_port": tport, "destination": target,
             "direction": "internal->external",
             "indicator": "reverse shell (port heuristic, no host baseline)",
             "note": "add this host to assets.json 'servers' for baseline-based "
                     "detection, which also catches callbacks on common ports"},
            rule_id="BEHAVIOR_UNCOMMON_EGRESS_PORT",
        )


def detect_c2_beacon(initiator: str, target: str):
    """Repeated, regularly-timed outbound connections to one external IP.

    Delegates to Tier 2's BeaconDetector (detection/exploit_tier2.py) so the
    interval-variance analysis has exactly one implementation, unit-tested
    against both a jittered beacon and bursty human traffic.
    """
    if not (is_internal(initiator) and not is_internal(target)):
        return
    finding = PIPELINE.beacon.observe_connection(initiator, target)
    if finding is not None:
        publish_finding(finding)


def detect_data_exfiltration_net(src: str, dst: str, plen: int):
    """Sustained outbound bytes from an internal host to an external IP."""
    if not (is_internal(src) and not is_internal(dst)):
        return
    now = time.time()
    t = exfil_tracker[src]
    t["timestamps"] = _prune(t["timestamps"], EXFIL_WINDOW, now)
    if not t["timestamps"]:
        t["bytes"] = 0
    t["timestamps"].append(now)
    t["bytes"] += plen
    t["top"] = dst
    if t["bytes"] > EXFIL_BYTES_THRESHOLD and \
            _pc_should_fire(f"exfil:{src}", cooldown=120):
        mb = round(t["bytes"] / 1_000_000, 1)
        generate_alert(
            "Data Exfiltration", "critical", src, dst, "Multiple",
            f"Data exfiltration: internal host {src} sent {mb} MB to external "
            f"IP {dst} within {EXFIL_WINDOW}s",
            {"bytes_transferred": t["bytes"], "megabytes": mb, "destination": dst,
             "window_seconds": EXFIL_WINDOW},
        )
        exfil_tracker[src] = {"bytes": 0, "timestamps": [], "top": None}


def detect_data_staging(src: str, dst: str, plen: int):
    """One internal host aggregating large data FROM many internal hosts."""
    if not (is_internal(src) and is_internal(dst)):
        return
    now = time.time()
    t = staging_tracker[dst]
    t["timestamps"] = _prune(t["timestamps"], STAGING_WINDOW, now)
    if not t["timestamps"]:
        t["srcs"] = BoundedDict(int, max_keys=4096)
    t["timestamps"].append(now)
    t["srcs"][src] += plen
    total = sum(t["srcs"].values())
    if len(t["srcs"]) >= STAGING_SRC_THRESHOLD and total >= STAGING_BYTES_THRESHOLD \
            and _pc_should_fire(f"staging:{dst}", cooldown=180):
        mb = round(total / 1_000_000, 1)
        generate_alert(
            "Data Staging", "high", dst, None, "TCP",
            f"Data staging: internal host {dst} aggregated {mb} MB from "
            f"{len(t['srcs'])} internal hosts in {STAGING_WINDOW}s - pre-exfil collection",
            {"source_hosts": len(t["srcs"]), "megabytes": mb,
             "window_seconds": STAGING_WINDOW},
        )
        staging_tracker[dst] = {"srcs": BoundedDict(int, max_keys=4096), "timestamps": []}


def on_connection_established(initiator: str, target: str, tport: int):
    """Called when a TCP handshake completes (SYN -> SYN-ACK seen).

    Establishment (not just a SYN probe) is what separates a real session
    from reconnaissance — so the highest-signal post-compromise checks run here.
    (Breach itself is byte-driven, handled in track_hot_target_traffic.)
    """
    detect_lateral_movement_net(initiator, target, tport)
    detect_reverse_shell(initiator, target, tport)
    detect_c2_beacon(initiator, target)


def _prune_handshakes(now: float):
    """Drop stale pending SYNs so the handshake table can't grow unbounded."""
    if len(handshake_tracker) < HANDSHAKE_MAX_ENTRIES:
        return
    stale = [k for k, ts in handshake_tracker.items() if now - ts > HANDSHAKE_TTL_SEC]
    for k in stale:
        handshake_tracker.pop(k, None)


# ─────────────────────────────────────────────
#  PROTOCOL / TRUST-BOUNDARY DETECTORS
# ─────────────────────────────────────────────
def _shannon(s: str) -> float:
    """Shannon entropy (bits/char). High = random-looking = encoded payload."""
    if not s:
        return 0.0
    freq = defaultdict(int)
    for ch in s:
        freq[ch] += 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def _dns_parent(qname: str) -> str:
    """Registered-ish parent domain: the last two labels of a query name."""
    labels = qname.rstrip(".").split(".")
    return ".".join(labels[-2:]) if len(labels) >= 2 else qname.rstrip(".")


def _is_tunnel_qname(qname: str, qtype: int) -> bool:
    """Heuristic: does this DNS query look like tunneled data rather than a
    normal hostname lookup?"""
    q = qname.rstrip(".")
    if not q:
        return False
    if qtype in DNS_SUSPICIOUS_QTYPES:            # TXT/NULL/zone-transfer
        return True
    labels = q.split(".")
    if any(len(lbl) > DNS_LONG_LABEL for lbl in labels):   # one giant label
        return True
    # Long overall name whose subdomain looks high-entropy (base32/hex payload).
    if len(q) > DNS_QNAME_LEN:
        sub = "".join(labels[:-2]) if len(labels) > 2 else labels[0]
        if _shannon(sub) >= DNS_ENTROPY_MIN:
            return True
    return False


def detect_metadata_access(src: str, dst: str):
    """Burst of connections to a cloud metadata (IMDS) endpoint — the SSRF
    credential-theft trust-boundary attack. A single hit is normal SDK traffic;
    a rapid burst is enumeration/harvesting."""
    if dst not in METADATA_IPS:
        return
    now = time.time()
    t = metadata_tracker[src]
    t[:] = _prune(t, IMDS_WINDOW, now)
    t.append(now)
    if len(t) >= IMDS_BURST_THRESHOLD and _pc_should_fire(f"imds:{src}", 90):
        generate_alert(
            "Cloud Metadata Access", "high", src, dst, "TCP",
            f"Cloud metadata harvesting: {src} hit IMDS {dst} {len(t)} times in "
            f"{IMDS_WINDOW}s - possible SSRF stealing instance IAM credentials",
            {"metadata_ip": dst, "hits": len(t), "window_seconds": IMDS_WINDOW,
             "note": "single accesses are normal SDK traffic; bursts are not"},
        )
        metadata_tracker[src] = []


def detect_dns_tunneling(src: str, qname: str, qtype: int):
    """Sustained long / high-entropy DNS queries to one parent domain = data
    smuggled over DNS (covert exfil / C2)."""
    if not _is_tunnel_qname(qname, qtype):
        return
    parent = _dns_parent(qname)
    now = time.time()
    key = (src, parent)
    t = dns_tracker[key]
    t["timestamps"] = _prune(t["timestamps"], DNS_WINDOW, now)
    t["timestamps"].append(now)
    if len(t["timestamps"]) >= DNS_TUNNEL_THRESHOLD and \
            _pc_should_fire(f"dnstun:{src}:{parent}", 120):
        generate_alert(
            "DNS Tunneling", "high", src, None, "UDP",
            f"DNS tunneling: {src} sent {len(t['timestamps'])} long/high-entropy "
            f"queries to *.{parent} in {DNS_WINDOW}s - data exfil over DNS",
            {"parent_domain": parent, "suspicious_queries": len(t["timestamps"]),
             "window_seconds": DNS_WINDOW, "sample_qname": qname.rstrip(".")[:80]},
        )
        dns_tracker[key] = {"timestamps": []}


def detect_arp_spoofing(ip: str, mac: str):
    """One IP claimed by an unexpected MAC = ARP poisoning / MITM.

    With an asset inventory we know the RIGHT MAC, so we can name the impostor
    even if the sensor started mid-attack (fixes the first-seen-wins inversion).
    Without one, we fall back to learn-on-first-sight and flag it as unverified.
    """
    mac = (mac or "").lower()
    if not ip or not mac:
        return

    # Rogue device: an internal IP not in the authorised inventory.
    if KNOWN_HOSTS and is_internal(ip) and ip not in KNOWN_HOSTS and ip not in _rogue_seen:
        _rogue_seen.add(ip)
        generate_alert(
            "Rogue Host", "medium", ip, None, "ARP",
            f"Rogue device: {ip} ({mac}) announced on the LAN but is not in the "
            f"asset inventory - unauthorised host",
            {"ip": ip, "mac": mac},
        )

    trusted = TRUSTED_ARP.get(ip)
    if trusted:
        # We have ground truth. Any other MAC for this IP is the attacker.
        if mac != trusted and _pc_should_fire(f"arp:{ip}", ARP_COOLDOWN):
            generate_alert(
                "ARP Spoofing", "critical", ip, None, "ARP",
                f"ARP spoofing CONFIRMED: {ip} should be at {trusted} (asset "
                f"inventory) but ARP now claims {mac} - {mac} is the impostor / MITM",
                {"ip": ip, "legitimate_mac": trusted, "impostor_mac": mac,
                 "verified": True},
            )
        return

    # No trust anchor — learn first mapping, flag later conflicts as unverified.
    prev = arp_ip_mac.get(ip)
    if prev is None:
        arp_ip_mac[ip] = mac
        return
    if prev != mac:
        if _pc_should_fire(f"arp:{ip}", ARP_COOLDOWN):
            generate_alert(
                "ARP Spoofing", "high", ip, None, "ARP",
                f"ARP anomaly: IP {ip} MAC changed {prev} -> {mac} - possible MITM "
                f"(no asset baseline to confirm which is legitimate)",
                {"ip": ip, "old_mac": prev, "new_mac": mac, "verified": False,
                 "note": "add this host to assets.json for verified attribution"},
            )
        arp_ip_mac[ip] = mac


def detect_distributed_scan(src: str, dst: str, port: int):
    """Many sources each probing one destination = coordinated / botnet scan
    that slips under the per-source port-scan threshold."""
    now = time.time()
    t = distributed_tracker[dst]
    if now - t["start"] > DISTRIBUTED_WINDOW:
        t["srcs"] = BoundedDict(set, max_keys=4096)
        t["start"] = now
    t["srcs"][src].add(port)
    scanning = [s for s, ports in t["srcs"].items() if len(ports) >= DISTRIBUTED_PORTS_MIN]
    if len(scanning) >= DISTRIBUTED_SRC_MIN and \
            _pc_should_fire(f"distscan:{dst}", 60):
        generate_alert(
            "Distributed Scan", "high", None, dst, "TCP",
            f"Distributed scan: {len(scanning)} sources coordinated a port scan "
            f"against {dst} within {DISTRIBUTED_WINDOW}s (each below the single-host "
            f"threshold)",
            {"target": dst, "source_count": len(scanning),
             "sources": sorted(scanning)[:12], "window_seconds": DISTRIBUTED_WINDOW},
        )
        distributed_tracker[dst] = {"srcs": BoundedDict(set, max_keys=4096), "start": now}


def detect_slow_scan(src: str, port: int):
    """Distinct ports probed by one source over a LONG horizon — defeats the
    short stealth-scan window (low-and-slow reconnaissance)."""
    now = time.time()
    ports = slowscan_tracker[src]
    ports[port] = now
    # Decay: forget ports older than the long horizon.
    for p in [p for p, ts in ports.items() if now - ts > SLOWSCAN_WINDOW]:
        del ports[p]
    if len(ports) >= SLOWSCAN_THRESHOLD and _pc_should_fire(f"slowscan:{src}", 300):
        generate_alert(
            "Slow Scan", "medium", src, None, "TCP",
            f"Low-and-slow scan: {src} probed {len(ports)} distinct ports over "
            f"up to {SLOWSCAN_WINDOW // 60} min - evading short-window detection",
            {"distinct_ports": len(ports), "horizon_seconds": SLOWSCAN_WINDOW},
        )
        slowscan_tracker[src] = {}


def update_baseline(src: str):
    """Per-source connection-rate EWMA. Flags a source whose activity spikes far
    above its OWN learned normal — an adaptive alternative to fixed thresholds."""
    now = time.time()
    b = baseline_tracker[src]
    bucket = int(now // BASELINE_BUCKET)
    if b["bucket"] is None:
        b["bucket"] = bucket
    if bucket == b["bucket"]:
        b["count"] += 1
        return
    # Bucket rolled over — evaluate the completed bucket against the baseline.
    completed = b["count"]
    ewma, ewvar, samples = b["ewma"], b["ewvar"], b["samples"]
    if ewma is not None and samples >= BASELINE_MIN_SAMPLES and \
            completed >= BASELINE_MIN_COUNT:
        std = ewvar ** 0.5
        if completed > ewma + BASELINE_K * std and _pc_should_fire(f"baseline:{src}", 120):
            generate_alert(
                "Traffic Anomaly", "medium", src, None, "TCP",
                f"Adaptive baseline: {src} opened {completed} connections in "
                f"{BASELINE_BUCKET}s vs a learned norm of ~{ewma:.1f} "
                f"(> {BASELINE_K:.0f}σ) - unusual burst for this host",
                {"burst": completed, "baseline_mean": round(ewma, 1),
                 "baseline_std": round(std, 1), "sigma": BASELINE_K},
            )
    # Update EWMA/EWVar with the completed bucket, then start a fresh bucket.
    if ewma is None:
        b["ewma"] = float(completed)
    else:
        diff = completed - ewma
        b["ewma"] = ewma + BASELINE_ALPHA * diff
        b["ewvar"] = (1 - BASELINE_ALPHA) * (ewvar + BASELINE_ALPHA * diff * diff)
    b["samples"] = samples + 1
    b["bucket"] = bucket
    b["count"] = 1


# ─────────────────────────────────────────────
#  PACKET PROCESSOR
# ─────────────────────────────────────────────
def process_packet(packet):
    """Per-packet error boundary around the detection path.

    Every packet is attacker-supplied input. If one of them makes a detector
    raise, the exception must cost that packet only: escaping into scapy's
    sniff() closes the capture socket and silently drops everything queued
    behind it, which is a blind spot an attacker can trigger on demand. The
    failure is counted and shown in /status rather than swallowed, so a parsing
    bug is visible instead of looking like a quiet network.
    """
    try:
        _process_packet(packet)
    except Exception as e:                      # noqa: BLE001 - boundary by design
        system_stats["packet_errors"] += 1
        system_stats["last_packet_error"] = (
            f"{datetime.now().strftime('%H:%M:%S')} {type(e).__name__}: {e}")[:300]


def _process_packet(packet):
    system_stats["packets_captured"] += 1

    # ARP has no IP layer — handle it before the IP guard (L2 trust boundary).
    if ARP is not None and packet.haslayer(ARP):
        arp = packet[ARP]
        # op 1=who-has (request), 2=is-at (reply); both announce psrc→hwsrc.
        detect_arp_spoofing(getattr(arp, "psrc", ""), getattr(arp, "hwsrc", ""))
        return

    if not packet.haslayer(IP):
        return

    # ── FRAGMENT REASSEMBLY, before any rule sees the packet ──────────────────
    # nmap -f splits the TCP header across fragments so the flags byte and the
    # ports land in different packets, and neither one matches a scan signature.
    # Reassembling first makes a fragmented scan indistinguishable from a normal
    # one to every rule below. Non-fragments cost one flag test and pass through.
    fragment_count = 0
    if defragmenter.is_fragment(packet):
        result = defragmenter.process(packet)
        if result is ScapyDefragmenter.PENDING:
            return                        # partial datagram: nothing to match yet
        packet = result
        fragment_count = defragmenter.last_fragment_count
        if not packet.haslayer(IP):
            return

    src  = packet[IP].src
    dst  = packet[IP].dst
    plen = len(packet)

    # DDoS check runs on every IP packet
    detect_ddos(src, dst)

    # Cloud metadata (IMDS) trust-boundary abuse — any dst, TCP or UDP.
    detect_metadata_access(src, dst)

    # Byte-volume post-compromise detectors (protocol-agnostic)
    detect_data_exfiltration_net(src, dst, plen)   # internal -> external, mass upload
    detect_data_staging(src, dst, plen)            # internal -> internal aggregation

    if packet.haslayer(TCP):
        tcp   = packet[TCP]
        flags = int(tcp.flags)
        dport = tcp.dport
        sport = tcp.sport
        syn   = bool(flags & 0x02)
        ack   = bool(flags & 0x10)
        payload = bytes(tcp.payload)[:4096]

        # ── Pipeline rules: flag signatures, scan classification, brute-force
        #    rate split, Tier 1 payload signatures, Tier 2 behaviour, and
        #    correlation. Each returns fully-formed alerts, already published.
        published = PIPELINE.on_tcp_packet(
            src, dst, sport, dport, flags, payload=payload,
            # payload is truncated to 4096 for signature matching; the shell-shape
            # rule needs the TRUE length, so pass it separately.
            payload_len=len(tcp.payload),
            # Sequence number lets the TLS-handshake rule tell the connection's
            # first data segment from a reordered later one, whose mid-stream
            # bytes would otherwise read as cleartext.
            seq=int(getattr(tcp, "seq", 0)),
            # Acknowledgement number: lets the pipeline check that an exploit
            # payload's sender really holds the connection (anti-framing).
            ack_num=int(getattr(tcp, "ack", 0)),
            fragment_count=fragment_count,
            is_outbound=(is_internal(src) and not is_internal(dst)),
        )

        for alert in published:
            # A brute-force verdict marks the target "hot": a data-heavy session
            # there afterwards is the breach signal (track_hot_target_traffic).
            if alert["rule_id"].startswith("BRUTEFORCE_"):
                note_bruteforce_target(src, dst, dport)
            # A fragmented probe that still matched: say so explicitly, so the
            # evasion attempt is visible rather than silently normalised away.
            if fragment_count and alert.get("kill_chain_stage") == "reconnaissance":
                alert["details"]["reassembled_from_fragments"] = fragment_count
                alert["details"]["evasion_attempted"] = "IP fragmentation (nmap -f)"

        if syn and not ack:          # pure SYN — connection initiation / probe
            detect_syn_flood(src, dst)
            detect_distributed_scan(src, dst, dport)   # coordinated / botnet scan
            detect_slow_scan(src, dport)               # low-and-slow recon
            update_baseline(src)                        # adaptive per-host baseline
            now = time.time()
            handshake_tracker[(src, dst, dport)] = now
            _prune_handshakes(now)
        elif syn and ack:            # SYN-ACK — server accepted; handshake completes
            # The originating SYN was (client=dst, server=src, service port=sport).
            if handshake_tracker.pop((dst, src, sport), None) is not None:
                on_connection_established(initiator=dst, target=src, tport=sport)

        if ack:
            syn_tracker[src]["ack"] += 1

        # Watch data volume with any brute-forced ("hot") target → breach signal.
        track_hot_target_traffic(src, dst, sport, dport, plen)

    elif packet.haslayer(UDP):
        udp = packet[UDP]
        detect_udp_amplification(src, dst, udp.dport, len(packet))

        # DNS tunneling — inspect outbound queries (port 53) for covert exfil.
        if DNS is not None and packet.haslayer(DNS):
            dns = packet[DNS]
            if int(getattr(dns, "qr", 0)) == 0 and int(getattr(dns, "qdcount", 0)) > 0:
                try:
                    qd = dns.qd
                    qname = qd.qname.decode("utf-8", "ignore") if qd else ""
                    qtype = int(qd.qtype) if qd else 0
                    if qname:
                        detect_dns_tunneling(src, qname, qtype)
                except Exception:
                    pass

    # ICMP: currently just counted via DDoS tracker above
    # Extend here if you want ICMP-specific detection (ping flood, smurf, etc.)

# ─────────────────────────────────────────────
#  SNIFFER THREAD
# ─────────────────────────────────────────────
def list_interfaces() -> List[str]:
    """Names of capture interfaces scapy can see on this host (empty if no scapy)."""
    if not SCAPY_AVAILABLE:
        return []
    try:
        from scapy.arch import get_if_list
        return sorted(get_if_list())
    except Exception:
        return []


def resolve_interface() -> Optional[str]:
    """NETWORK_INTERFACE, or None to let scapy choose its default interface."""
    if not NETWORK_INTERFACE or NETWORK_INTERFACE.lower() == "auto":
        return None
    return NETWORK_INTERFACE


def _sniffer_worker():
    """Capture loop.

    Runs in short timeout slices instead of one blocking sniff() call so that
    /control/stop takes effect on an idle network too — stop_filter is only
    evaluated when a packet arrives, so on a quiet link a stop request would
    otherwise hang until the next packet.

    Any capture error (missing interface, no CAP_NET_RAW / no Npcap) is recorded
    in system_stats and flips `running` back to False. Previously the thread died
    on the exception while `running` stayed True, so the dashboard showed a live
    sensor capturing zero packets forever.
    """
    iface = resolve_interface()
    shown = iface or "(scapy default)"
    print(f"[SNIFFER] Capturing on interface: {shown}")
    system_stats["sniffer_error"] = None
    try:
        while not sniffer_stop_event.is_set():
            sniff(
                iface=iface,
                prn=process_packet,
                store=False,
                timeout=1,
                stop_filter=lambda _: sniffer_stop_event.is_set(),
            )
        print("[SNIFFER] Stopped.")
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        system_stats["sniffer_error"] = msg
        print(f"[SNIFFER][ERROR] Capture failed on '{shown}' -> {msg}")
        available = list_interfaces()
        if available:
            print(f"[SNIFFER][ERROR] Interfaces available here: {', '.join(available)}")
        print("[SNIFFER][ERROR] Set NIDS_IFACE to one of the above "
              "(or 'auto'), and run with root/Administrator privileges.")
    finally:
        # Whatever ended the loop, the sensor is no longer capturing. Keep the
        # reported state honest so the dashboard can't show a phantom "running".
        system_stats["running"] = False

# ─────────────────────────────────────────────
#  AUTH HELPERS
# ─────────────────────────────────────────────
bearer_scheme = HTTPBearer(auto_error=False)

# Password-guessing brake. See utils/auth_throttle.py for why it is two
# counters of different strength and never a lockout.
LOGIN_THROTTLE = LoginThrottle()

# Verified against when the username does not exist, so a miss costs the same
# PBKDF2 work as a wrong password (no timing oracle for valid usernames).
_DUMMY_PASSWORD_HASH = _hash_password(secrets.token_hex(16))


def _get_validated_session(token: str) -> Optional[dict]:
    """Return session dict if token exists and is not expired, else None."""
    db_purge_expired_sessions()
    row = db_get_session(token)
    if row is None:
        return None
    if datetime.fromisoformat(row["expires_at"]) < datetime.now():
        db_revoke_session(token)
        return None
    return dict(row)


# The dashboard's session lives in an HttpOnly cookie: script on the page -
# including script that should never have been there - cannot read it. API
# clients (curl, scripts, sensors' operators) keep using Authorization: Bearer.
SESSION_COOKIE = "nids_session"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def session_cookie_params(scheme: str) -> Dict:
    """Secure only over HTTPS: under NIDS_INSECURE_HTTP a Secure cookie is never
    stored, and login would loop back to the login screen without saying why."""
    return {"httponly": True, "samesite": "strict", "path": "/",
            "secure": scheme == "https", "max_age": TOKEN_EXPIRY_HOURS * 3600}


def _own_origin(request: Request) -> str:
    return f"{request.url.scheme}://{request.headers.get('host', '')}".lower()


def _same_origin_write(request: Request) -> bool:
    """CSRF check for cookie-authenticated writes. SameSite=Strict already stops
    other sites, but "site" ignores the port: another service on this IP (or a
    page it serves) is same-site and would ride the cookie. Origin is exact."""
    allowed = {_own_origin(request)} | {o.strip().lower() for o in ALLOWED_ORIGINS}
    origin = request.headers.get("origin")
    if origin:
        return origin.lower() in allowed
    referer = (request.headers.get("referer") or "").lower()
    return any(referer.startswith(o + "/") for o in allowed)


def request_token(request: Request,
                  credentials: Optional[HTTPAuthorizationCredentials]) -> Optional[str]:
    """The session token for this request, from the bearer header or, failing
    that, the session cookie. A cookie-carried write must pass the origin check
    (a bearer header is never attached cross-site by a browser on its own)."""
    if credentials is not None:
        return credentials.credentials
    token = request.cookies.get(SESSION_COOKIE)
    if token and request.method not in _SAFE_METHODS and not _same_origin_write(request):
        raise HTTPException(
            status_code=403,
            detail="Cross-origin request refused: a cookie session only accepts "
                   "changes from the dashboard's own page. Scripts should send "
                   "Authorization: Bearer <token> instead.")
    return token


def require_auth(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> dict:
    """
    Validates the session (bearer token, or the dashboard's cookie). Returns
    session dict with keys: username, role, expires_at
    Raises 401 if missing / invalid / expired, 403 on a cross-origin cookie write.
    """
    token = request_token(request, credentials)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    session = _get_validated_session(token)
    if session is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return session


def require_permission(permission: str):
    """
    Returns a FastAPI dependency that checks the session has a specific permission.
    Usage:  user = Depends(require_permission("delete_alerts"))
    """
    def _check(session: dict = Depends(require_auth)) -> dict:
        role = session.get("role", "viewer")
        if permission not in ROLES.get(role, frozenset()):
            raise HTTPException(
                status_code=403,
                detail=f"Role '{role}' does not have permission: {permission}",
            )
        return session
    return _check


def _key_file_mtime() -> Optional[int]:
    try:
        return SENSOR_KEYS_PATH.stat().st_mtime_ns
    except OSError:
        return None


def _shared_sensor_key() -> Optional[str]:
    """The operator's optional all-sensor key, from NIDS_SHARED_SENSOR_KEY.

    It used to be read from NIDS_SENSOR_KEY - the same variable a sensor reads
    as "my own key", ahead of the key file. Set on the server's machine, that
    made every local sensor run with the all-rights key without anyone choosing
    it. The two meanings now have two names."""
    shared = os.environ.get(sensor_keys.ENV_SHARED_KEY, "").strip()
    if shared and shared == sensor_keys.PUBLIC_DEFAULT_KEY:
        print(f"[SENSORS][WARN] {sensor_keys.ENV_SHARED_KEY} is set to the key "
              "published in this repository. It is refused.")
        return None
    return shared or None


def load_sensor_keys() -> None:
    """Fill _SENSOR_KEYS: the generated per-sensor keys, plus the operator's
    own NIDS_SHARED_SENSOR_KEY if they set one (never the published default)."""
    global _SENSOR_KEYS, _SENSOR_KEYS_MTIME
    created = not SENSOR_KEYS_PATH.exists()
    keys: Dict[str, str] = {}
    try:
        keys.update(sensor_keys.load_or_create(SENSOR_KEYS_PATH))
    except (OSError, ValueError) as e:
        print(f"[SENSORS][ERROR] Cannot read/create {SENSOR_KEYS_PATH}: {e}. "
              f"Sensors will be refused until this is fixed.")
    if created and keys:
        print(f"[SENSORS] Created {SENSOR_KEYS_PATH} with one key per sensor "
              f"({', '.join(keys)}). Sensors on this machine use it "
              f"automatically. For a sensor on another machine, set "
              f"NIDS_SENSOR_KEY there to:  python -m utils.sensor_keys show <name>")
    if os.environ.get(sensor_keys.ENV_KEY, "").strip():
        print(f"[SENSORS][WARN] {sensor_keys.ENV_KEY} is set on the server. It is a "
              f"SENSOR's own key and the server does not accept it - and every "
              f"sensor started from this environment will send it instead of its "
              f"own key from {SENSOR_KEYS_PATH.name}. Unset it here. For one key "
              f"with every sensor's rights, set {sensor_keys.ENV_SHARED_KEY}.")
    shared = _shared_sensor_key()
    if shared:
        keys[SHARED_SENSOR] = shared
        print(f"[SENSORS] Accepting {sensor_keys.ENV_SHARED_KEY} as a shared key "
              "for every sensor's alert types. It cannot vouch for SSH logins - "
              "only the host sensor's own key can. Per-sensor keys are narrower.")
    with _SENSOR_KEYS_LOCK:
        _SENSOR_KEYS = keys
        _SENSOR_KEYS_MTIME = _key_file_mtime()


def _reload_sensor_keys_if_changed() -> None:
    """Pick up `python -m utils.sensor_keys rotate <name>` without a restart.
    One stat() per sensor request; the file is re-read only when it changed."""
    global _SENSOR_KEYS, _SENSOR_KEYS_MTIME
    mtime = _key_file_mtime()
    if mtime is None or mtime == _SENSOR_KEYS_MTIME:
        return
    with _SENSOR_KEYS_LOCK:
        if mtime == _SENSOR_KEYS_MTIME:
            return
        try:
            with open(SENSOR_KEYS_PATH, encoding="utf-8") as fh:
                on_disk = (json.load(fh) or {}).get("sensors") or {}
        except (OSError, ValueError) as e:
            print(f"[SENSORS][WARN] {SENSOR_KEYS_PATH} changed but cannot be read "
                  f"({e}); keeping the keys already loaded.")
            return
        keys = {n: k for n, k in on_disk.items()
                if n in sensor_keys.SENSOR_SCOPES and k}
        if SHARED_SENSOR in _SENSOR_KEYS:
            keys[SHARED_SENSOR] = _SENSOR_KEYS[SHARED_SENSOR]
        _SENSOR_KEYS = keys
        _SENSOR_KEYS_MTIME = mtime
    print(f"[SENSORS] Reloaded sensor keys from {SENSOR_KEYS_PATH.name} "
          f"(rotated key in effect).")


def sensor_scope(sensor: str) -> frozenset:
    if sensor == SHARED_SENSOR:
        return frozenset().union(*sensor_keys.SENSOR_SCOPES.values())
    return sensor_keys.SENSOR_SCOPES.get(sensor, frozenset())


def sensor_may_vouch_for_logins(sensor: str) -> bool:
    # The shared key is deliberately NOT a session authority: vouching for a
    # login silences shell detection for that pair, so only the one sensor
    # that reads auth.log may do it, with its own key.
    return sensor in sensor_keys.SESSION_AUTHORITIES


def require_sensor(request: Request) -> str:
    """
    POST /alert only. Returns WHICH sensor is calling, so the endpoint can hold
    it to that sensor's scope. Intentionally does NOT accept user tokens, to
    keep sensor access completely separate from human access.
    """
    _reload_sensor_keys_if_changed()
    name = sensor_keys.identify(request.headers.get("X-Sensor-Key", ""), _SENSOR_KEYS)
    if name:
        return name
    raise HTTPException(
        status_code=401,
        detail="Valid X-Sensor-Key header required.",
    )


# ─────────────────────────────────────────────
#  FASTAPI APPLICATION
# ─────────────────────────────────────────────
app = FastAPI(
    title="NIDS API",
    description="Real-Time Network Intrusion Detection System — Rule-Based Engine",
    version="3.0.0",
)

# Headers every response carries. No HSTS, deliberately: with the self-signed
# certificate it would make browsers refuse the one-time click-through, and the
# operator could not reach the dashboard at all.
_BASE_HEADERS = {
    "X-Content-Type-Options": "nosniff",   # a JSON alert is never run as HTML/JS
    "Referrer-Policy":        "no-referrer",
    "X-Frame-Options":        "DENY",      # no clickjacking "Clear Alerts"
}


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    response = await call_next(request)
    for k, v in _BASE_HEADERS.items():
        response.headers.setdefault(k, v)
    if not request.url.path.startswith("/static/"):
        # Alerts, users and the audit log are not for the browser's disk cache.
        response.headers.setdefault("Cache-Control", "no-store")
    return response


# Vendored front-end code (Chart.js). Served from here so the dashboard runs no
# script from another host. StaticFiles refuses paths that leave the directory.
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False),
          name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoginRequest(BaseModel):
    username: str
    password: str

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str = "viewer"

class UpdateRoleRequest(BaseModel):
    role: str

# ── Sensor intake limits ──────────────────────
# A sensor's payload is a claim, and the shared key means a claim can come from
# anyone who has read this repository. Every field is therefore checked for shape
# here, once, before it reaches the store or the browser. The limits are sized
# so that every payload the bundled sensors send passes unchanged.
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
SENSOR_MESSAGE_MAX = 1000        # longer messages are truncated, not rejected
SENSOR_PROTO_MAX = 16
SENSOR_DETAILS_MAX_BYTES = 16_384


def _address_or_hostname(value: str) -> str:
    """An IP address, or a plain hostname (the host sensor's fallback actor)."""
    v = (value or "").strip()
    try:
        return str(ipaddress.ip_address(v))
    except ValueError:
        pass
    if _HOSTNAME_RE.match(v):
        return v
    raise ValueError("must be an IP address or a hostname")


class ExternalAlert(BaseModel):
    src: str
    dst: Optional[str] = None
    proto: Optional[str] = "unknown"
    message: Optional[str] = "Suspicious activity"
    severity: Optional[str] = "high"
    alert_type: Optional[str] = "ML Anomaly"
    details: Optional[Dict] = {}

    @field_validator("src")
    @classmethod
    def _v_src(cls, v):
        return _address_or_hostname(v)

    @field_validator("dst")
    @classmethod
    def _v_dst(cls, v):
        return None if v in (None, "") else _address_or_hostname(v)

    @field_validator("severity")
    @classmethod
    def _v_severity(cls, v):
        # Free-text severity was rendered into the dashboard as markup. Accept
        # any casing (a sensor sending HIGH is right, just loud), nothing else.
        sev = (v or "high").strip().lower()
        if sev not in SEVERITY_ORDER:
            raise ValueError(f"must be one of {sorted(SEVERITY_ORDER)}")
        return sev

    @field_validator("alert_type")
    @classmethod
    def _v_alert_type(cls, v):
        t = (v or "ML Anomaly").strip()
        if t not in SENSOR_ALERT_TYPES:
            raise ValueError("unknown alert_type; see detection.rules.SENSOR_ALERT_TYPES")
        return t

    @field_validator("proto")
    @classmethod
    def _v_proto(cls, v):
        return (v or "unknown")[:SENSOR_PROTO_MAX]

    @field_validator("message")
    @classmethod
    def _v_message(cls, v):
        return (v or "Suspicious activity")[:SENSOR_MESSAGE_MAX]

    @field_validator("details")
    @classmethod
    def _v_details(cls, v):
        v = v or {}
        if len(json.dumps(v, default=str)) > SENSOR_DETAILS_MAX_BYTES:
            raise ValueError(f"details larger than {SENSOR_DETAILS_MAX_BYTES} bytes")
        return v


# ── Auth Endpoints ────────────────────────────

def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "?"


@app.post("/auth/login", tags=["Auth"])
def login(payload: LoginRequest, request: Request, response: Response):
    """Exchange username + password for a session: an HttpOnly cookie for the
    dashboard, and the same token in the body for API clients."""
    ip = _client_ip(request)
    # Throttle BEFORE checking the password. Checked after, a throttled
    # attacker who guesses right would still get in - the throttle would only
    # be slowing down the wrong answers.
    wait = LOGIN_THROTTLE.retry_after(ip, payload.username)
    if wait > 0:
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed logins. Try again in {math.ceil(wait)}s.",
            headers={"Retry-After": str(math.ceil(wait))},
        )

    user = db_get_user(payload.username)
    # A missing user still pays for one PBKDF2 verification. Returning early
    # made unknown names answer ~10x faster, which lists the real accounts.
    stored = user["password"] if user is not None else _DUMMY_PASSWORD_HASH
    if not _verify_password(payload.password, stored) or user is None:
        LOGIN_THROTTLE.failure(ip, payload.username)
        audit(payload.username[:64], "login_failure", payload.username[:64], ip=ip)
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    LOGIN_THROTTLE.success(ip, payload.username)

    # Transparently upgrade legacy unsalted-SHA256 hashes to PBKDF2 on login.
    if _is_legacy_hash(user["password"]):
        with get_db() as conn:
            conn.execute("UPDATE users SET password = ? WHERE username = ?",
                         (_hash_password(payload.password), payload.username))
        print(f"[AUTH] Upgraded password hash for {payload.username} to PBKDF2.")

    token = db_create_session(payload.username, user["role"])
    response.set_cookie(SESSION_COOKIE, token, **session_cookie_params(request.url.scheme))
    audit(payload.username, "login", payload.username, ip=ip)
    print(f"[AUTH] Login: {payload.username} (role={user['role']})")
    return {
        "token":      token,
        "username":   payload.username,
        "role":       user["role"],
        "expires_in": TOKEN_EXPIRY_HOURS * 3600,
    }


@app.post("/auth/logout", tags=["Auth"])
def logout(
    request: Request,
    response: Response,
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    session: dict = Depends(require_auth),
):
    db_revoke_session(request_token(request, credentials))
    p = session_cookie_params(request.url.scheme)
    response.delete_cookie(SESSION_COOKIE, path=p["path"], secure=p["secure"],
                           httponly=True, samesite="strict")
    audit(session["username"], "logout", session["username"])
    print(f"[AUTH] Logout: {session['username']}")
    return {"status": "logged out"}


@app.get("/auth/session", tags=["Auth"])
def current_session(session: dict = Depends(require_auth)):
    """Who this session belongs to. The dashboard cannot read its own cookie,
    so after a reload it asks here instead of keeping a copy in web storage."""
    return {"username": session["username"], "role": session["role"],
            "expires_at": session["expires_at"]}


@app.post("/auth/change-password", tags=["Auth"])
def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    session: dict = Depends(require_auth),
):
    """Any logged-in user can change their own password.

    Every OTHER session of this user is ended. Changing a password is what a
    person does when they think it leaked; a stolen token that outlives the
    change makes the change pointless. The caller's own session is kept so the
    dashboard does not throw them out mid-action.
    """
    user = db_get_user(session["username"])
    if not _verify_password(payload.current_password, user["password"]):
        audit(session["username"], "password_change_failed", session["username"],
              ip=_client_ip(request))
        raise HTTPException(status_code=401, detail="Current password is incorrect.")
    if len(payload.new_password) < 8:
        raise HTTPException(status_code=400, detail="New password must be at least 8 characters.")
    with get_db() as conn:
        conn.execute(
            "UPDATE users SET password = ? WHERE username = ?",
            (_hash_password(payload.new_password), session["username"]),
        )
    ended = db_revoke_other_sessions(session["username"],
                                     request_token(request, credentials))
    audit(session["username"], "password_change", session["username"],
          f"{ended} other session(s) ended", ip=_client_ip(request))
    print(f"[AUTH] Password changed: {session['username']} "
          f"({ended} other session(s) ended)")
    return {"status": "ok", "other_sessions_ended": ended}


# ── User Management (admin only) ──────────────

@app.get("/users", tags=["User Management"])
def list_users(session: dict = Depends(require_permission("manage_users"))):
    """List all users. Admin only."""
    return db_list_users()


@app.post("/users", tags=["User Management"])
def create_user(
    payload: CreateUserRequest,
    session: dict = Depends(require_permission("manage_users")),
):
    """Create a new user. Admin only."""
    if payload.role not in ROLES:
        raise HTTPException(400, f"Invalid role. Must be one of: {list(ROLES.keys())}")
    if len(payload.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    if db_get_user(payload.username):
        raise HTTPException(409, f"Username '{payload.username}' already exists.")

    with get_db() as conn:
        conn.execute(
            "INSERT INTO users (username, password, role, created_at) VALUES (?,?,?,?)",
            (payload.username, _hash_password(payload.password),
             payload.role, datetime.now().isoformat()),
        )
    audit(session["username"], "user_create", payload.username, f"role={payload.role}")
    print(f"[AUTH] User created: {payload.username} (role={payload.role}) by {session['username']}")
    return {"status": "ok", "username": payload.username, "role": payload.role}


@app.delete("/users/{username}", tags=["User Management"])
def delete_user(
    username: str,
    session: dict = Depends(require_permission("manage_users")),
):
    """Delete a user. Admin only. Cannot delete yourself."""
    if username == session["username"]:
        raise HTTPException(400, "Cannot delete your own account.")
    if not db_get_user(username):
        raise HTTPException(404, f"User '{username}' not found.")
    with get_db() as conn:
        conn.execute("DELETE FROM users WHERE username = ?", (username,))
        conn.execute("DELETE FROM sessions WHERE username = ?", (username,))
    audit(session["username"], "user_delete", username)
    print(f"[AUTH] User deleted: {username} by {session['username']}")
    return {"status": "ok"}


@app.patch("/users/{username}/role", tags=["User Management"])
def update_role(
    username: str,
    payload: UpdateRoleRequest,
    session: dict = Depends(require_permission("manage_users")),
):
    """Change a user's role. Admin only."""
    if payload.role not in ROLES:
        raise HTTPException(400, f"Invalid role. Must be one of: {list(ROLES.keys())}")
    if not db_get_user(username):
        raise HTTPException(404, f"User '{username}' not found.")
    with get_db() as conn:
        conn.execute(
            "UPDATE users SET role = ? WHERE username = ?",
            (payload.role, username),
        )
        # Revoke existing sessions — force re-login with new role
        conn.execute("DELETE FROM sessions WHERE username = ?", (username,))
    audit(session["username"], "role_change", username, f"role={payload.role}")
    print(f"[AUTH] Role updated: {username} -> {payload.role} by {session['username']}")
    return {"status": "ok", "username": username, "role": payload.role}


@app.get("/audit", tags=["User Management"])
def get_audit_log(
    limit: int = Query(100, ge=1, le=1000),
    session: dict = Depends(require_permission("view_audit")),
):
    """Privileged actions, newest first: logins (and failures), user and role
    changes, suppressions, Clear Alerts, sniffer start/stop. Admin only."""
    return {"entries": db_audit_entries(limit)}


# ── System Endpoints ──────────────────────────

@app.get("/health", tags=["System"])
def health(request: Request):
    # Public — no auth required
    return {
        "status":    "ok",
        "scapy":     SCAPY_AVAILABLE,
        "tls":       request.url.scheme == "https",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.get("/status", tags=["System"])
def status(session: dict = Depends(require_auth)):
    uptime = None
    if system_stats["start_time"]:
        uptime = round(time.time() - system_stats["start_time"], 1)
    return {
        "running":          system_stats["running"],
        "packets_captured": system_stats["packets_captured"],
        "alerts_generated": system_stats["alerts_generated"],
        "alerts_stored":    len(PIPELINE.alerts),
        # Records vs represented: deduplication means one record can stand for
        # hundreds of identical events. Showing only the record count would
        # under-report the attack.
        "alerts_represented": PIPELINE.alerts.total_alerts_represented,
        "incidents":        PIPELINE.correlator.incident_count(),
        "graph":            GRAPH.stats(),
        "uptime_seconds":   uptime,
        "interface":        NETWORK_INTERFACE or "auto",
        "sniffer_error":    system_stats["sniffer_error"],
        "state_tables":      state_table_sizes(),
        "packet_errors":    system_stats["packet_errors"],
        "last_packet_error": system_stats["last_packet_error"],
        "available_interfaces": list_interfaces(),
        "fragments_reassembled": defragmenter.core.stats["datagrams_reassembled"],
        "user":             session["username"],
        "role":             session["role"],
    }


# ── Model Endpoint ────────────────────────────

def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError, OSError):
        return None


def _model_row(name: str, meta: dict, active: bool) -> dict:
    """Flatten a CIC-IDS trainer's metadata into a comparison-table row."""
    m = meta.get("metrics", {})
    return {
        "name":              name,
        "active":            active,
        "accuracy":          m.get("accuracy"),
        "macro_f1":          m.get("macro_f1"),
        "balanced_accuracy": m.get("balanced_accuracy"),
        "detect":            m.get("binary_recall"),   # any-attack recall
        "fpr":               m.get("binary_fpr"),
        "n_features":        meta.get("n_features") or len(
                                 meta.get("numeric_features", [])) + len(
                                 meta.get("categorical_features", [])),
    }


@app.get("/model/info", tags=["System"])
def model_info(session: dict = Depends(require_auth)):
    """Serve the ML models' honestly-evaluated CIC-IDS2017 metrics for the UI.

    Reports both retrained models: Model B (live schema, 13 packet-derivable
    features) which the live sensor actually serves, and Model A (full 78 flow
    features) as the stronger reference. Metadata is written by
    train_cicids_live.py / train_cicids_flow.py.
    """
    live = _read_json(Path("models/cicids_live_meta.json"))   # Model B (served)
    flow = _read_json(Path("models/cicids_flow_meta.json"))   # Model A (reference)

    if live is None and flow is None:
        raise HTTPException(
            status_code=404,
            detail="Model metadata not found. Run: python train_cicids_live.py "
                   "and python train_cicids_flow.py",
        )

    models = []
    if live is not None:
        models.append(_model_row(
            "HistGradientBoosting · live schema (13 feat)", live, active=True))
    if flow is not None:
        models.append(_model_row(
            "HistGradientBoosting · full flow (78 feat)", flow, active=False))

    active_meta = live or flow
    return {
        "models":             models,
        "feature_importance": active_meta.get("feature_importance", []),
        "classes":            active_meta.get("classes", []),
        "trained_on":         "CIC-IDS2017",
        "evaluated_on":       "CIC-IDS2017 hold-out (25%)",
        "test_samples":       active_meta.get("test_samples"),
    }


# ── Alert Endpoints ───────────────────────────

@app.get("/alerts", tags=["Alerts"])
def get_alerts(
    limit:      int = Query(50, ge=1, le=MAX_ALERTS_STORED),
    severity:   Optional[str] = Query(None),
    alert_type: Optional[str] = Query(None),
    rule_id:    Optional[str] = Query(None),
    triage:    Optional[str] = Query(None, description="new | confirmed | false_positive | resolved"),
    session: dict = Depends(require_permission("view_alerts")),
):
    """Alert records. Each carries `count`: repeated identical alerts are
    collapsed into one record rather than stored individually.
    `triage=new` is the review queue."""
    if triage and triage not in SETTABLE_STATUSES:
        raise HTTPException(400, f"triage must be one of {sorted(SETTABLE_STATUSES)}")
    result = PIPELINE.alerts.list(severity=severity, rule_id=rule_id, triage=triage)
    if alert_type:
        result = [a for a in result if a["type"].lower() == alert_type.lower()]
    return result[-limit:]


@app.get("/alerts/history", tags=["Alerts"])
def alert_history(
    status:   str = Query("all", description="new | confirmed | false_positive | resolved | all"),
    severity: Optional[List[str]] = Query(None, description="repeatable"),
    since:    Optional[float] = Query(None, description="epoch seconds, by last seen"),
    ip:       Optional[str] = Query(None, max_length=45, description="source or destination"),
    rule_id:  Optional[str] = Query(None, max_length=64),
    q:        Optional[str] = Query(None, max_length=200, description="text in the message"),
    sort:     str = Query("newest", description="newest | worst"),
    offset:   int = Query(0, ge=0),
    limit:    int = Query(100, ge=1, le=200),
    session: dict = Depends(require_permission("view_alerts")),
):
    """Every recorded alert, from the database rather than the live store.

    The live store drops MEDIUM after 24 h and LOW after 6 h; the database
    keeps the last ALERT_RETENTION alerts of every severity. This is what the
    dashboard's History view pages through."""
    if status not in SETTABLE_STATUSES | {"new", "all"}:
        raise HTTPException(400, "status must be one of "
                                 f"{sorted(SETTABLE_STATUSES | {'new', 'all'})}")
    sevs = [s.lower() for s in (severity or [])]
    bad = [s for s in sevs if s not in HISTORY_SEVERITIES]
    if bad:
        raise HTTPException(400, f"severity must be among {list(HISTORY_SEVERITIES)}")
    if sort not in ("newest", "worst"):
        raise HTTPException(400, "sort must be 'newest' or 'worst'")
    flush_repeat_writes()       # deferred repeat counts, so History is exact
    total, rows = db_query_alert_history(status=status, severities=sevs or None,
                                         since=since, ip=ip or None,
                                         rule_id=rule_id or None, q=q or None,
                                         sort=sort, offset=offset, limit=limit)
    return {"total": total, "offset": offset, "limit": limit, "rows": rows}


@app.get("/alerts/summary", tags=["Alerts"])
def alerts_summary(session: dict = Depends(require_permission("view_alerts"))):
    """Counts over every stored record — what the stat cards show.

    Computed here rather than in the browser because the dashboard only ever
    holds the latest 200 records, and counting those under-reported anything
    older than the most recent scan.
    """
    summary = PIPELINE.alerts.summary()
    inc = PIPELINE.correlator.snapshot_stats()
    open_incident_sources = sorted({i["source"] for i in
                                    PIPELINE.correlator.incidents(limit=500)
                                    if i.get("open")})
    summary.update({
        "incidents_total":  inc["incidents_total"],
        "incidents_open":   inc["incidents_open"],
        "active_intrusions": inc["active_intrusions"],
        "open_incident_sources": open_incident_sources,
        "suppressions":     len(PIPELINE.suppressions),
    })
    return summary


class TriageRequest(BaseModel):
    ids: List[int]
    status: str
    note: str = ""
    # Also suppress future alerts of these rules from these sources. Admin only.
    suppress: bool = False


@app.post("/alerts/triage", tags=["Alerts"])
def triage_alerts(req: TriageRequest,
                  session: dict = Depends(require_permission("triage_alerts"))):
    """Record a verdict on one or more alerts, taking them out of (or putting
    them back into) the review queue."""
    if req.status not in SETTABLE_STATUSES:
        raise HTTPException(400, f"status must be one of {sorted(SETTABLE_STATUSES)}")
    if not req.ids or len(req.ids) > 1000:
        raise HTTPException(400, "ids must hold 1-1000 alert ids")
    note = req.note.strip()[:500]
    if req.suppress:
        if req.status != "false_positive":
            raise HTTPException(400, "only a false positive can be suppressed")
        if "manage_suppressions" not in ROLES.get(session["role"], frozenset()):
            raise HTTPException(403, "suppressing a rule requires an admin")

    updated = PIPELINE.alerts.set_triage(req.ids, req.status, session["username"], note)
    try:
        db_update_triage(updated)
    except Exception as e:
        safe_print(f"[DB][WARN] Could not persist triage: {e}")

    # Ids the live store no longer holds (History shows the whole database):
    # judge them on disk, and report any that exist nowhere.
    missing = sorted(set(req.ids) - {r["id"] for r in updated})
    db_rows: List[Dict] = []
    if missing:
        try:
            db_rows = db_set_triage(missing, req.status, session["username"],
                                    time.time(), note)
        except Exception as e:
            safe_print(f"[DB][WARN] Could not persist triage: {e}")
    not_found = sorted(set(missing) - {r["id"] for r in db_rows})
    judged = updated + db_rows

    created = []
    if req.suppress:
        pairs = {(r.get("rule_id") or r.get("type"), r.get("src")) for r in judged}
        for rule_id, src in sorted(p for p in pairs if p[0] and p[1]):
            rule = resolve_rule(rule_id, None)
            if rule is not None and rule.tier == "correlation":
                continue   # derived alerts are not suppressible; see pipeline.publish
            created.append(_add_suppression(rule_id, src, session["username"], note))

    print(f"[TRIAGE] {session['username']} marked {len(judged)} alert(s) "
          f"{req.status}" + (f", added {len(created)} suppression(s)" if created else ""))
    return {"updated": len(judged), "ids": [r["id"] for r in judged],
            "not_found": not_found, "suppressions_created": created}


@app.get("/alerts/{alert_id}/context", tags=["Alerts"])
def alert_context(alert_id: int,
                  session: dict = Depends(require_permission("view_alerts"))):
    """Evidence for deciding true vs false positive, gathered in one place.

    The sensor cannot make that call itself. What it can do is put in front of
    the analyst what it knows: how this rule from this source was judged
    before, whether the source is one of ours, whether it is part of an open
    incident, and how long the sensor has known it.
    """
    rec = PIPELINE.alerts.get(alert_id)
    if rec is None:
        raise HTTPException(404, f"Alert {alert_id} is no longer in the live store.")
    src = rec.get("src")
    rule_id = rec.get("rule_id") or rec.get("type")
    profile = PIPELINE.profiles.snapshot(src, top_peers=0) if src else None
    suppression = next((s for s in PIPELINE.suppressions.list()
                        if s["rule_id"] == rule_id and s["src"] == src), None)
    return {
        "alert_id":   alert_id,
        "rule_id":    rule_id,
        "src":        src,
        "verdicts":   PIPELINE.alerts.verdicts_for(rule_id, src),
        "src_internal":  bool(src) and is_internal(src),
        "src_known_host": bool(src) and src in KNOWN_HOSTS,
        "src_authorized_scanner": bool(src) and src in PIPELINE.cfg.authorized_scanners,
        "src_profile": ({"state": profile["state"],
                         "age_seconds": profile["age_seconds"],
                         "connections": profile["connections"],
                         "known_peers": profile["known_peers"]}
                        if profile else None),
        "open_incident": (PIPELINE.correlator.open_incident_for(src) if src else None),
        "suppression": suppression,
    }


# ── Suppressions ──────────────────────────────

class SuppressionRequest(BaseModel):
    rule_id: str
    src: str
    note: str = ""


def _add_suppression(rule_id: str, src: str, by: str, note: str) -> dict:
    rec = PIPELINE.suppressions.add(rule_id, src, by, note)
    try:
        db_insert_suppression(rec)
    except Exception as e:
        safe_print(f"[DB][WARN] Could not persist suppression: {e}")
    # A suppression is a deliberate blind spot - exactly what a stolen admin
    # token would create first - so every one is on the record.
    audit(by, "suppression_add", f"{rule_id} from {src}", note)
    print(f"[TRIAGE] {by} suppressed {rule_id} from {src}")
    return rec


@app.get("/suppressions", tags=["Alerts"])
def list_suppressions(session: dict = Depends(require_permission("view_alerts"))):
    """Every (rule, source) pair an admin has declared noise. Visible to all
    roles: a silenced detection must never be invisible."""
    return {"suppressions": PIPELINE.suppressions.list()}


@app.post("/suppressions", tags=["Alerts"])
def create_suppression(req: SuppressionRequest,
                       session: dict = Depends(require_permission("manage_suppressions"))):
    rule = resolve_rule(req.rule_id, None)
    if rule is not None and rule.tier == "correlation":
        raise HTTPException(400, "correlation alerts are derived; suppress a member rule")
    return _add_suppression(req.rule_id.strip()[:80], req.src.strip()[:64],
                            session["username"], req.note.strip()[:500])


@app.delete("/suppressions/{suppression_id}", tags=["Alerts"])
def delete_suppression(suppression_id: int,
                       session: dict = Depends(require_permission("manage_suppressions"))):
    rec = PIPELINE.suppressions.remove(suppression_id)
    if rec is None:
        raise HTTPException(404, f"No suppression #{suppression_id}")
    db_delete_suppression(suppression_id)
    audit(session["username"], "suppression_remove",
          f"{rec['rule_id']} from {rec['src']}", f"#{suppression_id}")
    print(f"[TRIAGE] {session['username']} removed suppression #{suppression_id} "
          f"({rec['rule_id']} from {rec['src']})")
    return {"removed": rec}


@app.get("/response/playbook", tags=["System"])
def get_response_playbook(session: dict = Depends(require_auth)):
    """Per-rule containment + verification steps and MITRE ATT&CK mitigations.
    Static for the running build; the dashboard fetches it once."""
    return response_playbook()


@app.get("/alerts/retention", tags=["Alerts"])
def alert_retention(session: dict = Depends(require_permission("view_alerts"))):
    """Retention policy, current occupancy, and the audit log of what was
    evicted or collapsed — so nothing disappears without a trace."""
    return {
        "policy": {
            "ttl_by_severity": {
                k: ("indefinite" if v is None else int(v))
                for k, v in PIPELINE.alerts.ttl.items()
            },
            "capacity":              PIPELINE.alerts.capacity,
            "dedup_window_seconds":  PIPELINE.alerts.dedup_window_sec,
            "dedup_key": "rule_id + src + dst + dst_port + severity",
            "eviction_order": ("lowest severity first, oldest first within a "
                               "severity; CRITICAL/HIGH are evicted last and "
                               "only under capacity pressure"),
        },
        "stats": PIPELINE.alerts.snapshot_stats(),
        "log":   list(reversed(PIPELINE.alerts.eviction_log[-200:])),
    }


@app.get("/graph/entity/{entity}", tags=["Alerts"])
def graph_entity(
    entity: str,
    hops: int = Query(2, ge=1, le=10),
    include_alerts: bool = Query(True),
    session: dict = Depends(require_permission("view_alerts")),
):
    """Entity-graph correlation query: the N-hop neighbourhood of one IP inside
    the graph window, the cross-entity chains it currently matches, and (by
    default) the full alerts involved. hops is capped by NIDS_GRAPH_MAX_HOPS."""
    try:
        result = GRAPH.query(entity, hops)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if include_alerts:
        ids = result["alert_ids"]
        live = {i: PIPELINE.alerts.get(i) for i in ids}
        missing = [i for i, a in live.items() if a is None]
        found = {a["id"]: a for a in db_get_alerts(missing)} if missing else {}
        result["alerts"] = [live.get(i) or found[i] for i in ids
                            if live.get(i) or i in found]
    return result


@app.get("/graph/stats", tags=["Alerts"])
def graph_stats(session: dict = Depends(require_permission("view_alerts"))):
    return GRAPH.stats()


@app.get("/incidents", tags=["Alerts"])
def get_incidents(
    limit: int = Query(50, ge=1, le=500),
    session: dict = Depends(require_permission("view_alerts")),
):
    """Correlated incidents: alerts from one source that advanced forward
    through the kill chain inside the correlation window.

    Grouping key is source IP and only source IP. See
    docs/CORRELATION_DIAGNOSIS.md for what this replaced and why.
    """
    return {
        "incidents": PIPELINE.correlator.incidents(limit=limit),
        "stats":     PIPELINE.correlator.snapshot_stats(),
        # Full stage catalogue, so the UI can draw the whole chain, reached or not.
        "chain": [{"stage": s, "label": STAGE_LABELS[s]} for s in KILL_CHAIN_ORDER],
        "grouping": {
            "key":            "source IP",
            "window_seconds": CORRELATION_WINDOW_SEC,
            "promotion_rule": ("two or more events from one source whose "
                               "kill-chain stages advance forward in time; "
                               "repeated activity at one stage never promotes"),
            "severity_rule":  ("worst member alert, escalated to critical at "
                               "three or more kill-chain stages"),
        },
    }


@app.get("/rules/coverage", tags=["System"])
def rules_coverage(session: dict = Depends(require_auth)):
    """What this sensor can and cannot detect, by tier.

    Deliberately separates the five specific exploit signatures (Tier 1) from
    the behavioural rules that generalise beyond them (Tier 2), and states the
    network-only scope limit, so the numbers cannot be read as broader coverage
    than exists.
    """
    return coverage_report()


@app.get("/hosts/profiles", tags=["System"])
def host_profiles(
    limit: int = Query(100, ge=1, le=1000),
    session: dict = Depends(require_permission("view_alerts")),
):
    """What the sensor has learned about each host on the monitored segment.

    This is observed behaviour, not declared inventory (that is assets.json).
    It raises no alerts by itself - it is the memory the novelty rules compare
    against, exposed here so an operator can see what the baseline actually
    contains before trusting a rule built on it.

    `state` is the honest part. A host in `learning` has not been watched long
    enough for "this peer is new" to mean anything beyond "the sensor started
    recently", and every answer derived from it is marked degraded.
    """
    stats = PIPELINE.profiles.stats()
    return {
        "hosts": PIPELINE.profiles.summary(limit=limit),
        "stats": stats,
        "warm_up": {
            "min_observations": HOST_PROFILE_MIN_OBS,
            "min_age_seconds":  HOST_PROFILE_MIN_AGE,
            "rule": ("both gates must pass: a chatty host clears the count in "
                     "a minute having seen one burst, and a quiet host ages "
                     "into the window having learned almost nothing"),
        },
        "accounting_period_seconds": HOST_PROFILE_PERIOD,
        "scope": ("internal addresses only (RFC1918 / configured prefixes); "
                  "external peers are recorded as peers, not profiled"),
        "persistence": {"path": str(HOST_PROFILE_PATH),
                        "save_interval_seconds": HOST_PROFILE_SAVE_SEC},
    }


@app.get("/hosts/profiles/{ip}", tags=["System"])
def host_profile_detail(
    ip: str,
    session: dict = Depends(require_permission("view_alerts")),
):
    """One host's learned profile: peers, ports, volume, active-hour histogram.

    `evicted` is not incidental. Once peers have been dropped under the LRU cap
    the store can no longer assert "first contact ever" for this host, and it
    says so rather than quietly guessing.
    """
    snap = PIPELINE.profiles.snapshot(ip)
    if snap is None:
        raise HTTPException(status_code=404,
                            detail=f"No profile for {ip}. Either it is outside "
                                   f"the monitored prefixes or it has not been "
                                   f"seen since the last restart.")
    return snap


@app.delete("/alerts", tags=["Alerts"])
def clear_alerts(session: dict = Depends(require_permission("delete_alerts"))):
    """Admin only. Clears alerts and incidents from memory AND the durable store.
    Learned host profiles and confirmed-login state are kept."""
    with alerts_lock:
        count = len(PIPELINE.alerts)
        system_stats["alerts_generated"] = 0
    PIPELINE.clear_alerts()     # alerts + incidents only; learned baselines stay
    db_clear_alerts()
    GRAPH.clear()               # built from those alerts, so it goes with them
    with pc_lock:
        _recent_pc_alerts.clear()
    with _alert_id_lock:
        _alert_id_counter[0] = 0
    with _repeat_lock:                   # ids restart; old throttle state is meaningless
        _repeat_written_at.clear()
        _repeat_pending.clear()
    audit(session["username"], "alerts_clear", "", f"{count} record(s)")
    print(f"[NIDS] {session['username']} cleared {count} alert records "
          f"(memory + disk) and reset correlation state.")
    return {"status": "ok", "cleared": count}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_dashboard():
    # Public — HTML must load before login can happen
    dashboard = Path("nids_dashboard.html")
    if not dashboard.exists():
        return HTMLResponse(
            content="""
            <html><body style='font-family:monospace;background:#0c1118;color:#64748b;padding:40px'>
            <h2 style='color:#ef4444'>Dashboard Not Found</h2>
            <p>Place <code>nids_dashboard.html</code> next to <code>main.py</code></p>
            </body></html>
            """,
            status_code=404,
        )
    html = dashboard.read_text(encoding="utf-8")
    return HTMLResponse(content=html,
                        headers={"Content-Security-Policy": dashboard_csp(html)})


_INLINE_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.S)


def dashboard_csp(html: str) -> str:
    """CSP for the dashboard. Its inline script is allowed by SHA-256, computed
    from the file being served, so editing the dashboard never needs a policy
    update - and a script that is not byte-for-byte ours (an injection) has a
    different hash and does not run. Inline event handlers are not allowed at
    all; the page binds its buttons from script.

    style-src keeps 'unsafe-inline' (40 style="" attributes). Injected CSS can
    restyle the page but not run code or read the session; tightening it is
    not worth what it would cost in churn here."""
    hashes = " ".join(
        "'sha256-" + base64.b64encode(hashlib.sha256(b.encode("utf-8")).digest()).decode() + "'"
        for b in _INLINE_SCRIPT.findall(html))
    return "; ".join([
        "default-src 'none'",
        f"script-src 'self' {hashes}".strip(),
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src https://fonts.gstatic.com",
        "img-src 'self' data:",
        "connect-src 'self'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "form-action 'none'",
    ])


@app.post("/alert", tags=["Alerts"])
def receive_external_alert(
    payload: ExternalAlert,
    sender: str = Depends(require_sensor),
):
    """Sensor-only endpoint. Requires X-Sensor-Key header, and the alert type
    must be one this sensor exists to report (utils/sensor_keys.SENSOR_SCOPES)."""
    if payload.alert_type not in sensor_scope(sender):
        raise HTTPException(
            403, f"Sensor '{sender}' may not report '{payload.alert_type}'. "
                 f"Allowed: {sorted(sensor_scope(sender))}")
    payload.details = dict(payload.details or {})
    payload.details["reported_by"] = sender
    alert = generate_alert(
        alert_type=payload.alert_type,
        severity=payload.severity,
        src=payload.src,
        dst=payload.dst,
        protocol=payload.proto,
        message=payload.message,
        details=payload.details,
        # The rule is resolved from alert_type ONLY. Honouring details.rule_id
        # let any key-holder claim a packet-catalogue rule (EXPLOIT_*, scans)
        # and assemble a forged ACTIVE_INTRUSION against an IP of their choosing.
        vouch_for_login=sensor_may_vouch_for_logins(sender),
    )
    if alert is None:
        # Deduplicated into an existing record. The sensor's event is counted,
        # it just did not create a new alert — report that honestly rather than
        # implying a fresh detection.
        return {"status": "ok", "alert_id": None, "deduplicated": True}
    return {"status": "ok", "alert_id": alert["id"], "deduplicated": False,
            "rule_id": alert.get("rule_id")}


# ── Control Endpoints (admin only) ────────────

@app.post("/control/start", tags=["Control"])
def control_start(session: dict = Depends(require_permission("control_sniffer"))):
    return _start_capture(session["username"])


def _start_capture(actor: str) -> Dict:
    """Start the sniffer on behalf of `actor` (a user, or "system" for
    NIDS_AUTOSTART_CAPTURE). Raises HTTPException with the reason on failure."""
    global sniffer_thread

    if system_stats["running"]:
        raise HTTPException(400, "Sniffer already running.")
    if not SCAPY_AVAILABLE:
        raise HTTPException(503, "Scapy not installed.")

    # Validate the interface up front. Reporting "started" for an interface that
    # does not exist is what made a dead sensor look like a quiet network.
    iface = resolve_interface()
    available = list_interfaces()
    if iface and available and iface not in available:
        raise HTTPException(
            400,
            f"Capture interface '{iface}' not found on this host. "
            f"Available: {', '.join(available)}. "
            f"Set NIDS_IFACE to one of these (or 'auto') and restart.",
        )

    sniffer_stop_event.clear()
    system_stats["sniffer_error"] = None
    system_stats["running"]    = True
    system_stats["start_time"] = time.time()
    sniffer_thread = threading.Thread(target=_sniffer_worker, daemon=True)
    sniffer_thread.start()

    # Give the capture loop a moment to fail loudly (permissions, missing Npcap)
    # so the caller learns about it now rather than seeing a phantom "running".
    time.sleep(0.5)
    if system_stats["sniffer_error"] or not sniffer_thread.is_alive():
        err = system_stats["sniffer_error"] or "capture thread exited immediately"
        system_stats["running"] = False
        if "Permission" in err or "not permitted" in err:
            # The OS refused a raw socket, not the app. Say how to fix it.
            err += (" - raw packet capture needs root. Restart the server with "
                    "'sudo venv/bin/python main.py' (Windows: Administrator + Npcap).")
        raise HTTPException(500, f"Sniffer failed to start: {err}")

    audit(actor, "sniffer_start", iface or "(default)")
    print(f"[NIDS] Sniffer started by {actor}")

    return {"status": "started", "interface": iface or "(scapy default)"}


@app.post("/control/stop", tags=["Control"])
def control_stop(session: dict = Depends(require_permission("control_sniffer"))):
    if not system_stats["running"]:
        raise HTTPException(400, "Sniffer is not running.")

    sniffer_stop_event.set()
    system_stats["running"] = False
    # Stopping capture blinds the sensor; it belongs on the record.
    audit(session["username"], "sniffer_stop")
    print(f"[NIDS] Sniffer stopped by {session['username']}")

    return {"status": "stopped"}


# ─────────────────────────────────────────────
#  STARTUP
# ─────────────────────────────────────────────
@app.on_event("startup")
def on_startup():
    init_db()
    load_asset_inventory()

    # Restore alerts from the durable store so a restart keeps history + the
    # alert-id counter (avoids id collisions with persisted rows).
    try:
        recent = db_load_recent_alerts(MAX_ALERTS_STORED)
        max_id = db_max_alert_id()
        with alerts_lock:
            system_stats["alerts_generated"] = max_id
        with _alert_id_lock:
            _alert_id_counter[0] = max_id
        # Restored rows are loaded straight into the store, bypassing publish():
        # they were already persisted, printed and correlated when they first
        # fired. Re-publishing them would double-count and re-open closed
        # incidents against a clock that has since moved on.
        for row in recent:
            PIPELINE.alerts.add(row)
        total = db_alert_count()
        if total:
            print(f"[NIDS] Restored {len(recent)} recent alerts into cache "
                  f"({total} total on disk).")
    except Exception as e:
        print(f"[DB][WARN] Could not restore alerts: {e}")

    # Analyst suppressions are decisions, so they persist across restarts.
    try:
        for s in db_load_suppressions():
            PIPELINE.suppressions.add(s["rule_id"], s["src"], s["created_by"],
                                      s.get("note") or "", suppression_id=s["id"],
                                      created_at=s["created_at"])
        if len(PIPELINE.suppressions):
            print(f"[TRIAGE] {len(PIPELINE.suppressions)} suppression(s) active - "
                  f"see GET /suppressions.")
    except Exception as e:
        print(f"[DB][WARN] Could not restore suppressions: {e}")

    load_sensor_keys()

    # Entity graph: rebuilt from the alerts table, then kept current by the
    # pipeline's on_alert / on_repeat hooks and swept on a timer.
    try:
        summary = rebuild_graph()
        GRAPH.start_sweeper()
        g = GRAPH.settings
        print(f"[GRAPH] mode={g.mode} window={g.window_sec:g}s "
              f"policy={GRAPH.policy.name} rebuilt={summary}")
    except Exception as e:
        safe_print(f"[GRAPH][WARN] Could not rebuild the entity graph: {e!r}")

    load_host_profiles()
    threading.Thread(target=_profile_saver_worker, daemon=True,
                     name="profile-saver").start()
    _repeat_flusher_stop.clear()       # a previous shutdown in this process set it
    threading.Thread(target=_repeat_flusher_worker, daemon=True,
                     name="repeat-flusher").start()

    # start.sh sets this: a script cannot log in, and capture is the core job.
    if os.environ.get("NIDS_AUTOSTART_CAPTURE", "").strip() in ("1", "true", "yes"):
        try:
            r = _start_capture("system")
            print(f"[NIDS] Capture autostarted on {r['interface']}.")
        except HTTPException as e:
            audit("system", "sniffer_start_failed", resolve_interface() or "",
                  str(e.detail)[:500])
            safe_print(f"[NIDS][WARN] Capture autostart failed: {e.detail}")
            safe_print("[NIDS]        Start it from the dashboard once fixed.")
    else:
        print("[NIDS] main.py ready. Start capture from the dashboard "
              "(or set NIDS_AUTOSTART_CAPTURE=1).")
    print("[NIDS] ML alerts expected from live_ids_v2.py via POST /alert")


@app.on_event("shutdown")
def on_shutdown():
    """Take a final snapshot of what the sensor learned this run."""
    _repeat_flusher_stop.set()
    flush_repeat_writes()
    GRAPH.stop()
    _profile_saver_stop.set()
    if save_host_profiles():
        print(f"[PROFILES] Saved {PIPELINE.profiles.stats()['hosts']} host "
              f"profile(s) to {HOST_PROFILE_PATH}.")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
def transport_config(env=None) -> Dict:
    """Decide how the server listens. TLS unless the operator explicitly opts out.

    NIDS_INSECURE_HTTP=1    plain HTTP (the dashboard then shows a warning
                            banner whenever it is reached across the network)
    NIDS_TLS_CERT/_KEY      use your own certificate instead of the generated one
    NIDS_TLS_DIR            where the generated certificate lives (default tls/)
    """
    env = os.environ if env is None else env
    if env.get("NIDS_INSECURE_HTTP", "").strip() in ("1", "true", "yes"):
        return {"scheme": "http", "ssl_certfile": None, "ssl_keyfile": None,
                "fingerprint": None, "created": False}
    from utils.tls import ensure_certificate, fingerprint_of
    if env.get("NIDS_TLS_CERT") and env.get("NIDS_TLS_KEY"):
        cert, key = env["NIDS_TLS_CERT"], env["NIDS_TLS_KEY"]
        return {"scheme": "https", "ssl_certfile": cert, "ssl_keyfile": key,
                "fingerprint": fingerprint_of(cert), "created": False}
    m = ensure_certificate(env.get("NIDS_TLS_DIR", "tls"))
    return {"scheme": "https", "ssl_certfile": m.cert_path, "ssl_keyfile": m.key_path,
            "fingerprint": m.fingerprint, "created": m.created}


def _print_connection_banner(t: Dict, host: str, port: int) -> None:
    from utils.tls import local_addresses
    shown = host if host not in ("0.0.0.0", "::") else next(
        (a for a in local_addresses() if a not in ("127.0.0.1", "::1")
         and ":" not in a), "127.0.0.1")
    bar = "-" * 68
    safe_print(bar)
    safe_print(f"  Dashboard : {t['scheme']}://{shown}:{port}")
    if t["scheme"] == "https":
        safe_print(f"  TLS cert  : {'created' if t['created'] else 'reused'} "
                   f"{t['ssl_certfile']}")
        safe_print(f"  SHA-256   : {t['fingerprint']}")
        safe_print("  Your browser will warn once (self-signed). Accept it only if")
        safe_print("  the fingerprint it shows matches the line above.")
        safe_print("  Sensors on this machine need no setup. On another machine set:")
        safe_print(f"    NIDS_URL=https://{shown}:{port}")
        safe_print(f"    NIDS_TLS_FINGERPRINT={t['fingerprint']}")
        safe_print("    NIDS_SENSOR_KEY=$(python -m utils.sensor_keys show <ml|host|cloud>)")
    else:
        safe_print("  WARNING   : plain HTTP (NIDS_INSECURE_HTTP=1). Logins and session")
        safe_print("              tokens cross the network readable by anyone on it.")
    safe_print(bar)


if __name__ == "__main__":
    import uvicorn
    _bind = os.environ.get("NIDS_BIND", "0.0.0.0")
    _port = int(os.environ.get("NIDS_PORT", "8000"))
    _t = transport_config()
    _print_connection_banner(_t, _bind, _port)
    uvicorn.run("main:app", host=_bind, port=_port, reload=False,
                ssl_certfile=_t["ssl_certfile"], ssl_keyfile=_t["ssl_keyfile"])
