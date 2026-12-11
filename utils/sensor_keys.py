"""Per-sensor identity: one key per sensor, and a fixed list of what each may say.

## Why not one shared key

The old design had one pre-shared key, published in this repository as a
default, and three sensors that hardcoded it. Whoever knew it could claim
anything: any severity, any rule, any source IP, and - through a forged
"SSH Login" - that a shell between two hosts was a legitimate session, which
silenced shell detection for that pair.

Each sensor now has its own key and a SCOPE: the alert types it exists to
report. A stolen ML-sensor key can make noisy ML alerts. It cannot vouch for a
login and cannot claim a packet rule like "Breach". That is least privilege
applied to machines, which is all role-based access control is.

## Why it needs no configuration

`main.py` creates `sensor_keys.json` (owner-only permissions) on first start,
in the project folder - wherever main.py is started from, so there is only ever
one set of keys per installation (NIDS_SENSOR_KEYS moves it). A sensor on the
same machine reads its key from that file by name. A sensor on another machine
sets one variable, NIDS_SENSOR_KEY, to the value printed by:

    python -m utils.sensor_keys show ml        # or host / cloud

NIDS_SENSOR_KEY means exactly one thing: "this sensor's own key". It is read by
sensors only. The server's optional all-sensor key is a different variable,
NIDS_SHARED_SENSOR_KEY (see main.load_sensor_keys).

## Rotation

    python -m utils.sensor_keys rotate cloud   # one sensor; the others keep theirs

main.py notices the changed file on the next sensor request - no restart. Give
the new key to that sensor (remote: its NIDS_SENSOR_KEY). Delete the file and
restart to rotate every key at once.

## Owner-only, on every OS

POSIX: mode 0600. Windows: chmod cannot express that, so the file gets an
explicit ACL - inheritance removed, full control for the current user only.
"""

import getpass
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

# Alert types each bundled sensor actually sends. Adding a sensor, or a new
# alert type to one, is a deliberate edit here - not something a key-holder
# can extend by posting a new string.
SENSOR_SCOPES: Dict[str, frozenset] = {
    "ml": frozenset({"ML Anomaly"}),
    "host": frozenset({"Host Brute Force", "SSH Login", "Root Access",
                       "Sensitive File Access", "Persistence"}),
    "cloud": frozenset({"Cloud Port Scan", "Cloud Recon", "Cloud Brute Force",
                        "Cloud UDP Amplification", "Data Exfiltration",
                        "Lateral Movement", "Impossible Travel"}),
}

# Sensors whose "SSH Login" is trusted to vouch for an interactive session.
# Only the host sensor reads auth.log; nothing else has the evidence.
SESSION_AUTHORITIES = frozenset({"host"})

# The key this repository used to publish. Never accepted, even if configured.
PUBLIC_DEFAULT_KEY = "sensor-key-change-me-in-production"

# Anchored to the project folder, not the working directory: a relative path
# here meant that starting main.py from another folder silently created a
# second set of keys, and every local sensor got 401 from then on.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_path(env=None) -> str:
    env = os.environ if env is None else env
    return env.get("NIDS_SENSOR_KEYS") or str(PROJECT_ROOT / "sensor_keys.json")


DEFAULT_PATH = default_path()
ENV_KEY = "NIDS_SENSOR_KEY"              # a SENSOR's own key (sensor side only)
ENV_SHARED_KEY = "NIDS_SHARED_SENSOR_KEY"  # the server's optional all-sensor key


class SensorKeyError(RuntimeError):
    """A sensor could not find its key. The message says how to fix it."""


def _restrict_windows_acl(path: Path) -> None:
    """Owner-only on Windows: drop inherited entries, grant the current user
    full control and nobody else anything. chmod(0o600) only toggles the
    read-only flag there, so without this the key file inherits whatever the
    folder grants (typically BUILTIN\\Users read on a shared machine).

    The same account elevated (Administrator, needed for packet capture) and
    not elevated is the same principal, so main.py and the sensors keep access.
    """
    user = os.environ.get("USERNAME") or getpass.getuser()
    domain = os.environ.get("USERDOMAIN")
    principal = f"{domain}\\{user}" if domain else user
    try:
        subprocess.run(["icacls", str(path), "/inheritance:r",
                        "/grant:r", f"{principal}:F"],
                       check=True, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        # Never take the server down over this, but never stay quiet either.
        print(f"[SENSORS][WARN] Could not restrict {path} to {principal}: {e}. "
              f"Other local users may be able to read the sensor keys.",
              file=sys.stderr)


def _make_private(path: Path) -> None:
    if os.name == "nt":
        _restrict_windows_acl(path)
    else:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _write_private(path: Path, data: dict) -> None:
    """Atomic write of an owner-only file (0600 on POSIX, an ACL on Windows).

    The temp file is made private BEFORE the keys are written into it, and the
    rename keeps its permissions, so there is no window where the keys sit in a
    file other users can read."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.close(fd)
    _make_private(tmp)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)
    _make_private(path)


def _read(p: Path) -> dict:
    data = {"sensors": {}}
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh) or {"sensors": {}}
    return data


def _save(p: Path, keys: Dict[str, str]) -> None:
    _write_private(p, {"_comment": "Generated by main.py. Owner-only. Rotate one "
                                   "sensor: python -m utils.sensor_keys rotate "
                                   "<name>. Delete to rotate every key.",
                       "sensors": keys})


def load_or_create(path=None) -> Dict[str, str]:
    """Return {sensor_name: key}, generating any key that does not exist yet.

    A file that already exists is re-restricted to owner-only on each load, so
    a key file created before the Windows ACL fix is tightened on next start."""
    p = Path(path or default_path())
    existed = p.exists()
    keys = dict(_read(p).get("sensors") or {})
    missing = [n for n in SENSOR_SCOPES if not keys.get(n)]
    for name in missing:
        keys[name] = secrets.token_urlsafe(32)
    if missing:
        _save(p, keys)
    elif existed:
        _make_private(p)
    return {n: keys[n] for n in SENSOR_SCOPES}


def rotate(sensor: str, path=None) -> str:
    """Give one sensor a new key; every other sensor keeps its own. Returns the
    new key. A running main.py picks it up on the next sensor request."""
    if sensor not in SENSOR_SCOPES:
        raise ValueError(f"unknown sensor {sensor!r}; one of {sorted(SENSOR_SCOPES)}")
    p = Path(path or default_path())
    keys = load_or_create(p)
    keys[sensor] = secrets.token_urlsafe(32)
    _save(p, keys)
    return keys[sensor]


def identify(presented: str, keys: Dict[str, str]) -> Optional[str]:
    """Which sensor holds this key, or None. Constant-time per comparison, and
    every key is compared so the time does not depend on which one matched."""
    import hmac
    found = None
    p = (presented or "").encode()
    for name, key in keys.items():
        if hmac.compare_digest(p, (key or "").encode()):
            found = name
    return found


def key_for(sensor: str, path=None) -> str:
    """The key a sensor should send: NIDS_SENSOR_KEY if set, else its entry in
    the local key file."""
    env = os.environ.get(ENV_KEY, "").strip()
    if env:
        return env
    p = Path(path or default_path())
    try:
        with open(p, encoding="utf-8") as fh:
            key = ((json.load(fh) or {}).get("sensors") or {}).get(sensor)
    except FileNotFoundError:
        key = None
    except (OSError, ValueError) as e:
        raise SensorKeyError(
            f"Cannot read {p}: {e}. Run this sensor as the same user as main.py, "
            f"or set {ENV_KEY}.") from e
    if not key:
        raise SensorKeyError(
            f"No key for sensor '{sensor}'. Start main.py once on this machine "
            f"(it creates {p.name}), or on a remote sensor set {ENV_KEY} to the "
            f"value of:  python -m utils.sensor_keys show {sensor}")
    return key


def _main(argv) -> int:
    if len(argv) >= 2 and argv[0] == "show" and argv[1] in SENSOR_SCOPES:
        print(load_or_create(default_path())[argv[1]])
        return 0
    if len(argv) >= 2 and argv[0] == "rotate" and argv[1] in SENSOR_SCOPES:
        new = rotate(argv[1], default_path())
        print(f"Rotated the '{argv[1]}' key in {default_path()}.")
        print("A running main.py accepts it on the next request; the old key is")
        print("refused from then on. Local sensors re-read the file when they")
        print(f"restart; a remote one needs NIDS_SENSOR_KEY set to:\n{new}")
        return 0
    if argv[:1] == ["list"]:
        for name, scope in SENSOR_SCOPES.items():
            print(f"{name:6s} may report: {', '.join(sorted(scope))}")
        return 0
    print("usage: python -m utils.sensor_keys show {ml|host|cloud} | "
          "rotate {ml|host|cloud} | list")
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
