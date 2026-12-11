"""Sensor-key gaps found 2026-12-11, and what closes each one.

1. NIDS_SENSOR_KEY meant two things: on the server, an all-rights shared key;
   on a sensor, "my key" (and it beats the key file). Set on the server host,
   every local sensor silently ran with the all-rights key. Now the server's
   shared key has its own name (NIDS_SHARED_SENSOR_KEY), cannot vouch for SSH
   logins, and NIDS_SENSOR_KEY on the server is refused with a warning.
2. Rotation was all-or-nothing (delete the file). Now one sensor can be
   rotated, and the server picks up the change without a restart.
3. "Owner-only" was chmod 0600, a no-op on Windows. Now an explicit ACL.
4. The key file path was relative to the working directory, so starting
   main.py from another folder silently minted a second set of keys.
"""

import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from utils import sensor_keys as sk

ROOT = Path(__file__).resolve().parent.parent

try:
    import scapy  # noqa: F401
    SCAPY = True
except ImportError:
    SCAPY = False

ENV_VARS = ("NIDS_SENSOR_KEY", "NIDS_SHARED_SENSOR_KEY", "NIDS_SENSOR_KEYS")


class _CleanEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "sensor_keys.json")
        self._env = {k: os.environ.pop(k, None) for k in ENV_VARS}

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ── 4. one key file per installation, wherever main.py is started from ───────
class TestKeyFileLocation(_CleanEnv):
    def test_default_path_is_anchored_to_the_project_not_the_cwd(self):
        p = Path(sk.default_path({}))
        self.assertTrue(p.is_absolute())
        self.assertEqual(p, ROOT / "sensor_keys.json")

    def test_explicit_env_path_is_honoured(self):
        self.assertEqual(sk.default_path({"NIDS_SENSOR_KEYS": "/etc/nids/keys.json"}),
                         "/etc/nids/keys.json")

    def test_same_file_from_another_working_directory(self):
        code = "from utils import sensor_keys as sk; print(sk.DEFAULT_PATH)"
        env = {k: v for k, v in os.environ.items() if k not in ENV_VARS}
        env["PYTHONPATH"] = str(ROOT)
        out = subprocess.run(["python", "-c", code], cwd=self.tmp, env=env,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(Path(out.stdout.strip()), ROOT / "sensor_keys.json")


# ── 2. rotate one sensor ─────────────────────────────────────────────────────
class TestRotateOne(_CleanEnv):
    def test_rotate_changes_only_that_sensor(self):
        before = sk.load_or_create(self.path)
        new = sk.rotate("ml", self.path)
        after = sk.load_or_create(self.path)
        self.assertNotEqual(new, before["ml"])
        self.assertEqual(after["ml"], new)
        for name in set(before) - {"ml"}:
            self.assertEqual(after[name], before[name], name)

    def test_rotate_unknown_sensor_is_refused(self):
        sk.load_or_create(self.path)
        with self.assertRaises(ValueError):
            sk.rotate("nope", self.path)

    def test_cli_rotate(self):
        before = sk.load_or_create(self.path)
        os.environ["NIDS_SENSOR_KEYS"] = self.path
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = sk._main(["rotate", "host"])
        self.assertEqual(rc, 0)
        self.assertNotEqual(sk.load_or_create(self.path)["host"], before["host"])
        self.assertIn("host", buf.getvalue())


# ── 3. the key file is private on Windows too ────────────────────────────────
@unittest.skipUnless(os.name == "nt", "Windows ACLs (POSIX 0600 is tested elsewhere)")
class TestWindowsAcl(_CleanEnv):
    def test_only_the_current_user_has_access(self):
        sk.load_or_create(self.path)
        acl = subprocess.run(["icacls", self.path], capture_output=True,
                             text=True, timeout=30).stdout
        self.assertNotIn("(I)", acl, f"inherited entries remain:\n{acl}")
        for broad in ("Everyone", "BUILTIN\\Users", "Authenticated Users"):
            self.assertNotIn(broad, acl, acl)
        entries = [ln for ln in acl.splitlines() if ":(" in ln]
        self.assertEqual(len(entries), 1, acl)
        self.assertIn(os.environ.get("USERNAME", "").lower(), entries[0].lower())

    def test_rotation_keeps_the_file_private(self):
        sk.load_or_create(self.path)
        sk.rotate("cloud", self.path)
        acl = subprocess.run(["icacls", self.path], capture_output=True,
                             text=True, timeout=30).stdout
        self.assertNotIn("(I)", acl, acl)


# ── 1 + 2 on the live server ─────────────────────────────────────────────────
@unittest.skipUnless(SCAPY, "main.py needs scapy")
class TestServerKeys(_CleanEnv):
    LOGIN = {"src": "192.168.56.50", "dst": "192.168.56.101",
             "alert_type": "SSH Login", "severity": "medium", "message": "m"}

    def test_shared_key_has_its_own_variable_and_cannot_vouch_for_logins(self):
        from apiharness import LiveServer
        key = "operator-chosen-shared-key-0123456789"
        with LiveServer(env={"NIDS_SHARED_SENSOR_KEY": key}) as srv:
            r = srv.post("/alert", self.LOGIN, headers={"X-Sensor-Key": key})
            self.assertEqual(r.status, 200, r.body)
            self.assertEqual(srv.main.PIPELINE.shell._authorized, {},
                             "only the host sensor's own key may vouch for a login")

    def test_NIDS_SENSOR_KEY_on_the_server_is_not_an_all_rights_key(self):
        from apiharness import LiveServer
        key = "meant-for-a-remote-sensor-0123456789"
        buf = io.StringIO()
        with redirect_stdout(buf):
            srv = LiveServer(env={"NIDS_SENSOR_KEY": key}).__enter__()
        try:
            r = srv.post("/alert", self.LOGIN, headers={"X-Sensor-Key": key})
            self.assertEqual(r.status, 401, r.body)
        finally:
            srv.__exit__(None, None, None)
        self.assertIn("NIDS_SHARED_SENSOR_KEY", buf.getvalue())

    def test_rotation_takes_effect_without_restart(self):
        from apiharness import LiveServer
        with LiveServer() as srv:
            path = str(srv.main.SENSOR_KEYS_PATH)
            old = sk.load_or_create(path)["cloud"]
            body = {"src": "192.168.56.50", "alert_type": "Cloud Recon",
                    "severity": "high", "message": "m"}
            self.assertEqual(srv.post("/alert", body,
                                      headers={"X-Sensor-Key": old}).status, 200)
            new = sk.rotate("cloud", path)
            self.assertEqual(srv.post("/alert", body,
                                      headers={"X-Sensor-Key": old}).status, 401)
            self.assertEqual(srv.post("/alert", body,
                                      headers={"X-Sensor-Key": new}).status, 200)


if __name__ == "__main__":
    unittest.main()
