"""Testing phase: the admin account is seeded with a static, known password.

Decision 2026-12-10/11 (project owner): keep `admin` / `nids@admin123` while the
NIDS is in testing, for easy testing and deployment. NIDS_ADMIN_PASSWORD still
overrides it. Replacing it is a before-production item (docs/FOLLOWUPS.md).
Passwords stay PBKDF2-hashed on disk either way.
"""

import shutil
import sqlite3
import tempfile
import unittest

import main


class TestStaticAdminPassword(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._db, self._seed = main.DB_PATH, main.ADMIN_SEED_PASSWORD
        main.DB_PATH = main.Path(self.tmp) / "users.db"

    def tearDown(self):
        main.DB_PATH, main.ADMIN_SEED_PASSWORD = self._db, self._seed
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_default_seed_is_the_static_testing_password(self):
        self.assertEqual(main.admin_seed_password({}), "nids@admin123")

    def test_env_var_still_overrides(self):
        self.assertEqual(main.admin_seed_password({"NIDS_ADMIN_PASSWORD": "chosen-pw"}),
                         "chosen-pw")
        self.assertEqual(main.admin_seed_password({"NIDS_ADMIN_PASSWORD": ""}),
                         "nids@admin123")

    def test_new_db_admin_logs_in_with_static_password_and_hash_is_stored(self):
        main.ADMIN_SEED_PASSWORD = main.admin_seed_password({})
        main.init_db()
        stored = main.db_get_user("admin")["password"]
        self.assertTrue(stored.startswith("pbkdf2$"), "never stored in plain text")
        self.assertTrue(main._verify_password("nids@admin123", stored))

    def test_existing_admin_password_is_left_alone(self):
        main.ADMIN_SEED_PASSWORD = "first-password"
        main.init_db()
        main.ADMIN_SEED_PASSWORD = main.admin_seed_password({})
        main.init_db()           # a restart must not reset a changed password
        stored = main.db_get_user("admin")["password"]
        self.assertTrue(main._verify_password("first-password", stored))
        with sqlite3.connect(str(main.DB_PATH)) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM users").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
