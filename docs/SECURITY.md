# Security notes for this repository

This is a defensive security tool published in a public repository. Two
different things need care: what the tool does on your network, and what this
*repository* discloses about the network it was developed on. This file covers
the second.

---

## Known exposure: `nids_users.db` in git history

**Status: present in public history. Not remediated by rewrite. Impact assessed
as low — see below.**

The SQLite user database was committed before `*.db` was added to `.gitignore`:

| | |
|---|---|
| Blob | `2d36330ad5f9ef83920301cd09e2ce2bc42b4cc0` (28 KB) |
| Commits | `53d177f` "Updated NIDS project", `0a744d8` "NIDS cleanup + honest ML pipeline" |
| Current tree | removed |
| History | **still reachable** — `git cat-file -p 2d36330` on any clone |

Contents:

- `users`: one row — `admin`, role `admin`, password stored as an **unsalted
  SHA-256** hash (the legacy format, predating the current PBKDF2 scheme)
- `sessions`: one bearer token, expired 2026-05-04

**Why the impact is low.** The stored hash is the SHA-256 of `nids@admin123` —
the default password that was documented in the README at the time. It therefore
discloses nothing that the repository did not already state in plain text, and
the session token is long expired.

**Why it still matters.** Had the password been changed before that commit, a
real credential would now be public permanently, and unsalted SHA-256 is
recovered offline in seconds. This is the standard failure mode: `.gitignore`
prevents *future* commits, it does not remove what is already published. Adding
the ignore rule felt like a fix and was not one.

### Why history was not rewritten

Purging the blob requires `git filter-repo` or BFG plus a force-push. That
rewrites every commit SHA in the repository, breaking existing clones, forks and
any references to commit hashes. Given the leaked value is a documented default
and the token is expired, the disruption outweighs the benefit.

**This calculus changes** if the DB had ever held a real password, a valid
token, or a non-default account. If you ever commit a live secret, do not weigh
convenience: rotate the secret first (rotation is what actually fixes it — the
copy is already distributed), then decide about the rewrite separately.

To purge it if you later decide to:

```bash
pip install git-filter-repo
git filter-repo --path nids_users.db --invert-paths
git push --force origin main      # breaks every existing clone and fork
```

---

## Changed 2026-08-11: no more published default password

The seeded `admin` account previously used a hardcoded `nids@admin123`.

A default credential in a public repository is not a default — it is a published
credential. Every deployment that did not override it could be logged into by
anyone who read the README, and the leaked DB above confirms the default was
actually in use.

Now: when `NIDS_ADMIN_PASSWORD` is unset, `main.py` generates a 20-character
random password per deployment (~115 bits, ambiguous characters excluded so it
can be transcribed) and prints it **once** at startup. Only the PBKDF2-HMAC-SHA256
hash (200k iterations) is stored, so it cannot be recovered afterwards — if you
miss it, delete `nids_users.db` and restart.

## Changed 2026-12-11: static admin password again, for the testing phase

By owner decision the seed is back to the static `nids@admin123` while the
project is in testing (`NIDS_ADMIN_PASSWORD` still overrides it; storage stays
PBKDF2). Everything above about published credentials still applies: this is
acceptable on an isolated lab network only. Replacing it is a before-production
item in `docs/FOLLOWUPS.md`.

## Changed 2026-10-31: one key per sensor, and TLS by default

The section that used to stand here said the shared sensor key "only" let
someone inject false alerts. That understated it. A forged `SSH Login` alert
also vouched for a session, which silenced the interactive-shell rule for that
pair - so the published key could *hide* a real shell, not just add noise. And
`alert_type`/`severity` reached the dashboard unvalidated, which made the key a
stored-XSS vector against whoever opened it next.

**Sensor identity.** `main.py` creates `sensor_keys.json` (mode 0600) on first
start with a separate random key for each sensor, and each key only admits the
alert types that sensor produces:

| Sensor | May send | May vouch for SSH logins |
|---|---|---|
| `ml` (`live_ids_v2.py`) | ML Anomaly | no |
| `host` (`host_log_sensor.py`) | host brute force, SSH login, root access, sensitive file, persistence | **yes - the only one** |
| `cloud` (`cloud_log_sensor.py`) | cloud recon/brute force/amplification, exfiltration, lateral movement, impossible travel | no |

Sensors on the same machine read their key from that file - nothing to set.
On another machine: `NIDS_SENSOR_KEY=$(python -m utils.sensor_keys show host)`.
The published default `sensor-key-change-me-in-production` is refused outright.
One shared key for every sensor is available as `NIDS_SHARED_SENSOR_KEY` on the
server (see the 2026-12-11 changes below).

### Changed 2026-12-11: four gaps in the sensor keys

1. **One variable, two meanings.** `NIDS_SENSOR_KEY` was both a sensor's own key
   (read ahead of the key file) and, on the server, an all-rights shared key that
   could vouch for logins. Set on the server's machine, every local sensor then
   ran with the all-rights key. Now `NIDS_SENSOR_KEY` is only ever a sensor's own
   key: the server refuses it and warns at startup. The optional shared key is
   `NIDS_SHARED_SENSOR_KEY`; it may send every sensor's alert types but can
   **not** vouch for SSH logins (only the host sensor's own key can).
2. **Rotate one sensor.** `python -m utils.sensor_keys rotate <ml|host|cloud>`
   replaces that key only. A running `main.py` notices the file changed on the
   next sensor request; the old key is refused from then on, no restart.
3. **Owner-only on Windows.** `chmod 0600` only toggles read-only there, so the
   key file inherited the folder's permissions. It now gets an explicit ACL
   (inheritance removed, full control for the current user only). An existing
   file is tightened on the next start.
4. **One key file per installation.** The path was relative to the working
   directory, so starting `main.py` from another folder silently created a second
   set of keys and every local sensor got 401. It is now anchored to the project
   folder (`NIDS_SENSOR_KEYS` still moves it).

**Transport.** The dashboard and `/alert` are served over TLS with a self-signed
certificate made on first start (`tls/`). Its SHA-256 fingerprint is printed at
every start:

* browser: accept the warning once, after checking the fingerprint matches
* local sensors: pin it by reading `tls/nids-cert.pem` - nothing to set
* remote sensors: `NIDS_URL=https://<server>:8000` and `NIDS_TLS_FINGERPRINT=<it>`

Sensors never fall back from HTTPS to HTTP. `NIDS_INSECURE_HTTP=1` serves plain
HTTP for whoever needs it; the dashboard then shows a red strip above the login
whenever it is reached across the network. Bring your own certificate with
`NIDS_TLS_CERT` / `NIDS_TLS_KEY`.

**If a sensor reports "it presented ... issued by X":** the pin refused a
certificate that is not this server's. If X is your own antivirus (AVG/Avast
"HTTPS scanning" does this even on 127.0.0.1), exclude the NIDS address from
that scanning. If X is anything you do not recognise, treat it as interception.
A browser on such a machine shows **no** warning, because it trusts the
antivirus root - compare the fingerprint in the padlock's certificate viewer
against the one main.py printed.

---

## Changed 2026-10-31: the browser boundary (CSP + HttpOnly session)

Escaping what the dashboard renders fixed the injections that were found. These
two layers are for the next one nobody has found yet.

**Content-Security-Policy.** The dashboard's inline script is allowed by its
SHA-256, computed by `main.py` from the file it is serving - edit the dashboard
freely, the policy follows. A script that is not byte-for-byte ours (an
injection) has a different hash and does not run. Inline `onclick="..."`
handlers are gone: buttons name an action (`data-action`) and one listener runs
it from a fixed table. Chart.js is served from `static/vendor/` (provenance in
its README), so no third-party host can change the code your console runs.
`style-src` still allows inline styles: injected CSS can restyle the page but
cannot run code or read the session, and removing 40 `style=""` attributes was
not worth the churn.

**HttpOnly session cookie.** The browser session is a cookie page script cannot
read (`HttpOnly; SameSite=Strict`, `Secure` over HTTPS), so even a script that
did run cannot carry the token off. The cookie brings CSRF, so a
cookie-authenticated change must come from the dashboard's own origin -
`SameSite` alone treats another service on the same IP at a different port as
the same site. API clients are unchanged: `Authorization: Bearer <token>` from
`/auth/login` works as before and needs no Origin.

**Deliberately not set: HSTS.** With a self-signed certificate it would make
browsers refuse the one-time click-through, locking the operator out.

**Local-file mode** (`nids_dashboard.html?api=...` opened from disk) cannot use
the cookie across origins, so it keeps the token in memory only - never in web
storage, gone when the tab closes - and gets no CSP (there is no server
response to carry one).

---

## Files that must never be committed

`.gitignore` enforces these. The reasoning matters more than the list:

| Path | Why |
|---|---|
| `assets.json`, `assets.*.json` | The real inventory: internal IPs, gateway/host **MAC addresses**, per-host **listening-port snapshots**, permitted egress, and which host pairs may hold a shell. This is precisely the reconnaissance an attacker would otherwise have to run a scan to obtain — and catching that scan is what this tool is for. Commit `assets.example.json` (placeholders only) instead. |
| `baseline.json`, `*.assets.json` | Output of `baseline_assets.py` — same content, same reason. |
| `*.db`, `*.sqlite*` | User accounts, password hashes, session tokens, alert history. |
| `*.pcap`, `*.pcapng`, `*.cap` | Captured traffic can contain credentials, session tokens and real payloads. |
| `.env` | Secrets. |
| `sensor_keys.json`, `tls/`, `*.pem` | Per-deployment sensor keys and the server's TLS private key. |
| `host_logs/`, `*.log` | Real auth logs — usernames, source IPs, login times. |

Before pushing, a quick check that nothing sensitive slipped in:

```bash
git status --short                       # untracked files about to be added
git diff --cached --name-only            # what is actually staged
git log --all --pretty=format: --name-only --diff-filter=A \
  | sort -u | grep -iE '\.db$|\.env$|\.pem$|\.key$|assets\.json'
```

The third command searches **all history**, not just the working tree, which is
the check that would have caught `nids_users.db` at the time.

---

## What this repository intentionally does contain

- `models/cicids_*.pkl` (~7 MB) — trained CIC-IDS2017 models, so a clone runs
  without the ~2 GB dataset.
- Lab IP addresses (`192.168.56.0/24`) in tests, docs and
  `assets.example.json` — RFC1918 host-only addresses that describe nothing
  reachable.

## Reporting

This is a lab/educational project with no production deployment and no security
contact. If you find something, open an issue.
