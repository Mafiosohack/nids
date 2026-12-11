# Follow-up tickets

Known, deliberate gaps. Each one says why it is open and what closes it.

## Before production

### Static admin password
`admin` / `nids@admin123` is seeded on purpose during the testing phase (owner
decision, 2026-12-11) for easy lab rebuilds and scripted tests. It is published
in this repository and the API listens on `0.0.0.0`, so before any non-lab
deployment: set `NIDS_ADMIN_PASSWORD` before the first run (or change it with
`POST /auth/change-password`), and change any account still using it.

## Entity-graph correlation (detection/graph)

### Sensors should send destinations, flow ids and event time
- `Lateral Movement` from the cloud sensor carries a count of targets but no
  target set, so a pivot cannot be followed past the pivot host. Send the
  target set (capped).
- `live_ids_v2.py` has a flow key `(src, dst, proto)` but does not send it. A
  `flow_id` would let sessions/flows become graph nodes (the model's `type`
  field is ready for it).
- The graph windows on receive time. Sensors should send real event time
  (the cloud sensor has the flow `start`); trust it only with bounded lag and
  no future values.

### Low-and-slow campaigns
By design the graph cannot correlate steps spaced wider than its retention
horizon (see detection/graph/eviction.py). That needs long-horizon queries over
the alerts table, not a bigger in-memory window.

## Security hardening (remaining)

### Sensor keys are stored in plain text on the server
`sensor_keys.json` holds the keys themselves; the server only needs hashes to
verify them. Low priority on a single host (local sensors read the same file),
worth doing once sensors are remote-only.

### The TLS private key has the same Windows permission gap
`utils/tls.py` protects `tls/` with `chmod 0o600`, which does nothing useful
on Windows (fixed for `sensor_keys.json` on 2026-12-11 with an ACL). Apply the
same `icacls` restriction to the private key.

### Other paths still depend on the working directory
`nids_users.db`, `tls/`, `assets.json` and `host_profiles.json` resolve against
the folder `main.py` is started from (the sensor key file no longer does).
Starting it from another folder silently starts with an empty user DB, a new
certificate (sensors pinned to the old fingerprint then fail) and no profiles.
