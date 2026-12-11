# Follow-up tickets

Known, deliberate gaps. Each one says why it is open and what closes it.

## Before production

### Static admin password
`admin` / `nids@admin123` is seeded on purpose during the testing phase (owner
decision, 2026-12-11) for easy lab rebuilds and scripted tests. It is published
in this repository and the API listens on `0.0.0.0`, so before any non-lab
deployment: set `NIDS_ADMIN_PASSWORD` before the first run (or change it with
`POST /auth/change-password`), and change any account still using it.
