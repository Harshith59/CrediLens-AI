# PostgreSQL migration plan for audit persistence

## Current state

`AuditStore` uses one SQLite connection and creates `audit_records` and
`audit_events` at process startup. The default file is
`.credilens/audit.sqlite3`; `CREDILENS_AUDIT_DB` changes the SQLite file path,
not the database engine. Render's current free service has an ephemeral
filesystem, so SQLite audit data may be lost on restart, spin-down, or
redeployment. The application has no PostgreSQL driver or PostgreSQL store,
and `render.yaml` does not provision a database.

Do not set a `DATABASE_URL` or change Render settings expecting PostgreSQL to
work. Database support must be implemented and validated before cutover.

## Safe staged plan

1. **Decide the data and service requirements.** Confirm retention, recovery
   objectives, expected volume, access controls, region, cost, and whether the
   audit payload contains regulated or identifying information. Obtain the
   necessary privacy and compliance review before transferring records.
2. **Provision PostgreSQL separately from the application.** Select a managed
   service with encrypted connections, private networking where available,
   automated backups and point-in-time recovery. Use a least-privilege
   application role. Store the connection string only in the hosting
   provider's secret manager; never add it to Git, logs, reports, or the
   browser.
3. **Implement a storage boundary and schema migrations.** Preserve the
   `AuditStore` behavior with a tested PostgreSQL implementation. Store
   `audit_records` and append-only `audit_events` in one transaction for each
   assessment or review. Retain unique audit IDs, event foreign keys,
   created/updated timestamps, and the existing filters and pagination. Map
   structured payloads to `JSONB` only after reviewing how each field is
   queried; add indexes for audit ID, timestamps, and supported JSON filter
   keys. Use versioned, reversible schema migrations and do not migrate
   implicitly during application startup.
4. **Add migration and contract tests before using production records.** Run
   the same `AuditStore` contract suite against SQLite and PostgreSQL, including
   concurrent writes, transaction rollback, event ordering, filters,
   pagination, and persistence after reconnect. Test backup restoration and
   schema upgrades on a non-production database.
5. **Back up and export SQLite consistently.** Pause writes or use SQLite's
   online backup API; do not copy a live database file without accounting for
   its WAL. Record a protected backup, row counts, and checksums. Treat the
   backup and export as restricted audit data, keep them encrypted, transfer
   over TLS from a controlled environment, and delete temporary copies under
   the organization's retention policy.
6. **Import idempotently and verify.** Use stable `audit_id` and event IDs or
   another documented deterministic mapping. Make retries safe. Compare source
   and destination counts, event counts, timestamps, key fields, and checksums;
   verify representative audit and event reads with read-only queries. Resolve
   every discrepancy before cutover.
7. **Exercise staging and plan rollback.** Run the new store in staging with
   synthetic data and verify public demo requests remain non-persistent and
   protected routes remain authenticated. For production, schedule a short
   write freeze for final delta migration and switch configuration only after
   verification. Define rollback before the switch: after PostgreSQL accepts
   writes, reverting the setting to an older SQLite file would lose those new
   writes. Capture and reconcile the post-cutover delta before any rollback.
8. **Cut over and monitor.** Only after approval, provide the secret database
   URL to the deployed service, deploy the tested storage implementation, and
   verify health, authorized audit access, event writes, backup completion,
   connection-pool health, and alerting. Keep SQLite backups protected until
   the agreed retention period expires.

No production database or Render configuration is changed by this plan.
