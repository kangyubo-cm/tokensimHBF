# HBF autonomous campaign control (candidate; manager approval required)

This control release uses no GPT, browser, or external API. It keeps one approved dispatcher alive, invokes the independent result collector, and writes a small JSON/Markdown progress index. The four launch priorities are H100 off → H100 on → B200 off → B200 on. Earlier-wave cases with no resource-admissible pending item do not leave an idle slot when a later wave fits. The existing 50 B200 workers keep their PID, attempt, output and frozen science release.

## Inputs and immutable identity

Render campaign-root/autonomous/supervisor_config.json from the reviewed example. Pin one clean controller release and a clean collector release, the exact immutable 512-case inventory file and its raw SHA256, and the user Python environment. The inventory is only an identity list; current task states come from queue/tasks.sqlite3. If the registry SHA changes during approved pending-only migration, the collector pauses until a new immutable inventory/config is reviewed. The dispatcher remains the sole owner of task admission.

The dispatcher enforces max50, 192 GB aggregate reservation, 48 GB host-available floor, and a 20 GiB home-disk floor. When disk is low it starts no new case, keeps existing workers and raw evidence, and publishes disk_admission=blocked_new_starts_preserve_workers_and_outputs. The supervisor repeats that alert; it does not delete or archive data. Formal stale-event progress only alerts, never auto-kills. Worker failures remain terminal with their original attempts and do not silently retry.

The disk floor does not suppress the lightweight collector: its accepted
receipt is needed before the local archive client can free verified remote
large tables. If metadata cannot be written, it reports an error and preserves
all source data.

The collector interface is:

python -m research.hbf_campaign.autonomous_results --inventory <immutable-inventory> --campaign-root <campaign-root> --report-dir <campaign-root>/reports/autonomous_results --once

It writes automated_independent_review receipts under campaign-root/autonomous/reviews/<run_key>.json and four-wave CSV/JSON/Markdown in reports/autonomous_results. This is machine review, not a claim of individual human review or real-hardware calibration. The local archive client is separate; the supervisor never deletes remote data. Archive receipts are under campaign-root/autonomous/archive_receipts/<run_key>.json. The reviewed local_archive.py client must copy and verify full immutable attempts before releasing only the approved large tables. Its actual free-space check includes the Windows D: backing drive, not only WSL's apparent free bytes.

## User commands after approved installation

Use scripts/campaign/autonomous_service.sh start|status|pause-new|stop|resume. status displays the user service and reports/autonomous_supervisor/progress.md; reports/autonomous_supervisor/latest.json is the machine-readable counterpart. pause-new only stops new scientific admissions while the supervisor, independent review and archive client keep running. Without a contrary approved setting, the reversible new-start deadline is 2026-09-28 10:00 UTC: reaching it leaves existing workers running and keeps collector/archive active. resume clears that deadline/pause and starts the service if stopped. stop halts the supervisor and its verified dispatcher control PID, leaving all workers and attempt directories intact; start re-adopts workers while respecting any deadline. An unexpected supervisor crash leaves a healthy dispatcher alone, and the user service restarts the supervisor. If the dispatcher itself exits, the supervisor starts one replacement only after checking the process identity and flock; the queue adopts living workers and marks dead workers failed without automatically repeating a case.

The user service template explicitly uses KillMode=process and no MemoryMax/CPUQuota on its descendants. Never substitute the systemd default KillMode=control-group: it could signal every worker. Installation requires a manager-approved exact release/config and a rendered unit at ~/.config/systemd/user/hbf-arch-autonomous.service, then systemctl --user daemon-reload and systemctl --user enable --now hbf-arch-autonomous.service. The server has a working systemd user manager but currently Linger=no. For unattended reboot startup, an authorized operator must enable linger for the kyb user; without that, the service starts after the user's next login. Reboot cannot preserve in-memory simulations: the queue records dead attempts as failed, preserves their output, and continues remaining pending cases without automatic retry.

Do not install/enable this candidate, change the live registry, stop the current controller or migrate pending tasks until the manager signs the exact control release and operation. A service stop is a control action and must be reviewed with the exact PID/starttick/flock and worker-preservation receipts.
