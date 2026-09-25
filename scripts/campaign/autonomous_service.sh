#!/usr/bin/env bash
set -euo pipefail
unit=hbf-arch-autonomous.service
root="/home/kyb/HBFidea/campaigns/hbf_arch_v1"
if [[ "$#" -eq 0 ]]; then command=status; else command="$1"; fi
case "$command" in
  start|resume)
    systemctl --user start "$unit"
    systemctl --user is-active "$unit"
    ;;
  status)
    systemctl --user status --no-pager "$unit" || true
    if [[ -f "$root/reports/autonomous_supervisor/progress.md" ]]; then
      cat "$root/reports/autonomous_supervisor/progress.md"
    fi
    ;;
  stop)
    # The unit uses KillMode=process; the supervisor stops only its dispatcher.
    systemctl --user stop "$unit"
    systemctl --user is-active "$unit" || true
    ;;
  *)
    echo "usage: $0 {start|status|stop|resume}" >&2
    exit 2
    ;;
esac
