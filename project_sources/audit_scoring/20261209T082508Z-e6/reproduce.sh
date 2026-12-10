#!/usr/bin/env bash
set -euo pipefail
audit_dir="$(cd "$(dirname "$0")" && pwd)"
project_dir="$(cd "$audit_dir/../.." && pwd)"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd "$project_dir"
for script in check.py build_fix.py; do
    log_name="${script%.py}"
    if [[ "$script" == check.py ]]; then log_name=test_before; fi
    bash scripts/run "$audit_dir/$script" > "$audit_dir/$log_name.log" 2>&1
done
bash scripts/run "$audit_dir/check.py" --fixed > "$audit_dir/test_after.log" 2>&1
for script in adapter_checks training impact handoff erratum make_report verify_delivery; do
    bash scripts/run "$audit_dir/$script.py" > "$audit_dir/$script.log" 2>&1
done
printf '%s\n' "$audit_dir/audit_report.md"

