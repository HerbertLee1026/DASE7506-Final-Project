#!/bin/bash
set -eu
audit_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=$(cd "$audit_dir/../.." && pwd)
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
export USE_TORCH=0 USE_TF=0
bash "$project_dir/scripts/run" "$audit_dir/audit.py"
python3 -B "$audit_dir/verify_delivery.py" > "$audit_dir/verification.json"
