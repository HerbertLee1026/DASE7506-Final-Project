"""Download the MATH test split and write one JSON object per problem."""
import json
from pathlib import Path

from huggingface_hub import snapshot_download

dest = Path(__file__).resolve().parent / "data" / "hendrycks_math"
print("download EleutherAI/hendrycks_math test split", flush=True)
snapshot_download(
    "EleutherAI/hendrycks_math",
    repo_type="dataset",
    local_dir=str(dest),
    allow_patterns=["*/test-*"],
)
print("files", sorted(p.name for p in dest.rglob("test-*")), flush=True)
print("MATH_FILES_DONE", flush=True)
