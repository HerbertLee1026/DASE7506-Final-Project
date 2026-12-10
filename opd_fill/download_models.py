from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parent / "models"
allow = [
    "config.json", "generation_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json",
]
jobs = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", root / "Qwen2.5-0.5B-Instruct"),
    ("Qwen/Qwen2.5-1.5B-Instruct", None, root / "Qwen2.5-1.5B-Instruct"),
]
for repo, rev, dest in jobs:
    weight = dest / "model.safetensors"
    if weight.exists() and weight.stat().st_size > 100_000_000:
        print("have", dest, weight.stat().st_size, flush=True)
        continue
    print("download", repo, rev, flush=True)
    snapshot_download(repo, revision=rev, local_dir=str(dest), allow_patterns=allow)
    print("done", repo, weight.stat().st_size, flush=True)
print("MODELS_DONE", flush=True)
