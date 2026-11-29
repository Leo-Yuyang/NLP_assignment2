import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODEL = "FacebookAI/roberta-base"
REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"


def main():
    path = snapshot_download(
        repo_id=MODEL,
        revision=REVISION,
        cache_dir=str(ROOT / ".cache/huggingface"),
        token=False,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "vocab.json", "merges.txt",
                        "special_tokens_map.json"],
    )
    required = ["config.json", "model.safetensors", "vocab.json", "merges.txt"]
    for name in required:
        if not (Path(path) / name).is_file():
            raise FileNotFoundError(f"Incomplete model snapshot: {name}")
    print(json.dumps({"model": MODEL, "revision": REVISION, "snapshot": path}, indent=2))


if __name__ == "__main__":
    main()
