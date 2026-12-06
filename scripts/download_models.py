"""Downloads the two pinned models into the HF cache (run at Docker build time)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import snapshot_download  # noqa: E402

from voice_audit.config import load_policy  # noqa: E402

cfg = load_policy().layer2
for repo, rev in ((cfg.nli_model, cfg.nli_revision), (cfg.embed_model, cfg.embed_revision)):
    path = snapshot_download(repo, revision=rev,
                             allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.py",
                                             "sentencepiece*", "spm*", "modules.json", "1_Pooling/*"])
    print(f"{repo}@{rev[:8]} -> {path}")
