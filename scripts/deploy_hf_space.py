"""Publish the web UI to a Hugging Face Space (Docker SDK).

    python scripts/deploy_hf_space.py https://huggingface.co/spaces/<user>/<space>

What it does
  * snapshots the repo's files (tracked + new, minus everything .gitignore'd -> never .env)
  * adds the Space front-matter README and turns the image's default command into the web UI
    (port 7860, writable dirs for the non-root user HF runs containers as)
  * force-pushes that snapshot to the Space repo (you authenticate with your HF access token)

Groq keys are NOT shipped: add GROQ_API_KEY, GROQ_API_KEY_2, ... as Secrets in the Space
settings. Without them the app runs offline (unclear cases -> NEEDS_REVIEW).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Voice Agent Safety Auditor
emoji: 🛡️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Audit AI voice-agent calls against 11 safety rules
---

# AI Voice Agent Safety & Invariant Verification

Paste a call transcript (`Agent: …` / `Customer: …`) and get one verdict: FAIL / WARN /
NEEDS_REVIEW / PASS, with the rule, severity, quoted evidence and the layer that caught it.

Source code, tests and write-up: {github}
"""

SPACE_DOCKER_TAIL = """
# ---- Hugging Face Space: serve the web UI ------------------------------------------
# HF runs the container as uid 1000: create that user (torch needs a passwd entry) and own the app
RUN useradd -m -u 1000 user && chown -R user /app /opt/hf
USER user
ENV HOME=/home/user
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "7860", \\
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
"""


def stage(dest: Path, github: str) -> None:
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    for f in files:
        src = ROOT / f
        if src.is_file():
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / f)
    (dest / "README.md").write_text(SPACE_README.format(github=github), encoding="utf-8", newline="\n")
    df = dest / "Dockerfile"
    df.write_text(df.read_text(encoding="utf-8") + SPACE_DOCKER_TAIL, encoding="utf-8", newline="\n")


def main() -> None:
    if len(sys.argv) < 2 or "huggingface.co/spaces/" not in sys.argv[1]:
        sys.exit(__doc__)
    space = sys.argv[1].rstrip("/")
    github = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip().removesuffix(".git") or "(see GitHub)"
    if "--stage-only" in sys.argv:          # build the snapshot locally, e.g. to test the image
        out = ROOT / "outputs_space"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        stage(out, github)
        print(f"staged in {out}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        stage(d, github)
        git = lambda *a: subprocess.run(["git", *a], cwd=d, check=True)  # noqa: E731
        git("init", "-q", "-b", "main")
        git("add", "-A")
        git("commit", "-q", "-m", "Deploy web UI")
        git("push", "--force", space, "main")
    print(f"pushed -> {space}  (build log: {space}?logs=build)")


if __name__ == "__main__":
    main()
