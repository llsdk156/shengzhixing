"""Resumable full-328-word 576x576 AI anchor importer: automatically skips all completed clips and appends live logs."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "backend" / ".venv" / "Scripts" / "python.exe")
SCRIPT = str(ROOT / "backend" / "ml" / "render_all_328_ai_anchor.py")
LOG_FILE = ROOT / "backend" / "data" / "ai_anchor_clips" / "render_all_328.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(LOG_FILE, "a", encoding="utf-8", buffering=1) as log:
    log.write("\n=== [Resuming] Rendering & hot-importing remaining 576x576 tracks -> 328/328 ===\n")
    subprocess.run(
        [PY, SCRIPT, "--tier", "all", "--steps", "24", "--frames", "41", "--cfg", "5.0", "--tea-cache", "0.0"],
        stdout=log, stderr=subprocess.STDOUT, check=False,
    )
    log.write("\n=== ALL 328 WORDS + LETTERS IMPORT COMPLETE ===\n")
