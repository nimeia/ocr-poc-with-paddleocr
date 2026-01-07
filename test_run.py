import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "test.json"

cmd = [sys.executable, str(ROOT / "ocr_poc.py"), "run", "--in", str(ROOT / "samples" / "test.png"), "--out", str(OUT), "--lang", "eng+chi_sim"]
print("Running:", " ".join(cmd))
p = subprocess.run(cmd, capture_output=True, text=True)
print(p.stdout)
print(p.stderr)
if p.returncode != 0:
    raise SystemExit(f"Command failed with code {p.returncode}")

if not OUT.exists():
    raise AssertionError("Output JSON not created")

data = json.loads(OUT.read_text(encoding="utf-8"))
for k in ["file", "meta", "timing_ms", "engine", "blocks", "text", "errors", "diagnostics"]:
    assert k in data, f"Missing key: {k}"

assert "total" in data["timing_ms"], "Missing timing_ms.total"
assert isinstance(data["blocks"], list), "blocks must be list"
assert isinstance(data["errors"], list), "errors must be list"
print("Schema OK. blocks:", len(data["blocks"]), "errors:", len(data["errors"]))
