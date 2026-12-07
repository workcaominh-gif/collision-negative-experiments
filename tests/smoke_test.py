"""Synthetic smoke test: build a results.json from made-up numbers, regenerate the chart, check the output.
Also validates the real results/results.json. No data, no GPU. Run: python tests/smoke_test.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import summary_lib as L

synthetic = {"title": "synthetic", "panels": [
    {"id": "s1", "experiment": "S1", "metric": "m", "higher_is_better": True,
     "bars": [{"label": "ref", "value": 0.5}, {"label": "better", "value": 0.6}, {"label": "worse", "value": 0.4}]},
    {"id": "s2", "experiment": "S2", "metric": "false alarms", "higher_is_better": False,
     "bars": [{"label": "ref", "value": 10}, {"label": "up", "value": 30}]}]}
assert L.bar_colors(synthetic["panels"][0]) == [L.GREY, L.GOOD, L.BAD]
assert L.bar_colors(synthetic["panels"][1]) == [L.GREY, L.BAD]

with tempfile.TemporaryDirectory() as d:
    j, png = Path(d) / "results.json", Path(d) / "chart.png"
    j.write_text(json.dumps(synthetic))
    subprocess.run([sys.executable, str(ROOT / "scripts/plot_summary.py"), str(j), str(png)], check=True)
    assert png.stat().st_size > 5000, "chart not written"

real = L.load(ROOT / "results/results.json")
print("synthetic chart ok; real results.json ok:", len(real["panels"]), "panels")
