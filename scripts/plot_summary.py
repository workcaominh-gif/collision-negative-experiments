"""python scripts/plot_summary.py [results.json] [out.png]  -> summary chart of every experiment vs its reference."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import summary_lib as L

src = sys.argv[1] if len(sys.argv) > 1 else "results/results.json"
dst = sys.argv[2] if len(sys.argv) > 2 else "media/summary.png"
fig = L.summary_figure(L.load(src))
Path(dst).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(dst, dpi=110)
print("wrote", dst)
