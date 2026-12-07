"""python scripts/make_video.py [results.json] [out.mp4]  -> animated chart video (bars grow, one scene per panel). Needs ffmpeg on PATH."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import summary_lib as L

src = sys.argv[1] if len(sys.argv) > 1 else "results/results.json"
dst = sys.argv[2] if len(sys.argv) > 2 else "media/demo.mp4"
data = L.load(src)
FPS, GROW, HOLD = 24, 14, 38          # frames: bars grow, then hold with value labels
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=100)
Path(dst).parent.mkdir(parents=True, exist_ok=True)
w = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26"])
with w.saving(fig, dst, 100):
    for p in data["panels"]:
        for f in range(GROW + HOLD):
            ax.clear()
            g = min(1.0, (f + 1) / GROW)
            g = 1 - (1 - g) ** 3
            L.draw_panel(ax, p, grow=g if f < GROW else 1.0, title_size=12)
            ax.set_ylabel(p["metric"], fontsize=9)
            ax.text(0.0, -0.22, p.get("note", ""), transform=ax.transAxes, fontsize=9, va="top")
            fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.30)
            w.grab_frame()
print("wrote", dst)
