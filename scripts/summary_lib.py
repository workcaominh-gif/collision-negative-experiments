"""Draw baseline-vs-variant panels from results/results.json (matplotlib only)."""
import json
import math

GREY, GOOD, BAD = "#8a8f98", "#2f6fdb", "#d6453d"


def load(path):
    with open(path) as f:
        data = json.load(f)
    for p in data["panels"]:
        assert len(p["bars"]) >= 2, f"panel {p['id']} needs a reference and at least one variant"
        for b in p["bars"]:
            assert isinstance(b["value"], (int, float)), f"panel {p['id']}: non-numeric value"
    return data


def bar_colors(panel):
    ref = panel["bars"][0]["value"]
    hib = panel.get("higher_is_better", True)
    cols = [GREY]
    for b in panel["bars"][1:]:
        better = b["value"] > ref if hib else b["value"] < ref
        cols.append(GOOD if better else BAD)
    return cols


def fmt(v):
    return f"{v:.4g}" if abs(v) < 10 else f"{v:.1f}".rstrip("0").rstrip(".")


def draw_panel(ax, panel, grow=1.0, title_size=9):
    vals = [b["value"] for b in panel["bars"]]
    top = max(vals) * 1.25
    xs = range(len(vals))
    ax.bar(xs, [v * grow for v in vals], color=bar_colors(panel), width=0.62)
    for x, v in zip(xs, vals):
        if grow >= 0.999:
            ax.text(x, v + top * 0.02, fmt(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b["label"] for b in panel["bars"]], fontsize=7)
    ax.set_ylim(0, top)
    ax.set_title(panel["experiment"], fontsize=title_size, loc="left", fontweight="bold")
    ax.set_ylabel(panel["metric"], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def summary_figure(data, ncols=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = data["panels"]
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows))
    axes = axes.ravel()
    for ax, p in zip(axes, panels):
        draw_panel(ax, p)
        ax.text(0.0, -0.36, p.get("note", ""), transform=ax.transAxes, fontsize=6.5, va="top", wrap=True)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(data.get("title", ""), fontsize=13, fontweight="bold")
    fig.text(0.5, 0.005, "grey = reference, blue = better than reference, red = worse. Bars start at zero.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96), h_pad=3.5)
    return fig
