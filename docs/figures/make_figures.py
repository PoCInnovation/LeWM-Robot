"""Regenerate the result charts used in the README and the docs.

Every number is read from the campaign outputs committed under
``results/campaign/`` — nothing is typed by hand. Each chart is written twice
(``*-light.svg`` / ``*-dark.svg``) so GitHub can pick the one matching the
reader's theme through ``<picture>``.

    python docs/figures/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "campaign"
OUT = ROOT / "docs" / "assets"

# Palette (validated for colour-vision deficiency on both surfaces).
THEMES = {
    "light": dict(ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", neutral="#8a8a8a"),
    "dark": dict(ink="#efefef", ink2="#9c9c9c", grid="#30363d", axis="#484f58",
                 s1="#338ced", s2="#e76624", neutral="#8b949e"),
}
FONT = ["Roboto", "DejaVu Sans", "sans-serif"]


def _style(ax, t):
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=10, length=0, pad=6)
    ax.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _header(fig, t, title, subtitle):
    fig.text(0.02, 0.965, title, color=t["ink"], fontsize=13, fontweight="medium",
             va="top", ha="left")
    fig.text(0.02, 0.885, subtitle, color=t["ink2"], fontsize=9.5, va="top", ha="left")


def _save(fig, name, theme):
    path = OUT / f"{name}-{theme}.svg"
    fig.savefig(path, transparent=True, metadata={"Date": None})
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


# ── 1. Does the predictor use the action? (horizon sweep, c6) ───────────
def horizon_chart(theme):
    t = THEMES[theme]
    data = json.loads((RES / "c6_residual" / "sensitivity_horizons.json").read_text())
    series = [("abs1e-4", "Absolute output", t["s1"]),
              ("res1e-4", "Residual output", t["s2"])]
    fig = plt.figure(figsize=(5.2, 3.5))
    ax = fig.add_axes([0.10, 0.15, 0.62, 0.62])
    _style(ax, t)
    for key, label, color in series:
        hs = sorted(int(h) for h in data[key]["horizons"])
        ys = [data[key]["horizons"][str(h)]["elite_hit"] for h in hs]
        ax.plot(hs, ys, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="none", solid_capstyle="round")
        ax.annotate(f"{label}\n{ys[-1]:.0%} at H={hs[-1]}", (hs[-1], ys[-1]),
                    xytext=(10, 0), textcoords="offset points", va="center",
                    color=t["ink"], fontsize=10)
    chance = data[series[0][0]]["elite_chance"]
    ax.axhline(chance, color=t["neutral"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate(f"chance ({chance:.0%})", (20, chance), xytext=(12, 0),
                textcoords="offset points", va="center", color=t["ink2"], fontsize=9)
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 4, 8, 12, 16, 20])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("planning horizon H (steps)", color=t["ink2"], fontsize=9)
    _header(fig, t, "Real action sequence ranked in the top 10 % of candidates",
            "Played sequence vs 64 real sequences from other starts · 128 val. starts · c6")
    _save(fig, "results-action-ranking", theme)


# ── 2. Planner quality vs a random-cost control (CEM, c6) ───────────────
def cem_chart(theme):
    t = THEMES[theme]
    base = RES / "c6_residual"
    runs = [
        ("Random cost (control)", base / "D_random_abs/it3-N1000-random-H10", True),
        ("Residual output, lr 1e-4", base / "D_cem/L6-wd0.01-do0.1-lr0.0001-res/it3-N1000-cosine-H10", False),
        ("Residual output, lr 3e-4", base / "D_cem/L6-wd0.01-do0.1-lr0.0003-res/it3-N1000-cosine-H10", False),
        ("Absolute output, lr 3e-4", base / "D_cem/L6-wd0.01-do0.1-lr0.0003-abs/it3-N1000-cosine-H10", False),
        ("Absolute output, lr 1e-4", base / "D_cem/L6-wd0.01-do0.1-lr0.0001-abs/it3-N1000-cosine-H10", False),
    ]
    fig = plt.figure(figsize=(5.2, 3.5))
    ax = fig.add_axes([0.40, 0.15, 0.50, 0.62])
    _style(ax, t)
    ax.grid(True, axis="x", color=t["grid"], linewidth=0.8)
    ax.grid(False, axis="y")
    for i, (label, path, is_ctrl) in enumerate(runs):
        e = json.loads((path / "cem_eval.json").read_text())
        r, (lo, hi) = e["mae_first_ratio"], e["mae_first_ratio_ci95"]
        c = t["neutral"] if is_ctrl else t["s1"]
        ax.plot([lo, hi], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.plot([r], [i], "o", color=c, markersize=7, markeredgecolor="none")
        ax.annotate(f"{r:.3f}", (hi, i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=t["ink"], fontsize=10)
    ax.axvline(1.0, color=t["axis"], linewidth=1.2)
    ax.annotate("mean action", (1.0, len(runs) - 0.45), xytext=(4, 0),
                textcoords="offset points", va="center", color=t["ink2"], fontsize=8.5)
    ax.set_ylim(-0.6, len(runs) - 0.3)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([r[0] for r in runs], color=t["ink"], fontsize=10)
    ax.set_xlim(0.85, 1.15)
    ax.set_xlabel("error of the 1st planned action ÷ error of the mean action\n"
                  "(lower is better · dot = mean · bar = 95 % bootstrap CI)",
                  color=t["ink2"], fontsize=8.5)
    _header(fig, t, "Offline planning error of the CEM planner",
            "Horizon 10 · 1000 candidates × 3 iterations · 128 validation starts · campaign c6")
    _save(fig, "results-planner", theme)


# ── 3. Multi-camera fusion strategies (c1) ──────────────────────────────
def fusion_chart(theme):
    t = THEMES[theme]
    d = json.loads((RES / "c1" / "fusion_comparison.json").read_text())
    names = {"cross_attn_bd": "Bidirectional cross-attention", "concat": "Concatenation",
             "concat_view": "Concat + view embedding", "late_cls": "Late fusion (pooled)"}
    rows = sorted(d.items(), key=lambda kv: kv[1]["best_val_mae"], reverse=True)
    fig = plt.figure(figsize=(5.2, 3.0))
    ax = fig.add_axes([0.42, 0.17, 0.46, 0.56])
    _style(ax, t)
    ax.grid(True, axis="x", color=t["grid"], linewidth=0.8)
    ax.grid(False, axis="y")
    best = min(v["best_val_mae"] for _, v in rows)
    for i, (k, v) in enumerate(rows):
        x = v["best_val_mae"]
        ax.barh(i, x, height=0.55, color=t["s1"] if x == best else t["neutral"])
        ax.annotate(f"{x:.3f}", (x, i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=t["ink"], fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([names.get(k, k) for k, _ in rows], color=t["ink"], fontsize=10)
    ax.set_xlim(0, 0.22)
    ax.set_xlabel("MLP action-probe MAE (joint std units · lower is better)",
                  color=t["ink2"], fontsize=8.5)
    _header(fig, t, "Fusing the wrist and front cameras",
            "Best validation error over 30 epochs · duck_dataset_v3 · campaign c1")
    _save(fig, "results-fusion", theme)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": FONT, "svg.fonttype": "path",
                         "svg.hashsalt": "lewm-robot"})
    OUT.mkdir(parents=True, exist_ok=True)
    for th in THEMES:
        horizon_chart(th)
        cem_chart(th)
        fusion_chart(th)
