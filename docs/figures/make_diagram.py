"""Draw the architecture diagram (docs/assets/architecture-{light,dark}.svg).

Plain SVG, no dependency: edit the boxes below and re-run

    python docs/figures/make_diagram.py
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "docs" / "assets"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"

THEMES = {
    "light": dict(fill="#f6f8fa", stroke="#d0d7de", ink="#1f2328", ink2="#59636e",
                  accent="#0969da", accent_fill="#ddf4ff", frozen="#eaeef2",
                  arrow="#818b98", warm="#bc4c00", warm_fill="#fff1e5"),
    "dark": dict(fill="#151b23", stroke="#3d444d", ink="#f0f6fc", ink2="#9198a1",
                 accent="#4493f8", accent_fill="#0c2d6b", frozen="#212830",
                 arrow="#9198a1", warm="#f0883e", warm_fill="#3d1d00"),
}

W, H = 1000, 350

# (x, y, w, h, kind, lines, n_title_lines)
BOXES = {
    "cams": (20, 40, 140, 100, "plain", ["Front + wrist", "cameras", "640×480 · 30 fps"], 2),
    "enc": (200, 40, 160, 100, "frozen", ["DINOv3 ViT-S/16", "frozen encoder", "196 patches × 384-d"], 2),
    "fus": (400, 40, 160, 100, "learned", ["Cross-attention", "fusion", "wrist ↔ front tokens"], 2),
    "pred": (600, 40, 180, 100, "learned", ["Transformer", "predictor", "(zₜ, aₜ) → ẑₜ₊ₖ"], 2),
    "goal": (20, 215, 140, 95, "plain", ["Goal image", "what the scene", "should look like"], 1),
    "cem": (400, 215, 380, 95, "plan", ["CEM planner",
                                       "sample 1 000 action sequences · roll them out",
                                       "score 1 − cos(ẑ, z_goal) · refit on the top 10 % · ×3"], 1),
    "robot": (820, 215, 160, 95, "plain", ["SO-101 arm", "runs the 1st action,", "then re-plans (MPC)"], 1),
}


def box(t, x, y, w, h, kind, lines, title_lines):
    fill, stroke, dash = t["fill"], t["stroke"], ""
    if kind == "learned":
        fill, stroke = t["accent_fill"], t["accent"]
    elif kind == "frozen":
        fill, dash = t["frozen"], ' stroke-dasharray="5 4"'
    elif kind == "plan":
        fill, stroke = t["warm_fill"], t["warm"]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="1.5"{dash}/>']
    n = len(lines)
    cy = y + h / 2 - (n - 1) * 10
    for i, text in enumerate(lines):
        bold = i < title_lines
        size = 15 if bold else 12.5
        color = t["ink"] if bold else t["ink2"]
        weight = "600" if bold else "400"
        out.append(f'<text x="{x + w / 2}" y="{cy + i * 20 + 5}" text-anchor="middle" '
                   f'font-size="{size}" font-weight="{weight}" fill="{color}">{text}</text>')
    return "\n".join(out)


def arrow(t, pts, label=None, lx=None, ly=None, anchor="middle"):
    d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
    s = (f'<path d="{d}" fill="none" stroke="{t["arrow"]}" stroke-width="1.6" '
         f'marker-end="url(#head)"/>')
    if label:
        s += (f'\n<text x="{lx}" y="{ly}" text-anchor="{anchor}" font-size="12" '
              f'fill="{t["ink2"]}">{label}</text>')
    return s


def render(theme):
    t = THEMES[theme]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="{FONT}" role="img" aria-label="LeWM-Robot architecture: camera images are '
        f'encoded by a frozen DINOv3, fused, and fed to a transformer predictor; a CEM planner '
        f'rolls out candidate action sequences towards a goal image and the SO-101 arm executes '
        f'the first action before re-planning.">',
        f'<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" '
        f'fill="{t["arrow"]}"/></marker></defs>',
        f'<text x="20" y="24" font-size="13" font-weight="600" fill="{t["ink2"]}" '
        f'letter-spacing="0.5">WORLD MODEL — predicts the next latent state</text>',
        f'<text x="20" y="198" font-size="13" font-weight="600" fill="{t["ink2"]}" '
        f'letter-spacing="0.5">PLANNING — searches actions that reach the goal</text>',
    ]
    for x, y, w, h, kind, lines, nt in BOXES.values():
        parts.append(box(t, x, y, w, h, kind, lines, nt))
    # top row
    parts.append(arrow(t, [(160, 90), (198, 90)]))
    parts.append(arrow(t, [(360, 90), (398, 90)]))
    parts.append(arrow(t, [(560, 90), (598, 90)], "zₜ", 579, 82))
    # action into predictor, from the right
    parts.append(arrow(t, [(860, 90), (782, 90)], "action aₜ (6 joints)", 865, 94, "start"))
    # predictor used by CEM for rollouts
    parts.append(arrow(t, [(690, 140), (690, 213)], "rollouts", 698, 182, "start"))
    # goal → CEM (encoded with the same encoder + fusion)
    parts.append(arrow(t, [(160, 262), (398, 262)], "encode → z_goal", 279, 254))
    # CEM → robot
    parts.append(arrow(t, [(780, 262), (818, 262)]))
    # robot → cameras (closed loop)
    parts.append(arrow(t, [(900, 310), (900, 334), (6, 334), (6, 90), (18, 90)],
                       "new camera images, every step", 540, 328))
    # legend
    lx, ly = 600, 24
    parts.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="3" fill="{t["frozen"]}" '
                 f'stroke="{t["stroke"]}" stroke-dasharray="3 2"/>'
                 f'<text x="{lx + 18}" y="{ly}" font-size="12" fill="{t["ink2"]}">frozen</text>')
    parts.append(f'<rect x="{lx + 80}" y="{ly - 10}" width="12" height="12" rx="3" '
                 f'fill="{t["accent_fill"]}" stroke="{t["accent"]}"/>'
                 f'<text x="{lx + 98}" y="{ly}" font-size="12" fill="{t["ink2"]}">trained</text>')
    parts.append(f'<rect x="{lx + 165}" y="{ly - 10}" width="12" height="12" rx="3" '
                 f'fill="{t["warm_fill"]}" stroke="{t["warm"]}"/>'
                 f'<text x="{lx + 183}" y="{ly}" font-size="12" fill="{t["ink2"]}">no learning</text>')
    parts.append("</svg>")
    path = OUT / f"architecture-{theme}.svg"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for th in THEMES:
        render(th)
