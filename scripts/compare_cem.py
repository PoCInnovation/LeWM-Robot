"""
Compare deux évaluations du CEM (sorties de 08) départ par départ.

Les deux runs doivent porter sur les mêmes départs (même seed de config,
même horizon et même goal) : 08 enregistre par départ l'action planifiée[0],
l'action de la démo et les erreurs (bloc per_start).

    diff_ratio : ratio(A) − ratio(B) sur la 1re action, avec IC 95 % par
                 bootstrap APPARIÉ (mêmes départs tirés pour A et B) — bien
                 plus serré que la comparaison des deux IC séparés
    plan_gap   : |plan_A[0] − plan_B[0]| moyen (espace normalisé, 1 = un σ)
    gap_vs_demo : plan_gap / erreur moyenne de A contre la démo
    --floor C  : même config que A, autre seed du CEM → plan_gap(A, C) =
                 plancher de bruit ; plan_gap(A, B) à ce niveau = A et B
                 rendent le même plan

Usage:
    python scripts/compare_cem.py A/cem_eval.json B/cem_eval.json [--floor C/cem_eval.json]
"""

import sys
import json
import argparse
from pathlib import Path

import torch


def load(path: str) -> dict:
    with open(path) as f:
        r = json.load(f)
    if "per_start" not in r:
        sys.exit(f"[ERREUR] {path} sans per_start : relancer 08 (version qui l'enregistre).")
    return r


def aligned(a: dict, b: dict) -> tuple:
    ka = [(s["episode"], s["frame"]) for s in a["per_start"]]
    kb = [(s["episode"], s["frame"]) for s in b["per_start"]]
    if ka != kb:
        sys.exit("[ERREUR] départs différents : même config, horizon et goal requis.")
    return a["per_start"], b["per_start"]


def paired_diff(sa: list, sb: list, n_boot: int = 4000) -> dict:
    ma = torch.tensor([s["mae_first"] for s in sa])
    mb = torch.tensor([s["mae_first"] for s in sb])
    base = torch.tensor([s["base_first"] for s in sa])
    gen = torch.Generator().manual_seed(0)
    pick = torch.randint(0, len(ma), (n_boot, len(ma)), generator=gen)
    diffs = (ma[pick].mean(1) - mb[pick].mean(1)) / base[pick].mean(1)
    return {"diff_ratio": float((ma.mean() - mb.mean()) / base.mean()),
            "diff_ratio_ci95": [float(diffs.quantile(0.025)), float(diffs.quantile(0.975))]}


def plan_gap(sa: list, sb: list) -> float:
    pa = torch.tensor([s["plan_first"] for s in sa])
    pb = torch.tensor([s["plan_first"] for s in sb])
    return float((pa - pb).abs().mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--floor", default=None,
                        help="Même config que A, autre --seed : plancher de bruit des plans")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    a, b = load(args.a), load(args.b)
    sa, sb = aligned(a, b)
    out = {"a": args.a, "b": args.b, "n_starts": len(sa),
           "ratio_a": a["mae_first_ratio"], "ratio_b": b["mae_first_ratio"],
           **paired_diff(sa, sb), "plan_gap": plan_gap(sa, sb)}
    err_a = sum(s["mae_first"] for s in sa) / len(sa)
    out["gap_vs_demo"] = out["plan_gap"] / err_a
    print(f"A {a['name']} ({Path(args.a).parent.name}) : ratio {out['ratio_a']:.4f}")
    print(f"B {b['name']} ({Path(args.b).parent.name}) : ratio {out['ratio_b']:.4f}")
    lo, hi = out["diff_ratio_ci95"]
    print(f"A − B : {out['diff_ratio']:+.4f}  IC 95 % apparié [{lo:+.4f} ; {hi:+.4f}]"
          + ("  (non significatif)" if lo <= 0 <= hi else ""))
    print(f"écart des plans |A − B| (1re action) : {out['plan_gap']:.4f}  "
          f"({out['gap_vs_demo']:.2f} × l'erreur de A contre la démo)")
    if args.floor:
        c = load(args.floor)
        _, sc = aligned(a, c)
        out["floor_gap"] = plan_gap(sa, sc)
        out["gap_vs_floor"] = out["plan_gap"] / max(out["floor_gap"], 1e-12)
        print(f"plancher (A, autre seed) : {out['floor_gap']:.4f}  →  écart A/B = "
              f"{out['gap_vs_floor']:.2f} × le plancher")
    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
