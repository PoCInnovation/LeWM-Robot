"""
Sensibilité du predictor à l'action : même état, N actions différentes,
dispersion des z_{t+1} prédits. Sans entraînement, tourne sur CPU.

Le CEM ne peut choisir une action que si le predictor prédit des futurs
différents pour des actions différentes. Pour chaque état z_t (épisodes de
val) :
    - actions candidates = N actions réelles tirées sur d'autres paires
      (plausibles, dans la distribution du dataset), + l'action jouée
    - ẑ_a = predictor(z_t, a) pour chacune

Métriques (MSE dans l'espace latent fusionné, moyennes sur les états) :
    spread_ratio     : variance de ẑ entre actions / changement réel
                       |z_{t+1} − z_t|² — part du mouvement d'un pas que
                       l'action peut moduler (0 = action ignorée)
    spread_vs_error  : même variance / erreur de prédiction avec la bonne
                       action. ≪ 1 : l'effet de l'action est noyé dans
                       l'erreur du modèle, le CEM ne peut pas départager
    shuffled_ratio   : erreur avec une action d'une autre paire / erreur avec
                       la bonne (1 = action ignorée)
    true_rank        : part des candidates qui prédisent MIEUX z_{t+1} que la
                       bonne action (0 = la bonne est la meilleure, 0,5 = hasard)
    top1             : la bonne action est la plus proche (hasard : 1/(N+1))
    *_moving         : mêmes rapports sur les 10 % de patches qui changent le
                       plus entre t et t+1 (bras, objet) — le fond immobile
                       domine sinon les moyennes
    joint_effect     : par articulation, |ẑ(a_j + 1σ) − ẑ(a_j − 1σ)|² / changement
                       réel (autres articulations = action jouée)

Mêmes états et mêmes candidates pour tous les checkpoints (même seed) :
les chiffres se comparent directement.

Usage:
    python scripts/10_action_sensitivity.py --encoded-data results/encoded/encoded_data.pt \\
        --predictor-ckpt results/campaign/c3_sim/best_predictor.pt \\
                         results/campaign/c3_sim/best_predictor_real.pt \\
                         results/campaign/c3_real/best_predictor.pt \\
        --labels simu LoRA reel [--split all] [--output results/action_sensitivity.json]
    --split val (défaut) : épisodes de val du split de 04 (fichier complet) ;
    --split all : tout le fichier (déjà restreint aux épisodes de val, 02 --episodes).
"""

import sys
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.checkpoint import load_world_model
from src.config import load_config
from src.data import split_train_val
from src.latents import LatentPairs, frameskip_pairs, load_encoded

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
          "wrist_roll", "gripper")


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


@torch.no_grad()
def measure(ckpt: Path, encoded: dict, split: str, cfg: dict, n_states: int,
            n_actions: int, seed: int, device: str) -> dict:
    predictor, fusion, meta = load_world_model(ckpt, device)
    stats = meta["action_stats"]
    if stats is None:
        sys.exit(f"[ERREUR] {ckpt} sans action_stats : réentraîner 04.")
    data = frameskip_pairs(encoded, meta["frameskip"])
    if split == "val":
        _, rows = split_train_val(data, seed=cfg["seed"], val_fraction=float(
            cfg.get("dataset", {}).get("val_fraction", 0.2)))
    else:
        rows = torch.arange(len(data["action"]))
    latents = LatentPairs(data, device, device, verbose=False)
    latents.normalize_actions(stats)

    g = torch.Generator().manual_seed(seed)
    pos = torch.randperm(len(rows), generator=g)[:n_states]
    states = rows[pos]
    # candidates : autres paires que l'état lui-même (décalage de 1 à len − 1)
    shift = torch.randint(1, len(rows), (len(states), n_actions), generator=g)
    cands = rows[(pos.unsqueeze(1) + shift) % len(rows)]
    _, _, all_actions = latents.fetch_t(rows)
    a_mean = all_actions.mean(0)

    acc = {k: [] for k in ("spread", "change", "err_true", "err_shuffled",
                           "spread_m", "change_m", "err_true_m", "true_effect",
                           "rank", "top1")}
    joint = [[] for _ in MOTORS]
    for s, c in zip(states.tolist(), cands):
        zw, zg, zw1, zg1, a_true = latents.fetch(torch.tensor([s]))
        z_t, z_t1 = fusion(zw, zg), fusion(zw1, zg1)                 # (1, N, D)
        _, _, a_c = latents.fetch_t(c)
        acts = torch.cat([a_true, a_c, a_mean.unsqueeze(0)])          # vraie, N, moyenne
        pred = predictor(z_t.expand(len(acts), -1, -1).contiguous(), acts)
        p_true, p_c, p_mean = pred[0], pred[1:-1], pred[-1]
        delta = ((z_t1 - z_t) ** 2)[0]                                # (N, D)
        moving = delta.mean(-1) >= delta.mean(-1).quantile(0.9)      # patches qui bougent
        var = p_c.var(0, unbiased=False)                              # (N, D)
        err_c = ((p_c - z_t1) ** 2).mean((1, 2))
        err_t = ((p_true - z_t1[0]) ** 2).mean()
        acc["spread"].append(var.mean()); acc["change"].append(delta.mean())
        acc["err_true"].append(err_t); acc["err_shuffled"].append(err_c.mean())
        acc["spread_m"].append(var[moving].mean()); acc["change_m"].append(delta[moving].mean())
        acc["err_true_m"].append(((p_true - z_t1[0]) ** 2)[moving].mean())
        acc["true_effect"].append(((p_true - p_mean) ** 2).mean())
        # égalités (action ignorée) : moitié pour le rang, échec pour le top-1
        acc["rank"].append(((err_c < err_t).float() + 0.5 * (err_c == err_t).float()).mean())
        acc["top1"].append((err_c > err_t).all().float())
        pm = a_true.repeat(2 * len(MOTORS), 1)
        for j in range(len(MOTORS)):
            pm[2 * j, j] += 1.0
            pm[2 * j + 1, j] -= 1.0
        pj = predictor(z_t.expand(len(pm), -1, -1).contiguous(), pm)
        for j in range(len(MOTORS)):
            joint[j].append(((pj[2 * j] - pj[2 * j + 1]) ** 2).mean())

    m = {k: float(torch.stack(v).mean()) for k, v in acc.items()}
    return {
        "checkpoint": str(ckpt), "frameskip": meta["frameskip"],
        "action_mode": stats.mode, "has_lora": meta["has_lora"],
        "n_states": len(states), "n_actions": n_actions,
        "spread_ratio": m["spread"] / m["change"],
        "spread_vs_error": m["spread"] / m["err_true"],
        "spread_ratio_moving": m["spread_m"] / m["change_m"],
        "spread_vs_error_moving": m["spread_m"] / m["err_true_m"],
        "true_effect_ratio": m["true_effect"] / m["change"],
        "shuffled_ratio": m["err_shuffled"] / m["err_true"],
        "one_step_ratio": m["err_true"] / m["change"],
        "true_rank": m["rank"], "top1": m["top1"], "top1_chance": 1 / (n_actions + 1),
        "joint_effect": {mo: float(torch.stack(v).mean()) / m["change"]
                         for mo, v in zip(MOTORS, joint)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--encoded-data", default=None, help="Défaut : paths.encoded_data")
    parser.add_argument("--predictor-ckpt", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--split", default="val", choices=["val", "all"])
    parser.add_argument("--n-states", type=int, default=128)
    parser.add_argument("--n-actions", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/action_sensitivity.json")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    labels = args.labels or [Path(p).parent.name + "/" + Path(p).stem
                             for p in args.predictor_ckpt]
    if len(labels) != len(args.predictor_ckpt):
        sys.exit("[ERREUR] autant de --labels que de --predictor-ckpt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoded = load_encoded(resolve(args.encoded_data or cfg["paths"]["encoded_data"]))

    results = {}
    for label, ckpt in zip(labels, args.predictor_ckpt):
        results[label] = r = measure(resolve(ckpt), encoded, args.split, cfg,
                                     args.n_states, args.n_actions, args.seed, device)
        print(f"[Sensibilité] {label:>10} : dispersion/changement {r['spread_ratio']:.4f} "
              f"(patches mobiles {r['spread_ratio_moving']:.4f})  dispersion/erreur "
              f"{r['spread_vs_error']:.3f}  erreur action mélangée/bonne "
              f"{r['shuffled_ratio']:.3f}  rang de la bonne action {r['true_rank']:.3f} "
              f"(hasard 0,5)  top-1 {r['top1']:.3f} (hasard {r['top1_chance']:.3f})")
        print("             effet par articulation (±1σ) / changement : "
              + "  ".join(f"{k} {v:.4f}" for k, v in r["joint_effect"].items()))
    out = resolve(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Sensibilité] → {out}")


if __name__ == "__main__":
    main()
