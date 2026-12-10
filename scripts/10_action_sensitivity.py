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

--horizons 1,2,4,8 : la même question sur H pas, comme le planner sans le
planner. Candidates = séquences de H actions réelles prises sur d'autres
départs, + la séquence jouée ; chaque séquence est déroulée par le predictor
et classée par le coût du CEM (1 − cosinus) contre la vraie frame z_{t+H}.
Mêmes états pour tous les H (départs valides jusqu'au plus grand H).
    true_rank   : part des candidates mieux classées que la séquence jouée
    elite_hit   : la séquence jouée tombe dans les élites du CEM (rang <
                  n_elites / n_samples) — ce dont le CEM a besoin
    top1        : la séquence jouée est la mieux classée
    spread_vs_error : variance des ẑ_{t+H} entre séquences / erreur avec la
                  séquence jouée (MSE)
    cost_true / cost_identity : coût de la séquence jouée, et de « rien ne
                  bouge » (z_t) contre z_{t+H}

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


def chains(data: dict, rows: torch.Tensor, length: int, stride: int) -> list:
    """Départs dont les `length` paires t, t+s, ... sont toutes dans `rows`
    et dans le même épisode : listes de `length` lignes."""
    episode = torch.as_tensor(data["episode_idx"])
    frame = torch.as_tensor(data["frame_idx"])
    row_of = {}
    for r in rows.tolist():
        row_of.setdefault((int(episode[r]), int(frame[r])), r)
    out = []
    for (ep, f), r in sorted(row_of.items()):
        chain = [row_of.get((ep, f + k * stride)) for k in range(length)]
        if all(x is not None for x in chain):
            out.append(chain)
    return out


def cosine_cost(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Coût du CEM (cosine) : 1 − cos(ẑ, z) sur l'image aplatie. pred (n, N, D)."""
    return 1 - torch.nn.functional.cosine_similarity(
        pred.reshape(len(pred), -1).float(), target.reshape(1, -1).float(), dim=-1)


@torch.no_grad()
def measure_horizons(ckpt: Path, encoded: dict, split: str, cfg: dict, horizons: list,
                     n_states: int, n_actions: int, seed: int, device: str,
                     elite_fraction: float) -> dict:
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

    h_max = max(horizons)
    starts = chains(data, rows, h_max, meta["frameskip"])
    if len(starts) < 2:
        sys.exit(f"[ERREUR] moins de 2 départs avec {h_max} pas dans les épisodes.")
    g = torch.Generator().manual_seed(seed)
    pos = torch.randperm(len(starts), generator=g)[:n_states]
    shift = torch.randint(1, len(starts), (len(pos), n_actions), generator=g)
    acc = {h: {k: [] for k in ("rank", "elite", "top1", "spread", "err",
                                "cost_true", "cost_identity")} for h in horizons}
    for p, sh in zip(pos.tolist(), shift):
        chain = starts[p]
        zw, zg, zw1, zg1, a_true = latents.fetch(torch.tensor(chain))
        z_t = fusion(zw[:1], zg[:1])                                   # (1, N, D)
        seqs = [a_true]
        for q in ((p + sh) % len(starts)).tolist():
            _, _, a_q = latents.fetch_t(torch.tensor(starts[q]))
            seqs.append(a_q)
        seqs = torch.stack(seqs)                                       # (1+n, H, A)
        z = z_t.expand(len(seqs), -1, -1).contiguous()
        for k in range(h_max):
            z = predictor(z, seqs[:, k])
            h = k + 1
            if h not in acc:
                continue
            target = fusion(zw1[k:k + 1], zg1[k:k + 1])[0]            # z_{t+h}
            cost = cosine_cost(z, target)
            c_true, c_c = cost[0], cost[1:]
            rank = ((c_c < c_true).float() + 0.5 * (c_c == c_true).float()).mean()
            a = acc[h]
            a["rank"].append(rank)
            a["elite"].append((rank < elite_fraction).float())
            a["top1"].append((c_c > c_true).all().float())
            a["spread"].append(z[1:].float().var(0, unbiased=False).mean())
            a["err"].append(((z[0].float() - target.float()) ** 2).mean())
            a["cost_true"].append(c_true)
            a["cost_identity"].append(cosine_cost(z_t, target)[0])
    out = {}
    for h in horizons:
        m = {k: float(torch.stack(v).mean()) for k, v in acc[h].items()}
        out[str(h)] = {"true_rank": m["rank"], "elite_hit": m["elite"], "top1": m["top1"],
                       "spread_vs_error": m["spread"] / m["err"],
                       "cost_true": m["cost_true"], "cost_identity": m["cost_identity"]}
    return {"checkpoint": str(ckpt), "frameskip": meta["frameskip"],
            "action_mode": stats.mode, "n_states": len(pos), "n_actions": n_actions,
            "elite_fraction": elite_fraction, "top1_chance": 1 / (n_actions + 1),
            "elite_chance": elite_fraction, "horizons": out}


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
    parser.add_argument("--horizons", default=None,
                        help="Balayage d'horizon (ex. 1,2,4,8,12,16,20) au lieu de la "
                             "mesure à un pas")
    parser.add_argument("--n-samples", type=int, default=1000,
                        help="Réglage du CEM visé : seuil des élites = n_elites / n_samples")
    parser.add_argument("--n-elites", type=int, default=None,
                        help="Défaut : 10 %% de --n-samples (comme 08)")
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
    if args.horizons:
        horizons = sorted({int(h) for h in args.horizons.split(",") if h.strip()})
        elite_fraction = (args.n_elites or max(2, args.n_samples // 10)) / args.n_samples
        for label, ckpt in zip(labels, args.predictor_ckpt):
            results[label] = r = measure_horizons(
                resolve(ckpt), encoded, args.split, cfg, horizons, args.n_states,
                args.n_actions, args.seed, device, elite_fraction)
            print(f"[Sensibilité H] {label} ({r['n_states']} états, {r['n_actions']} "
                  f"séquences ; hasard : rang 0,5, élites {elite_fraction:.2f}, "
                  f"top-1 {r['top1_chance']:.3f})")
            for h, m in r["horizons"].items():
                print(f"   H={h:>2} : rang {m['true_rank']:.3f}  élites {m['elite_hit']:.3f}  "
                      f"top-1 {m['top1']:.3f}  dispersion/erreur {m['spread_vs_error']:.3f}  "
                      f"coût vraie séquence {m['cost_true']:.4f} (identité "
                      f"{m['cost_identity']:.4f})")
        out = resolve(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[Sensibilité H] → {out}")
        return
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
