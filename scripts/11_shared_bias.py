"""
Biais partagé entre predictors : deux modèles se trompent-ils dans la même
direction ? Sans entraînement, tourne sur CPU.

Contexte (c5) : avec un goal pris sur une autre démo, RH8 et c3_real donnent
la même erreur sur la 1re action à 0,0002 près, loin du prior du CEM.
Hypothèse : un biais de prédiction commun aux deux modèles incline le tri des
candidats dans la même direction. Avec un biais b commun à tous les
candidats, ‖ẑ_a + b − g‖² = ‖ẑ_a − g‖² + 2 b·(ẑ_a − g) + cste : le terme
croisé dépend de l'action.

Pour chaque état z_t (épisodes de val) et l'action jouée :
    e = predictor(z_t, a) − z_{t+1}      erreur de prédiction (aplatie)
    Δ = z_{t+1} − z_t                   mouvement réel ; l'identité se trompe de −Δ
    r = e − (e·Δ̂) Δ̂                    erreur hors de la direction du mouvement

Un modèle proche de l'identité a e ≈ −Δ : deux tels modèles ont des erreurs
alignées par construction. Seule la part r, hors du mouvement non prédit,
peut révéler un biais commun propre aux modèles.

Par modèle :
    one_step_ratio  : ‖e‖² / ‖Δ‖² (1 = identité)
    identity_share  : part de ‖e‖² portée par −Δ
    bias_rel        : ‖moyenne des e‖ / rms(e) — biais global (même sur tous les états)
    residual_vs_spread : rms(r) / dispersion des ẑ entre actions réelles —
                      > 1 : le biais hors mouvement domine ce qui départage
                      les candidats
Par paire (même fusion, donc même espace latent) :
    cos_global_bias : cos(moyenne e_A, moyenne e_B) — test « b_A ≈ b_B » ; ≈ 1
                      attendu par construction pour deux quasi-identités
    cos_error       : cos(e_A, e_B) moyen par état
    cos_residual    : cos(r_A, r_B) moyen par état — le test qui compte
    cos_residual_global : cos(moyenne r_A, moyenne r_B)
Étalon : deux runs de la même config à seeds différentes (même recette)
donnent le niveau d'accord « attendu » ; une paire au-dessus partage plus
que la recette.

Usage:
    python scripts/11_shared_bias.py --encoded-data results/encoded/encoded_data.pt \\
        --predictor-ckpt results/campaign/c4_multistep/best_predictor.pt \\
                         results/campaign/c3_real/best_predictor.pt \\
        --labels RH8 c3_real [--split all] [--output results/shared_bias.json]
"""

import sys
import json
import hashlib
import argparse
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.checkpoint import load_world_model
from src.config import load_config
from src.data import split_train_val
from src.latents import LatentPairs, frameskip_pairs, load_encoded


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def fusion_hash(fusion: torch.nn.Module) -> str:
    """Empreinte des poids de la fusion : même empreinte = même espace latent."""
    m = hashlib.md5()
    for k, v in sorted(fusion.state_dict().items()):
        m.update(k.encode())
        m.update(v.detach().float().cpu().numpy().tobytes())
    return m.hexdigest()[:8]


@torch.no_grad()
def errors(ckpt: Path, encoded: dict, split: str, cfg: dict, n_states: int,
           n_actions: int, seed: int, device: str) -> dict:
    """Erreurs e, mouvements Δ et dispersion entre actions sur les états tirés."""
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
    shift = torch.randint(1, len(rows), (len(states), n_actions), generator=g)
    cands = rows[(pos.unsqueeze(1) + shift) % len(rows)]
    e_all, d_all, spread = [], [], []
    for s, c in zip(states.tolist(), cands):
        zw, zg, zw1, zg1, a_true = latents.fetch(torch.tensor([s]))
        z_t, z_t1 = fusion(zw, zg).float(), fusion(zw1, zg1).float()       # (1, N, D)
        _, _, a_c = latents.fetch_t(c)
        acts = torch.cat([a_true, a_c])
        pred = predictor(z_t.expand(len(acts), -1, -1).contiguous(), acts).float()
        e_all.append((pred[0] - z_t1[0]).reshape(-1).cpu())
        d_all.append((z_t1[0] - z_t[0]).reshape(-1).cpu())
        spread.append(pred[1:].var(0, unbiased=False).sum().sqrt().cpu())
    return {"e": torch.stack(e_all), "delta": torch.stack(d_all),
            "spread": torch.stack(spread), "states": states.tolist(),
            "frameskip": meta["frameskip"], "fusion": fusion_hash(fusion)}


def residual(e: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Part de e orthogonale au mouvement réel Δ (par ligne). Un résidu sous
    1e-4 × ‖e‖ n'est que de l'arrondi : mis à zéro (sinon deux identités
    exactes auraient des « résidus » d'arrondi alignés)."""
    u = F.normalize(delta, dim=-1)
    r = e - (e * u).sum(-1, keepdim=True) * u
    tiny = r.norm(dim=-1, keepdim=True) <= 1e-4 * e.norm(dim=-1, keepdim=True)
    return torch.where(tiny, torch.zeros_like(r), r)


def model_metrics(m: dict) -> dict:
    e, d = m["e"], m["delta"]
    r = residual(e, d)
    e2 = (e ** 2).sum(-1)
    along = ((e * F.normalize(d, dim=-1)).sum(-1)) ** 2
    rms_e = e2.mean().sqrt()
    return {
        "one_step_ratio": float(e2.mean() / (d ** 2).sum(-1).mean()),
        "identity_share": float(along.sum() / e2.sum()),
        "bias_rel": float(e.mean(0).norm() / rms_e),
        "residual_vs_spread": float((r ** 2).sum(-1).mean().sqrt() / m["spread"].mean()),
        "error_vs_spread": float(rms_e / m["spread"].mean()),
    }


def pair_metrics(a: dict, b: dict) -> dict:
    ra, rb = residual(a["e"], a["delta"]), residual(b["e"], b["delta"])
    ba, bb = a["e"].mean(0), b["e"].mean(0)
    return {
        "cos_global_bias": float(F.cosine_similarity(ba, bb, dim=0)),
        "norm_ratio_global_bias": float(ba.norm() / bb.norm().clamp(min=1e-12)),
        "cos_error": float(F.cosine_similarity(a["e"], b["e"], dim=-1).mean()),
        "cos_residual": float(F.cosine_similarity(ra, rb, dim=-1).mean()),
        "cos_residual_global": float(F.cosine_similarity(ra.mean(0), rb.mean(0), dim=0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--encoded-data", default=None, help="Défaut : paths.encoded_data")
    parser.add_argument("--predictor-ckpt", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--split", default="val", choices=["val", "all"])
    parser.add_argument("--n-states", type=int, default=256)
    parser.add_argument("--n-actions", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/shared_bias.json")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    labels = args.labels or [Path(p).parent.name + "/" + Path(p).stem
                             for p in args.predictor_ckpt]
    if len(labels) != len(args.predictor_ckpt):
        sys.exit("[ERREUR] autant de --labels que de --predictor-ckpt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoded = load_encoded(resolve(args.encoded_data or cfg["paths"]["encoded_data"]))

    runs = {}
    for label, ckpt in zip(labels, args.predictor_ckpt):
        runs[label] = errors(resolve(ckpt), encoded, args.split, cfg, args.n_states,
                             args.n_actions, args.seed, device)
    models = {}
    for label, m in runs.items():
        models[label] = dict(model_metrics(m), frameskip=m["frameskip"], fusion=m["fusion"],
                             checkpoint=str(args.predictor_ckpt[labels.index(label)]))
        print(f"[Biais] {label:>14} : erreur/identité {models[label]['one_step_ratio']:.3f}  "
              f"part portée par −Δ {models[label]['identity_share']:.3f}  biais global "
              f"{models[label]['bias_rel']:.3f}  résidu/dispersion "
              f"{models[label]['residual_vs_spread']:.2f}  (fusion {m['fusion']})")
    pairs = {}
    for la, lb in combinations(labels, 2):
        a, b = runs[la], runs[lb]
        if (a["fusion"], a["frameskip"], a["states"]) != (b["fusion"], b["frameskip"], b["states"]):
            print(f"[Biais] {la} / {lb} : fusion, frameskip ou états différents → non comparés")
            continue
        pairs[f"{la} / {lb}"] = p = pair_metrics(a, b)
        print(f"[Biais] {la + ' / ' + lb:>30} : cos biais global {p['cos_global_bias']:.3f} "
              f"(normes ×{p['norm_ratio_global_bias']:.2f})  cos erreurs {p['cos_error']:.3f}  "
              f"cos résidus {p['cos_residual']:.3f}  (global {p['cos_residual_global']:.3f})")
    out = resolve(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"n_states": args.n_states, "n_actions": args.n_actions, "split": args.split,
                   "models": models, "pairs": pairs}, f, indent=2)
    print(f"[Biais] → {out}")


if __name__ == "__main__":
    main()
