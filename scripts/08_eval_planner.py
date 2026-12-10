"""
Évaluation hors ligne du planner CEM sur les épisodes de VALIDATION.

Pour régler le CEM (horizon, nb de candidats, itérations, coût), 06 ne suffit
pas : il planifie une seule paire d'images. Ici, sur des points de départ
tirés dans les épisodes de validation (jamais vus par 04) :

    état courant = frame t, goal = frame t+G (même épisode), G = --goal-steps
    (défaut : H = --horizon)
    → CEM planifie H actions, comparées aux H actions réellement jouées
      dans la démo à partir de t.
    G > H : goal plus loin que l'horizon, comme sur le robot (goal = fin de
    la tâche) : seul mae_first compte alors (l'action que le MPC exécute).

--goal-source reference : goals intermédiaires pris sur une AUTRE démo,
comme le ferait le robot (09 --goal-demo). Démo de référence = épisode de
val suivant ; un SubgoalTracker (src/subgoals.py) suit l'épisode courant de
son début jusqu'à t, pas par pas, comme si le robot rejouait la démo, puis
goal = frame de référence G pas après la position trouvée. Mêmes départs
qu'en mode « same » à G égal : les deux runs se comparent départ par départ.
    progress_error : |avancement dans la référence − avancement réel de t|
                     (0 à 1) — qualité de la localisation
Diagnostics : --align time (pas de tracker : position = avancement de t
dans son épisode, reporté sur la référence) sépare l'erreur du tracker de
l'effet du goal emprunté à une autre démo ; --reference self (référence =
l'épisode lui-même, même phase) est un contrôle de cohérence : frames
identiques, le tracker tombe juste et on retrouve le mode same.

Métriques (espace normalisé, 1.0 = un écart-type de l'articulation) :
    mae_first : |action planifiée[0] - action démo[t]|     (celle que le MPC exécute)
    mae_seq   : même chose moyennée sur les H pas
    *_ratio   : divisé par la baseline « action moyenne du dataset » (= 0 en
                espace normalisé) — < 1 : le planner fait mieux que rien
    *_ci95      : intervalle de confiance à 95 % des ratios (bootstrap sur
                  les départs) — deux réglages dont les intervalles se
                  recouvrent ne sont pas départagés
    ms_per_plan : latence d'un plan complet
    plan_norm_first : |action planifiée[0]| moyen = distance au prior du CEM
                  (0 en espace normalisé) — ≈ celle de --cost random : le
                  CEM rend son prior plus du bruit
    cost_spread_first / _last : écart-type / moyenne des coûts des candidats
                  à la 1re / dernière itération (0 = coût plat)
    per_start   : par départ (épisode, frame), action planifiée[0], action de
                  la démo, erreurs — compare deux runs départ par départ
                  (scripts/compare_cem.py : bootstrap apparié, accord des plans)

Contrôle : --cost random (coût tiré au hasard, aucun modèle) = ce que rend le
CEM quand le coût ne dit rien ; --seed change le tirage des candidats sans
changer les départs (plancher de bruit de l'accord entre deux plans).

Tourne depuis les latents pré-encodés (sortie de 02) : ni encodeur, ni vidéo.

Usage:
    python scripts/08_eval_planner.py --encoded-data results/encoded/encoded_data.pt
        --predictor-ckpt results/checkpoints/predictor_simu.pt
        [--horizon 10] [--n-samples 1000] [--n-iter 3] [--cost cosine]
        [--n-starts 64] [--output results/cem_eval.json]
"""

import sys
import json
import time
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.checkpoint import load_world_model
from src.config import load_config, set_seed, setup_hardware
from src.data import split_train_val
from src.latents import LatentPairs, frameskip_pairs, load_encoded
from src.planner import CEMConfig, CEMPlanner
from src.subgoals import SubgoalTracker
from src.tracking import add_wandb_args, tracker_from_args


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def val_rows(data: dict, val_idx: torch.Tensor) -> dict:
    """{(épisode, frame): ligne} des paires de val (1re ligne si doublon)."""
    episode = torch.as_tensor(data["episode_idx"])
    frame = torch.as_tensor(data["frame_idx"])
    row_of = {}
    for r in val_idx.tolist():
        row_of.setdefault((int(episode[r]), int(frame[r])), r)
    return row_of


def phase_chain(row_of: dict, ep: int, first: int, frame: int, stride: int) -> list:
    """Lignes des frames de l'épisode espacées de stride (pas du modèle) qui
    mènent du début de l'épisode à `frame` incluse."""
    f = first + (frame - first) % stride
    rows = []
    while f <= frame:
        if (ep, f) in row_of:
            rows.append(row_of[(ep, f)])
        f += stride
    return rows


def plan_starts(data: dict, val_idx: torch.Tensor, horizon: int, stride: int = 1):
    """
    Points de départ valides : les paires t, t+s, ..., t+(H-1)·s existent toutes
    dans le même épisode de validation (actions de la démo + goal = frame
    t+H·s), s = frameskip du predictor. Avec un goal à G > H pas, passer
    horizon = max(H, G) : les H premières lignes donnent les actions, la
    G-ième le goal.

    Returns:
        liste de listes de H lignes de paires (dans les latents)
    """
    row_of = val_rows(data, val_idx)
    starts = []
    for (ep, f), r in sorted(row_of.items()):
        rows = [row_of.get((ep, f + k * stride)) for k in range(horizon)]
        if all(x is not None for x in rows):
            starts.append(rows)
    return starts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--encoded-data", default=None,
                        help="Défaut : paths.encoded_data")
    parser.add_argument("--predictor-ckpt",
                        default="results/checkpoints/predictor_simu.pt")
    parser.add_argument("--horizon", type=int, default=10,
                        help="Pas planifiés ; le goal est la frame t+horizon×frameskip")
    parser.add_argument("--goal-steps", type=int, default=None,
                        help="Goal = frame t + goal_steps × frameskip (défaut : "
                             "--horizon). Plus grand que l'horizon : goal lointain, "
                             "comme sur le robot.")
    parser.add_argument("--goal-source", default="same", choices=["same", "reference"],
                        help="same : goal = frame t+G du même épisode ; reference : "
                             "goal intermédiaire suivi sur une autre démo de val "
                             "(G = avance du goal sur la position localisée)")
    parser.add_argument("--subgoal-window", type=int, default=None,
                        help="Mode reference : pas examinés en avant pour se "
                             "relocaliser (défaut : 2 × G)")
    parser.add_argument("--reference", default="next", choices=["next", "self"],
                        help="Mode reference : épisode de val suivant, ou l'épisode "
                             "lui-même (contrôle : redonne le mode same)")
    parser.add_argument("--align", default="tracker", choices=["tracker", "time"],
                        help="Mode reference : position dans la référence trouvée par "
                             "le tracker, ou par l'avancement temporel (diagnostic)")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--n-elites", type=int, default=None,
                        help="Défaut : 10 %% de --n-samples")
    parser.add_argument("--n-iter", type=int, default=3)
    parser.add_argument("--cost", default="cosine",
                        choices=["cosine", "mse", "weighted_mse", "random"],
                        help="random : contrôle, coût tiré au hasard (le modèle n'est "
                             "pas déroulé)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed du tirage des candidats du CEM (défaut : seed de la "
                             "config). Les départs restent ceux de la seed de la config.")
    parser.add_argument("--initial-std", type=float, default=1.0,
                        help="Écart-type initial (1.0 = celui du dataset)")
    parser.add_argument("--n-starts", type=int, default=64,
                        help="Points de départ évalués (répartis sur les épisodes de val)")
    parser.add_argument("--rollout-chunk", type=int, default=500)
    parser.add_argument("--precision", default=None)
    parser.add_argument("--output", default="results/cem_eval.json")
    add_wandb_args(parser)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    set_seed(cfg["seed"] if args.seed is None else args.seed)
    hw = setup_hardware(cfg, verbose=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    predictor, fusion, meta = load_world_model(resolve(args.predictor_ckpt), device)
    stats = meta["action_stats"]
    if stats is None:
        sys.exit("[ERREUR] Checkpoint sans action_stats : réentraîner 04.")

    frameskip = meta["frameskip"]
    data = frameskip_pairs(
        load_encoded(resolve(args.encoded_data or cfg["paths"]["encoded_data"])), frameskip)
    _, val_idx = split_train_val(data, seed=cfg["seed"],
                                 val_fraction=float(cfg.get("dataset", {}).get("val_fraction", 0.2)))
    latents = LatentPairs(data, "auto", device, reserve_gb=float(hw["vram_reserve_gb"]),
                          verbose=False)
    latents.normalize_actions(stats)

    goal_steps = args.goal_steps or args.horizon
    starts = plan_starts(data, val_idx, max(args.horizon, goal_steps), stride=frameskip)
    if not starts:
        sys.exit(f"[ERREUR] Aucun point de départ avec {max(args.horizon, goal_steps)} pas "
                 "dans les épisodes de val.")
    g = torch.Generator().manual_seed(cfg["seed"])
    pick = torch.randperm(len(starts), generator=g)[:args.n_starts].sort().values
    starts = [starts[i] for i in pick.tolist()]

    low, high = stats.normalized_bounds()
    planner = CEMPlanner(predictor, CEMConfig(
        horizon=args.horizon, n_samples=args.n_samples,
        n_elites=args.n_elites or max(2, args.n_samples // 10),
        n_iterations=args.n_iter, action_dim=meta["action_dim"],
        action_low=low, action_high=high, initial_std=args.initial_std,
        cost_type=args.cost, precision=args.precision or hw["precision"],
        random_cost_seed=cfg["seed"] if args.seed is None else args.seed,
        rollout_chunk=args.rollout_chunk))

    reference = args.goal_source == "reference"
    name = (f"cem-H{args.horizon}-N{args.n_samples}-it{args.n_iter}-{args.cost}"
            + (f"-G{goal_steps}" if goal_steps != args.horizon else "")
            + ("-ref" if reference else "")
            + ("-self" if reference and args.reference == "self" else "")
            + ("-time" if reference and args.align == "time" else "")
            + (f"-W{args.subgoal_window}" if reference and args.subgoal_window else "")
            + (f"-seed{args.seed}" if args.seed is not None else ""))
    print(f"[Eval CEM] {name} — {len(starts)} départs (épisodes de val), "
          f"checkpoint {Path(args.predictor_ckpt).name}")

    def fused(rows: list, with_next: bool = False) -> torch.Tensor:
        """Latents fusionnés (len(rows) [+1], N, D) des frames t des lignes
        (+ la frame t+frameskip de la dernière)."""
        zw, zg, zw1, zg1, _ = latents.fetch(torch.tensor(rows))
        with torch.no_grad():
            z = fusion(zw, zg)
            if with_next:
                z = torch.cat([z, fusion(zw1[-1:], zg1[-1:])])
        return z

    if reference:
        row_of = val_rows(data, val_idx)
        first, last = {}, {}
        for ep, f in row_of:
            first[ep] = min(first.get(ep, f), f)
            last[ep] = max(last.get(ep, f), f)
        episodes = sorted(first)
        if len(episodes) < 2 and args.reference == "next":
            sys.exit("[ERREUR] --goal-source reference : il faut ≥ 2 épisodes de val.")
        ref_of = {e: episodes[(i + 1) % len(episodes)] for i, e in enumerate(episodes)}
        ref_latents = {}                 # (épisode, phase) → (T, N, D), démo entière
        episode_t = torch.as_tensor(data["episode_idx"])
        frame_t = torch.as_tensor(data["frame_idx"])
        print(f"[Eval CEM] goals intermédiaires : référence = "
              + ("l'épisode lui-même" if args.reference == "self" else "épisode de val suivant")
              + f", position par {'avancement temporel' if args.align == 'time' else 'tracker'}, "
              f"G = {goal_steps} pas, fenêtre {args.subgoal_window or 2 * goal_steps}")

    mae_first, mae_seq, base_first, base_seq, costs, latencies = [], [], [], [], [], []
    deg_first, progress_err, at_end = [], [], []
    plan_norm, spread_first, spread_last, per_start = [], [], [], []
    episode_all = torch.as_tensor(data["episode_idx"])
    frame_all = torch.as_tensor(data["frame_idx"])
    std = torch.tensor(stats.std)
    for rows in starts:
        idx = torch.tensor(rows)
        zw_t, zg_t, zw_t1, zg_t1, act = latents.fetch(idx)
        act = act[:args.horizon]                            # actions de la démo
        g = goal_steps - 1
        with torch.no_grad():
            z_current = fusion(zw_t[:1], zg_t[:1])[0]
            if not reference:
                z_goal = fusion(zw_t1[g:g + 1], zg_t1[g:g + 1])[0]      # frame t+G
        if reference:
            ep, t = int(episode_t[rows[0]]), int(frame_t[rows[0]])
            if args.reference == "self":         # même phase que t : frames t + k·frameskip
                ref, end = ep, t + (last[ep] - t) // frameskip * frameskip
            else:
                ref, end = ref_of[ep], last[ref_of[ep]]
            key = (ref, (end - first[ref]) % frameskip)
            if key not in ref_latents:
                ref_latents[key] = fused(phase_chain(row_of, ref, first[ref], end, frameskip),
                                         with_next=True)
            tracker = SubgoalTracker(ref_latents[key], lookahead=goal_steps,
                                     window=args.subgoal_window)
            progress_t = (t - first[ep]) / (last[ep] + frameskip - first[ep])
            if args.align == "time":
                tracker.index = round(progress_t * (len(tracker) - 1))
            else:
                for z in fused(phase_chain(row_of, ep, first[ep], t, frameskip)):
                    tracker.locate(z)            # le « robot » rejoue la démo jusqu'à t
            z_goal = tracker.z_ref[tracker.goal_index]
            progress_err.append(abs(tracker.progress - progress_t))
            at_end.append(float(tracker.goal_index == len(tracker) - 1))
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        plan, diag = planner.plan(z_current, z_goal, return_diagnostics=True)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.time() - t0) * 1000)
        err = (plan.float().cpu() - act.cpu()).abs()          # (H, action_dim)
        mae_first.append(float(err[0].mean()))
        deg_first.append(float((err[0] * std).mean()))     # en degrés, par articulation
        mae_seq.append(float(err.mean()))
        base_first.append(float(act[0].abs().mean()))
        base_seq.append(float(act.abs().mean()))
        costs.append(diag["best_cost"][-1])
        p0 = plan[0].float().cpu()
        plan_norm.append(float(p0.abs().mean()))
        spread_first.append(diag["cost_spread"][0])
        spread_last.append(diag["cost_spread"][-1])
        per_start.append({
            "episode": int(episode_all[rows[0]]), "frame": int(frame_all[rows[0]]),
            "plan_first": [round(float(v), 5) for v in p0],
            "demo_first": [round(float(v), 5) for v in act[0].float().cpu()],
            "mae_first": mae_first[-1], "base_first": base_first[-1],
            "mae_seq": mae_seq[-1], "base_seq": base_seq[-1],
        })

    def mean(x):
        return sum(x) / len(x)

    def ci95(num, den, n_boot=2000):
        """IC 95 % de mean(num)/mean(den), bootstrap sur les départs."""
        num, den = torch.tensor(num), torch.tensor(den)
        gen = torch.Generator().manual_seed(0)
        pick = torch.randint(0, len(num), (n_boot, len(num)), generator=gen)
        ratios = num[pick].mean(1) / den[pick].mean(1)
        return [float(ratios.quantile(0.025)), float(ratios.quantile(0.975))]

    result = {
        "name": name,
        "horizon": args.horizon, "goal_steps": goal_steps,
        "frameskip": frameskip, "n_samples": args.n_samples,
        "n_elites": planner.config.n_elites, "n_iter": args.n_iter,
        "cost": args.cost, "initial_std": args.initial_std,
        "n_starts": len(starts),
        "mae_first": mean(mae_first), "mae_seq": mean(mae_seq),
        "mae_first_ratio": mean(mae_first) / mean(base_first),
        "mae_seq_ratio": mean(mae_seq) / mean(base_seq),
        "mae_first_ratio_ci95": ci95(mae_first, base_first),
        "mae_seq_ratio_ci95": ci95(mae_seq, base_seq),
        "mae_first_deg": mean(deg_first),
        "final_cost": mean(costs),
        "plan_norm_first": mean(plan_norm),
        "cost_spread_first": mean(spread_first),
        "cost_spread_last": mean(spread_last),
        "ms_per_plan": mean(latencies),
        "checkpoint": str(args.predictor_ckpt),
        "goal_source": args.goal_source,
        "seed": cfg["seed"] if args.seed is None else args.seed,
    }
    if reference:
        result.update({
            "subgoal_window": args.subgoal_window or 2 * goal_steps,
            "reference": args.reference, "align": args.align,
            "progress_error": mean(progress_err),
            "goal_at_ref_end": mean(at_end),
        })
    result["per_start"] = per_start      # en dernier : le résumé reste lisible en tête
    out = resolve(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[Eval CEM] MAE 1er pas {result['mae_first']:.3f} "
          f"(ratio vs action moyenne {result['mae_first_ratio']:.3f}, IC 95 % "
          f"{result['mae_first_ratio_ci95'][0]:.3f}–{result['mae_first_ratio_ci95'][1]:.3f}, "
          f"~{result['mae_first_deg']:.1f}°)  séquence {result['mae_seq']:.3f} "
          f"(ratio {result['mae_seq_ratio']:.3f})  "
          f"{result['ms_per_plan']:.0f} ms/plan  → {out}")
    print(f"[Eval CEM] |action planifiée[0]| (distance au prior) {result['plan_norm_first']:.3f}  "
          f"dispersion des coûts {result['cost_spread_first']:.4f} → "
          f"{result['cost_spread_last']:.4f}")
    if reference:
        print(f"[Eval CEM] localisation dans la référence : erreur d'avancement "
              f"{result['progress_error']:.3f}, goal = fin de la démo pour "
              f"{100 * result['goal_at_ref_end']:.0f} % des départs")

    run = tracker_from_args(args, default_name=name, cfg=cfg, root=ROOT,
                            extra_config={"phase": "CEM_eval"})
    run.log_summary({k: v for k, v in result.items() if isinstance(v, (int, float))})
    run.finish()


if __name__ == "__main__":
    main()
