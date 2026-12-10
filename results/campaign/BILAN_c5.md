# Bilan c5 — goals intermédiaires sur une démo de référence (16 octobre 2026)

RTX 4090 vast.ai (instance 56229442, Irlande, 0,534 $/h), code `feat/rtx4090`
8880cf6 (c5_subgoals) puis 0995024 (c5_diag). Coût : **1,93 $** (36,49 →
34,56 $), dont ~0,15 $ pour une première instance au réseau inutilisable,
détruite au bout de 25 min, et ~0,80 $ de machine restée allumée à vide
1 h 25 après la fin. W&B hors ligne (pas de clé sur le poste) : 15 runs dans
`c5_subgoals/wandb_offline/`, à envoyer avec `wandb sync` si besoin.

Piste testée (n°1 de BILAN_c4) : au lieu de viser l'image finale, le robot
suit une démo de référence. À chaque pas, un `SubgoalTracker`
(`src/subgoals.py`) retrouve la frame de la démo la plus proche de la scène
et vise la frame G pas plus loin. Hors ligne (08 `--goal-source reference`),
la démo de référence est l'épisode de val suivant, comme sur le robot où la
démo ne sera jamais la scène elle-même.

Ratio = MAE de la 1re action planifiée / celle de « ne pas bouger » (< 1 :
mieux). IC 95 % bootstrap sur 128 départs.

## En une phrase

**La piste ne marche pas** : un goal pris sur une autre démo fait pire
(1,15 à 1,57) que le goal lointain (1,19 / 1,31). Ce n'est pas la faute du
tracker : avec un alignement parfait sur le temps, c'est aussi mauvais. Seul
un goal tiré de la même démo (0,940) reste autour de 1.

## Résultats (H = 4 sauf mention)

| Goal | RH8 (c4_multistep) | c3_real | erreur d'avancement | goal = fin de démo |
|---|---|---|---|---|
| même démo, 4 pas (contrôle) | **0,940** [0,872–1,017] | 1,097 [1,029–1,185] | — | — |
| même démo, 20 pas (goal lointain) | 1,308 [1,205–1,433] | 1,190 [1,111–1,281] | — | — |
| autre démo, tracker, G = 4 | 1,418 [1,307–1,562] | 1,418 [1,307–1,565] | 0,101 | 18 % |
| autre démo, tracker, G = 6 | 1,261 [1,165–1,377] | 1,257 [1,160–1,362] | 0,104 | 10 % |
| autre démo, tracker, G = 8 | 1,416 [1,271–1,602] | 1,466 [1,329–1,643] | 0,101 | 20 % |
| autre démo, tracker, G = 6, H = 6 | 1,145 [1,067–1,234] | 1,157 [1,085–1,237] | 0,104 | 10 % |

Contrôles identiques à c4 (0,940, 1,308, 1,097, 1,190) : latents et code cohérents.

### Diagnostic (c5_diag, RH8, H = 4)

| Variante | Ratio | erreur d'avancement |
|---|---|---|
| autre démo, **alignement sur le temps** (sans tracker), G = 4 | 1,476 [1,355–1,625] | 0,003 |
| autre démo, alignement sur le temps, G = 8 | 1,478 [1,343–1,658] | 0,003 |
| autre démo, tracker avec fenêtre réduite à 4 pas | 1,568 [1,449–1,730] | 0,168 |

- **Le tracker n'est pas le problème.** Avec une position quasi parfaite
  (alignement sur le temps, erreur 0,3 %), le ratio est aussi mauvais (1,48)
  qu'avec le tracker (1,42). Réduire sa fenêtre le fait prendre du retard
  (erreur 17 %) et empire encore les choses.
- **C'est le goal emprunté qui est mauvais.** La frame d'une autre démo au
  même stade de la tâche ne ressemble pas assez à ce que la scène courante
  peut atteindre en 4 pas (canard ailleurs, bras dans une autre posture). Le
  CEM poursuit alors des écarts qu'aucune action ne réduit.
- **Indice : le modèle ne compte plus.** RH8 et c3_real donnent la même
  erreur sur la 1re action à 0,0002 près (0,7672 contre 0,7674) avec ce goal,
  alors qu'ils diffèrent de 0,16 avec le goal de la même démo. Hypothèse non
  vérifiée : face à un goal inatteignable, les plans saturent sur les bornes
  d'action, quel que soit le predictor.
- G = 6 et H = 6 font un peu moins mal (1,15), mais restent nettement au-dessus
  de 1.

## Ce que ça veut dire pour le robot

`09 --goal-demo` est prêt mais **ne doit pas être utilisé avec une démo du
dataset** : hors ligne, c'est pire que viser l'image finale. Le planner n'est
utilisable (~1) que si le goal est une image que la scène courante peut
réellement atteindre en quelques pas, ce qu'aucune image de démo enregistrée
ailleurs ne garantit.

## Pistes

1. **Vérifier la saturation des actions** (hypothèse ci-dessus) : relancer 08
   en enregistrant les plans ; si les actions collent aux bornes, le CEM est
   aveuglé par la distance au goal, pas par le modèle.
2. **Démo de référence enregistrée dans la scène réelle** : téléopérer la
   tâche une fois sur place juste avant le MPC, puis la suivre. C'est le seul
   cas où les goals intermédiaires ressemblent au goal « même démo » (0,94).
   Non testable hors ligne : le dataset n'a pas deux démos dans la même
   configuration de scène.
3. **Coût invariant à la configuration** : comparer seulement les patches
   qui doivent changer (bras + objet), ou la position du canard extraite du
   latent (probe), plutôt que toute l'image goal.
4. Les pistes 2 et 3 de BILAN_c4 (sensibilité à l'action, seeds de RH8)
   restent ouvertes.

## Fichiers

- `c5_subgoals/` : `D_rh8/`, `D_c3_real/` (un `cem_eval.json` + `run.log` par
  run), `state.json`, `best.json`, logs complets (`c5.log`, `c5_diag.log`,
  `install.log`), scripts de lancement, `wandb_offline/`.
- `c5_diag/` : les 3 runs du diagnostic.
- Code : `src/subgoals.py`, `scripts/08_eval_planner.py` (`--goal-source
  reference`, `--align time`, `--reference self`), `scripts/09_robot_mpc.py`
  (`--goal-demo`), configs `campaign_c5_subgoals.yaml`, `campaign_c5_diag.yaml`.
