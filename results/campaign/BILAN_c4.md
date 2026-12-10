# Bilan des campagnes c4 — 15-16 octobre 2026

RTX 4090 vast.ai (instance 56139981, Québec), code `feat/rtx4090`
(619997e + 20c912e pour c4_sim_objects). Coût total : **2,83 $** de crédit
(39,33 → 36,50 $). Runs W&B : https://wandb.ai/kamil-akeramou-poc/lewm-robot-wm
(groupes `c4_horizon-*`, `c4_multistep-*`, `c4_sim_objects-*`).

**Lecture des ratios CEM** : MAE de la 1re action planifiée (celle que le
robot exécute) divisée par celle de l'action moyenne du dataset (= « ne pas
bouger » en mode delta). < 1 : le planner fait mieux. IC 95 % bootstrap sur
128 départs des épisodes de validation : si l'intervalle contient 1, le
réglage n'est pas distinguable de « ne pas bouger ».

## En une phrase

Aucun réglage ni aucun modèle ne fait **significativement** mieux que « ne
pas bouger ». Le meilleur est le predictor entraîné en multi-step sur 8 pas
(0,940, IC 0,872–1,017), et avec un goal lointain, ce qui est le cas réel du
robot, tout est nettement pire (1,19 à 1,32). **Le robot n'est pas encore
opérationnel pour la tâche.**

## 1. c4_horizon — horizon et coût du CEM, sans réentraîner

Checkpoints de c3. Contrôle : c3_real à H=4 refait 1,097 (c3 : 1,123), les
latents réencodés sont cohérents.

| Réglage | c3_real | c3_sim (simu → LoRA) |
|---|---|---|
| H=4 | 1,097 [1,029–1,185] | 1,117 [1,049–1,204] |
| H=6 | **0,988** [0,937–1,045] | 1,063 [1,020–1,117] |
| H=8 | 1,059 [0,999–1,130] | 1,073 [1,025–1,130] |
| H=10 | 1,043 [0,993–1,097] | 1,068 [1,028–1,118] |
| H=12 | 1,009 [0,958–1,060] | 1,064 [1,025–1,108] |
| H=4, goal à 20 pas | 1,190 [1,111–1,281] | 1,254 [1,173–1,351] |
| H=4, coût mse | 1,100 [1,033–1,187] | 1,130 [1,059–1,221] |
| H=4, coût weighted_mse | 1,095 [1,028–1,181] | 1,122 [1,050–1,213] |
| H=4, weighted_mse, goal à 20 pas | 1,193 [1,115–1,287] | 1,261 [1,178–1,362] |

- Allonger l'horizon fait passer de « pire » à « équivalent à ne pas bouger »
  (H ≥ 6), jamais au-dessous. L'optimum caché supposé n'existe pas : le
  0,974 de c2 à H=10 était lui aussi dans le bruit (64 départs, pas d'IC).
- **Le coût n'est pas le goulot** : cosine, mse et le coût pondéré par patch
  donnent les mêmes chiffres à 0,01 près.
- c3_sim fait pire que c3_real à tous les horizons.

## 2. c4_multistep — perte multi-step (recette c3_real, 15 epochs)

Sélection du checkpoint sur le rollout de val à 8 pas (40 frames, 1,3 s).

| Horizon d'entraînement | rollout 8 pas (ratio vs identité) | dernier pas (8) | one-step | s/epoch |
|---|---|---|---|---|
| RH=1 (one-step) | 0,359 | 0,262 | 0,766 | 12,3 |
| RH=2 | 0,347 | 0,255 | 0,753 | 23,7 |
| RH=4 | 0,323 | 0,233 | 0,739 | 41,7 |
| RH=8 | **0,314** | **0,224** | **0,738** | 75,1 |

La perte multi-step fait ce qu'on attendait sur la prédiction : −12,5 %
d'erreur sur le rollout de 8 pas, et même un léger gain en one-step (0,738
contre 0,752 pour c3_real). Elle tient en VRAM (pic 9,4 GB à RH=8 grâce au
gradient checkpointing).

CEM sur chaque modèle :

| Modèle | H=4 | H=8 | H=4, goal à 20 pas | H=4, weighted_mse |
|---|---|---|---|---|
| RH=1 | 1,036 [0,954–1,134] | 1,043 [0,981–1,119] | 1,284 [1,196–1,393] | 1,041 [0,961–1,137] |
| RH=2 | 1,004 [0,937–1,089] | 1,048 [0,984–1,126] | 1,249 [1,158–1,357] | 1,006 [0,937–1,092] |
| RH=4 | 1,041 [0,959–1,145] | 1,021 [0,962–1,092] | 1,314 [1,211–1,440] | 1,043 [0,960–1,147] |
| RH=8 | **0,940** [0,872–1,017] | 1,021 [0,960–1,092] | 1,308 [1,205–1,433] | 0,943 [0,873–1,023] |

- RH=8 à H=4 est le meilleur réglage de toutes les campagnes (−6 % contre
  « ne pas bouger »), mais l'IC touche encore 1 : prometteur, pas acquis.
- À H=4, tous les modèles c4 font mieux que le checkpoint c3_real (1,097) en valeur centrale (les IC se recouvrent) : la
  sélection sur le rollout aide déjà, RH=1 compris.
- Avec un goal lointain, aucun modèle ne s'en sort (1,25–1,31).

**Constat de fond** : le predictor prédit de mieux en mieux l'évolution de
la scène (ratio 0,22 au 8ᵉ pas), mais le CEM n'en tire pas de meilleures
actions. Le modèle apprend surtout le mouvement *typique* de la démo, pas
assez la *différence* entre deux actions : c'est elle que le planner
exploite.

## 3. c4_sim_objects — simu restreinte aux épisodes avec objets

251 épisodes parmi les 2 000 avec objets (tâches 0, 3, 4, 5), soit 50 587
paires contre 50 667 pour c3_sim (tirage au hasard sur les 5 000) : même
volume de données, seule la composition change. Même fusion, même recette
04 et LoRA que c3_sim.

| | ratio vs identité, val réelle (LoRA) | CEM H=4 | CEM H=8 | goal à 20 pas |
|---|---|---|---|---|
| c3_real (réel seul) | **0,752** | 1,097 | 1,059 | 1,190 |
| c3_sim (simu au hasard → LoRA) | 0,787 | 1,117 | 1,073 | 1,254 |
| c4_sim_objects (objets → LoRA) | 0,799 | 1,128 [1,054–1,225] | 1,079 [1,026–1,143] | 1,324 [1,233–1,439] |

**L'hypothèse de composition n'est pas confirmée** : avec les seuls
épisodes avec objets, la LoRA fait un peu moins bien sur le réel (0,799
contre 0,787), toujours loin du réel seul (0,752). À volume égal, ce n'est
pas la répartition des tâches qui limite le transfert simu → réel.

Incident : le premier essai avec 290 épisodes avec objets (plus longs →
58 561 paires, 17,7 GB) ne tenait plus en VRAM : latents en RAM, 13,5 s par
batch. Abandonné et relancé à 251 épisodes. Son log est dans
`c4_logs/c4_sim_objects_290_abandon/`. L'instance a aussi redémarré
d'elle-même vers 23:43 UTC, sans perte de résultats.

## Ce que ça veut dire pour le robot

`scripts/09_robot_mpc.py` est prêt (testé sur robot simulé avec le vrai
DINOv3), mais le modèle ne l'est pas : dans le scénario réel (goal = fin de
la tâche), le planner fait 19 à 32 % pire que ne pas bouger. Si on veut le
tester quand même, prendre `c4_multistep/best_predictor.pt` (RH=8) avec
`--horizon 4`, et des goals proches (≤ 20 frames), pas l'image finale.

## Pistes, par ordre d'intérêt

1. **Goals intermédiaires** : donner au MPC une suite d'images-goals prises
   sur une démo tous les ~20 frames. C'est le régime où le planner atteint
   ~1, alors qu'il s'effondre sur un goal lointain. Ça ne demande aucun
   réentraînement.
2. **Mesurer la sensibilité à l'action sur le rollout** : le diagnostic
   « actions mélangées » sur RH=8 à 8 pas. Si la loss bouge peu, il faut
   forcer la dépendance à l'action : perte contrastive entre actions, ou
   plus de diversité d'actions dans les données.
3. **Confirmer RH=8** : 2 seeds de plus, et un CEM à 256 départs pour
   savoir si le 0,940 passe significativement sous 1.
4. La simu avec LoRA n'apporte rien sur ces mesures : priorité au réel.

## Fichiers

- `c4_horizon/`, `c4_multistep/`, `c4_sim_objects/` : `state.json`,
  `best.json`, résultat (`*.done.json`, `cem_eval.json`) et `run.log` de
  chaque run, checkpoints `.pt` (c4_multistep : 4 modèles + best ;
  c4_sim_objects : simu + LoRA).
- `c4_logs/` : logs complets des campagnes, installation, scripts de
  lancement, essai abandonné à 290 épisodes.
