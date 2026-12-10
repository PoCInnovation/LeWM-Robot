# Bilan c6 — paramétrisation résiduelle, baseline aléatoire, horizon, biais partagé (18 octobre 2026)

RTX 4090 vast.ai (instance 56462446, 0,494 $/h, 2,1 h), code `feat/c6-residual`
5b4d7f7 (non poussé). Coût : **1,29 $** (crédit 34,56 → 33,27 $). Instance
détruite après rapatriement (md5 des checkpoints vérifiés).

Ratio = MAE de la 1re action planifiée / celle de l'action moyenne (< 1 :
mieux). 128 départs de val. Comparaisons A − B par bootstrap **apparié**
(mêmes départs, 4000 tirages, `scripts/compare_cem.py`), sorties dans
`c6_residual/compare/`.

Attention : les 4 modèles c6 reprennent la recette c1 (frameskip 1, latents
augmentés, fusion c1) ; RH8 et c3_real sont en frameskip 5. Les deux familles
partagent la fusion (579fc921) mais ne se comparent pas directement (horizon
temporel et baseline différents : MAE de base 0,669 contre 0,541).

## En une phrase

**Le mode résiduel rend le predictor presque aveugle à l'action** (même
loss de val, sensibilité divisée par 3 à 10) et planifie moins bien que
l'absolu ; **le biais partagé est écarté** : RH8 et c3_real rendent des plans
différents (2,1 × le plancher de bruit), leur erreur égale avec un goal
emprunté est une coïncidence d'agrégat. Nouveau problème : **mieux classer
les vraies séquences ne donne pas un meilleur CEM**.

## 1. Réentraînement abs / res à 30 epochs (A_screen30)

batch 64, L6, wd 0,01, dropout 0,1, CosineAnnealingLR(T_max = 30).

| Modèle | val (ratio identité) | meilleure epoch | encore en progrès | ratio val à 30 |
|---|---|---|---|---|
| abs lr1e-4 | 0,00224 (0,923) | 30 | oui | 0,923 |
| abs lr3e-4 | 0,00223 (0,919) | 30 | oui | 0,919 |
| res lr1e-4 | 0,00222 (0,914) | 10 | non | 1,102 |
| res lr3e-4 | 0,00223 (0,918) | 10 | non | 1,143 |

- Même loss de val à 1 % près. Le résiduel part de l'identité (0,96 à
  l'epoch 1), atteint son minimum à l'epoch 10 puis surapprend (1,10 à 1,14
  à l'epoch 30). L'absolu part de loin (12 à 25) et progresse encore à 30 :
  il lui faut plus d'epochs.
- La loss ne départage pas les modèles ; la sensibilité à l'action si.

## 2. Sensibilité à l'action (10, un pas et balayage d'horizon)

Un pas, 128 états × 64 actions réelles :

| Modèle | dispersion/erreur | true_rank | top-1 (hasard 0,015) |
|---|---|---|---|
| abs lr1e-4 | 0,159 | 0,224 | 0,055 |
| abs lr3e-4 | **0,532** | **0,147** | **0,148** |
| res lr1e-4 | 0,033 | 0,365 | 0,023 |
| res lr3e-4 | 0,056 | 0,361 | 0,008 |
| RH8 (fs 5) | 0,239 | 0,280 | 0,109 |
| c3_real (fs 5) | 0,146 | 0,285 | 0,086 |

Balayage d'horizon : candidats = 1000 vraies séquences de H actions prises
sur d'autres départs + la séquence jouée, triées par 1 − cos contre le vrai
z_{t+H}. elite_hit = P(rang < 100/1000), le seuil des élites du CEM.

| H | abs1e-4 rang / élites | abs3e-4 | res1e-4 | res3e-4 | RH8 | c3_real |
|---|---|---|---|---|---|---|
| 1 | 0,231 / 0,33 | 0,131 / 0,63 | 0,377 / 0,17 | 0,369 / 0,23 | 0,269 / 0,34 | 0,289 / 0,36 |
| 4 | 0,103 / 0,66 | 0,054 / 0,84 | 0,273 / 0,31 | 0,303 / 0,25 | 0,091 / 0,75 | 0,207 / 0,51 |
| 8 | 0,070 / 0,77 | 0,027 / 0,95 | 0,239 / 0,31 | 0,256 / 0,31 | 0,037 / 0,91 | 0,130 / 0,70 |
| 12 | 0,056 / 0,83 | 0,025 / 0,95 | 0,233 / 0,32 | 0,234 / 0,34 | 0,030 / 0,94 | 0,109 / 0,73 |
| 16 | 0,056 / 0,86 | 0,032 / 0,95 | 0,235 / 0,31 | 0,250 / 0,31 | 0,029 / 0,94 | 0,093 / 0,67 |
| 20 | 0,054 / 0,86 | 0,025 / 0,96 | 0,213 / 0,33 | 0,243 / 0,35 | 0,033 / 0,93 | 0,095 / 0,66 |

- Le classement s'améliore avec H puis plafonne vers **H = 8 à 12** pour
  tous les modèles. Pas de gain au-delà de 12.
- Les résiduels plafonnent à rang 0,23, élites 0,31 : l'action pèse peu dans
  leur prédiction. Hypothèse de Magnus confirmée en frameskip 1.

## 3. CEM (08, H = 10, N = 1000, 3 itérations, coût cosinus)

| Modèle | ratio [IC 95 %] | A − random [IC apparié] |
|---|---|---|
| abs lr1e-4 | **0,889** [0,864–0,914] | −0,199 [−0,227 ; −0,171] |
| abs lr3e-4 | 0,952 [0,921–0,984] | −0,136 [−0,162 ; −0,111] |
| res lr3e-4 | 0,960 [0,931–0,990] | −0,128 [−0,155 ; −0,102] |
| res lr1e-4 | 0,980 [0,953–1,009] | −0,108 [−0,134 ; −0,083] |
| coût aléatoire (aucun rollout, modèle sans effet) | 1,088 [1,062–1,117] | — |

Paires appariées :

| A − B | diff [IC 95 %] |
|---|---|
| abs1e-4 − res1e-4 | **−0,091** [−0,118 ; −0,063] |
| abs3e-4 − res3e-4 | −0,008 [−0,038 ; +0,022] n.s. |
| abs1e-4 − abs3e-4 | **−0,063** [−0,087 ; −0,039] |
| res1e-4 − res3e-4 | +0,020 [−0,004 ; +0,044] n.s. |

- **Le CEM sans information (coût aléatoire) fait 1,07 à 1,09, pas 1** : les
  élites tirées au hasard éloignent le plan de l'action moyenne. C'est la
  vraie ligne de base. Tous les modèles c6 font significativement mieux.
- **Paradoxe** : abs3e-4 classe le mieux les vraies séquences (rang 0,025 à
  H = 8–12, élites 0,95) mais planifie moins bien qu'abs1e-4 (rang 0,06,
  élites 0,8). Même constat qu'en c4 : RH8 classe mieux à H = 8 qu'à H = 4
  mais planifie moins bien (1,02 contre 0,94). Le CEM ne choisit pas parmi
  des séquences réelles : il tire des gaussiennes, et un modèle sensible
  peut être trompé par des séquences hors distribution qui obtiennent un
  bon coût sans être réalistes. Non vérifié.

## 4. Baseline aléatoire et goals (H = 4, frameskip 5)

| Run | ratio | A − random |
|---|---|---|
| RH8, goal même démo | 0,940 | −0,126 [−0,183 ; −0,058] |
| c3_real, goal même démo | 1,096 | +0,030 [−0,033 ; +0,108] n.s. |
| RH8, goal emprunté | 1,419 | +0,353 [+0,250 ; +0,484] |
| c3_real, goal emprunté | 1,417 | — |
| coût aléatoire (goal sans effet) | 1,066 | — |

- Contrôle de cohérence : c5 reproduit (0,9395 / 1,096 / 1,419 / 1,417
  contre 0,9396 / 1,097 / 1,418 / 1,418).
- c3_real avec le goal de sa propre démo ne se distingue pas du hasard.
- Le goal emprunté fait **pire que le hasard** : le coût n'est pas plat, il
  pousse activement dans une mauvaise direction (goal inatteignable, cf. c5).

## 5. Biais partagé (11 + plans par départ)

**Plans.** RH8 et c3_real avec le goal emprunté : même ratio (diff +0,002
[−0,060 ; +0,061]), mais plans différents : écart moyen de la 1re action
0,40 σ contre **0,19 σ** entre deux seeds du CEM sur RH8 (2,1 × le
plancher). Leurs MAE moyennes (0,7678 / 0,7669) diffèrent moins que celles
de deux seeds de RH8 (0,7678 / 0,7698) : l'accord à 0,0002 de c5 était dans
le bruit. Les plans ne saturent pas (norme moyenne de la 1re action 0,51 σ
contre 0,41 avec le goal de la même démo) : hypothèse de c5 écartée.

**Erreurs de prédiction** (512 états, résidu = erreur hors du mouvement
réel ; `shared_bias.json`, `shared_bias_calib.json`) :

| Paire | cos résidus | statut |
|---|---|---|
| RH8 / c3_real | 0,754 | paire testée |
| c3_real / c3_seed1 | 0,726 | même recette, autre seed |
| c3_real / c3_lr3e-4 | 0,740 | même famille |
| RH8 / c3_seed1 | 0,638 | même famille |
| c3_real / RH1 | 0,882 | même famille |
| abs1e-4 / abs3e-4 | 0,904 | même paramétrisation (c6) |
| res1e-4 / res3e-4 | 0,894 | même paramétrisation (c6) |
| abs / res (c6) | 0,63–0,70 | paramétrisations différentes |

- RH8 / c3_real tombe dans la fourchette des paires de même famille (0,64 à
  0,88) : pas de biais propre à cette paire au-delà de la recette commune.
- Le biais global (moyenne des erreurs) est faible : 6 à 15 % du rms de
  l'erreur.
- Résidu / dispersion entre actions > 1 pour tous les modèles sauf abs3e-4
  (0,63) : l'erreur hors mouvement dépasse ce qui départage les actions.

## Conclusions

1. **Abandonner le mode résiduel** en frameskip 1 : même loss, action
   ignorée, CEM moins bon (significatif à lr1e-4).
2. **Entraîner l'absolu plus longtemps** (encore en progrès à 30 epochs).
3. **Biais partagé : écarté.** L'échec du goal emprunté reste celui de c5
   (goal inatteignable).
4. **Prochaine question : l'écart entre classement et CEM.** Test proposé,
   sans GPU : comparer le coût prédit du plan du CEM à celui de la vraie
   séquence. Si le plan coûte moins que la vraie séquence tout en étant
   plus loin de la démo, le CEM exploite le modèle hors distribution. Pistes
   alors : tirer les candidats dans une banque de séquences réelles, ou
   pénaliser l'écart à la distribution des actions.
5. Métriques principales retenues : true_rank et elite_hit (P(rang < 10 %)).

## Fichiers

- `c6_residual/A_screen30/*/` : checkpoints, `run.log` (courbes par epoch),
  `predictor.done.json`.
- `c6_residual/D_*/` : évaluations 08 avec `per_start`.
- `c6_residual/sensitivity_1step.json`, `sensitivity_horizons.json`,
  `shared_bias.json`, `shared_bias_calib.json`, `compare/*.json`.
- `c6_residual/remote_logs/` : `c6.log`, `install.log`, `run_c6.sh`.
- W&B hors ligne : **non rapatrié**. Les runs étaient écrits dans
  `results/wandb/` hors du dossier de campagne et l'instance a été détruite
  avant. Les courbes restent complètes dans les `run.log`.
