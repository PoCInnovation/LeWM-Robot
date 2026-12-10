# Results — research log

This page follows the six training campaigns (c1 → c6) run between 13 and 18 October 2026 on a
rented RTX 4090. Each campaign answered one question and raised the next. Raw outputs (metrics,
logs, per-run JSON) are in [`results/campaign/`](../results/campaign/); the detailed reports of
c4 to c6 are [`BILAN_c4.md`](../results/campaign/BILAN_c4.md),
[`BILAN_c5.md`](../results/campaign/BILAN_c5.md) and
[`BILAN_c6.md`](../results/campaign/BILAN_c6.md) (in French).

## How to read the numbers

All evaluations are **offline**, on the 8 validation episodes of
[`duck_dataset_v3`](https://huggingface.co/datasets/divisio74/duck_dataset_v3), never seen in
training.

- **Ratio vs identity** (predictor quality): validation error of the predictor divided by the
  error of predicting "nothing moves". Below 1, the model predicts motion.
- **CEM ratio** (planner quality): from 128 starting points (64 before c4), the planner chooses an
  action toward the goal; we compare that first action with the one the human demonstrated. The
  ratio is its error divided by the error of always answering the dataset's mean action. Below
  1, planning helps. Brackets give the 95 % bootstrap confidence interval.
- **Random-cost control** (from c6): the same CEM with a cost drawn at random. It scores
  **1.07–1.09**, not 1, because random elite selection drifts away from the mean action. This,
  not 1, is the bar a model must clear.

## Summary

| Campaign | Question | Answer |
|---|---|---|
| c1 | Does the full pipeline train on the real data? | Yes (ratio vs identity 0.91), but the planner does worse than the mean action (1.14–1.48). |
| c2 | Does pre-training on simulation help? | The simulated model predicts better on simulation; after LoRA, 0.88 on real data. Planner ≈ 1, within noise. |
| c3 | Why does the planner fail? | The predictor ignored the action. Frameskip 5 + delta actions make it use it (ratio 0.75). Planner still ≥ 1. |
| c4 | Horizon, multi-step loss, simulation content? | Multi-step training (8 steps) gives the best planner so far, 0.94 [0.87–1.02]. Far goals fail (1.19–1.32). |
| c5 | Can the robot follow sub-goals from another demonstration? | No: 1.15–1.57, worse than a far goal. The borrowed goals are unreachable, not the tracker. |
| c6 | Residual vs absolute output; what is the real baseline? | Residual output ignores the action. Absolute output plans at **0.889 [0.864–0.914]**, clearly better than the random control (1.088). |

## c1 — first end-to-end run

Recipe: frame-to-frame pairs (*t* → *t*+1), absolute actions, sweep of learning rate × output
parameterisation, then regularisation and seeds.

- Best predictor: residual output, ratio vs identity **0.908**.
- Fusion benchmark: bidirectional cross-attention 0.141 probe MAE against 0.184–0.187 for the
  others ([chart](architecture.md#2-multi-camera-fusion)).
- CEM over 12 settings (horizon 5–20, 300–1 000 candidates): **1.14 to 1.48**, always worse than
  the mean action.

Diagnosis: the validation loss looked fine, but replacing the true actions with shuffled ones
barely changed it. The model predicted the typical motion of the demonstration and ignored the
action, so the planner had nothing to optimise. c3 and c6 identified the two causes: too short a
time step, and the residual output.

## c2 — simulation first, then LoRA

Recipe: train the predictor on the Isaac Sim dataset
([`so101_sim_wm`](https://huggingface.co/datasets/OctoEnSueur/so101_sim_wm)), then LoRA on the
real demonstrations.

- Simulation predictor: ratio **0.845** on simulated validation data.
- After LoRA on real data: **0.882**, better than c1 (0.908).
- Best CEM setting 0.974 on 64 starts, without a confidence interval. c4 later showed that
  differences of this size were within noise.

## c3 — make the predictor use the action

Two changes, tested in 8-epoch runs before the campaign
([log](../results/remote_logs/c3/test_fs.log)):

| Change | Ratio vs identity | Error with shuffled actions ÷ error with true actions |
|---|---|---|
| Frameskip 5, absolute actions | 0.779 | **×3.54** |
| Frameskip 5, delta actions (target − current state) | 0.756 | ×1.41 |

With 5 frames between input and target, the arm moves enough for the action to matter. The
campaign then retrained on real data only (c3_real, ratio **0.752**) and on simulation + LoRA
(c3_sim, **0.787** on real data).

The CEM stayed above 1 (c3_real 1.12–1.18), so a better predictor alone did not make a better
planner.

## c4 — horizon, multi-step loss, simulation content

Three experiments ([report](../results/campaign/BILAN_c4.md)).

**Planning horizon** (c3 checkpoints, no retraining): longer horizons bring c3_real from 1.097
(H = 4) to about 1 (H = 6: 0.988 [0.937–1.045]), never significantly below. Cosine, MSE and
per-patch weighted costs give the same results to within 0.01: the cost function is not the
bottleneck.

**Multi-step training loss** (`--rollout-horizon`):

| Training horizon | 8-step rollout error (vs identity) | CEM, H = 4 |
|---|---|---|
| 1 (one-step) | 0.359 | 1.036 [0.954–1.134] |
| 2 | 0.347 | 1.004 [0.937–1.089] |
| 4 | 0.323 | 1.041 [0.959–1.145] |
| 8 | **0.314** | **0.940** [0.872–1.017] |

Training on 8-step rollouts cut the rollout error by 12.5 % and gave the best planner of the
campaign, still with an interval that touches 1.

**Far goals:** with the goal 20 steps ahead (≈ 3 s), every model scores 1.19–1.32.

**Simulation content:** restricting the simulated data to episodes with objects, at equal
volume, did not help the transfer (LoRA 0.799 against 0.787).

## c5 — sub-goals from a reference demonstration

On the robot, the goal image can only come from a demonstration recorded earlier, in a slightly
different scene. A sub-goal tracker ([`src/subgoals.py`](../src/subgoals.py)) finds the closest
frame of a reference demonstration and aims a few frames further
([report](../results/campaign/BILAN_c5.md)).

| Goal | Multi-step model (RH 8) |
|---|---|
| same demonstration, 4 steps ahead (control) | 0.940 [0.872–1.017] |
| same demonstration, 20 steps ahead | 1.308 [1.205–1.433] |
| another demonstration, tracker, 4 steps ahead | 1.418 [1.307–1.562] |
| another demonstration, perfect time alignment | 1.476 [1.355–1.625] |

The tracker is not at fault: perfect alignment is just as bad. A frame of another demonstration
at the same stage of the task shows the duck elsewhere and the arm in another pose. The planner
then chases differences that no action can reduce.

## c6 — output parameterisation and the real baseline

([report](../results/campaign/BILAN_c6.md))

**Residual vs absolute output**, 30 epochs, frame-to-frame: both reach the same validation loss
(within 1 %), so the loss cannot tell them apart. Action sensitivity can:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-action-ranking-dark.svg">
  <img src="assets/results-action-ranking-light.svg" alt="Share of starts where the real action sequence ranks in the top 10 percent, by horizon: absolute output up to 86 percent, residual output around 30 percent, chance 10 percent." width="520">
</picture>

The played action sequence is ranked against 64 real sequences taken from other starts, by the
same cost the planner uses. With the absolute output, it lands in the planner's elite set
(top 10 %) in 86 % (lr 1e-4, shown) to 96 % (lr 3e-4) of starts at long horizons; with the
residual output, about a third of the time. The
ranking stops improving beyond a horizon of 8–12 steps.

**Planner, with the random-cost control:**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-planner-dark.svg">
  <img src="assets/results-planner-light.svg" alt="CEM ratios: absolute lr 1e-4 0.889, absolute lr 3e-4 0.952, residual lr 3e-4 0.960, residual lr 1e-4 0.980, random cost (control) 1.088." width="520">
</picture>

All four models beat the random control by a clear margin (paired bootstrap). Absolute output at
lr 1e-4 is significantly better than residual at the same learning rate (−0.091
[−0.118 ; −0.063]).

**Open question.** The model that ranks real sequences best (absolute, lr 3e-4) is not the one
that plans best (absolute, lr 1e-4). CEM does not choose among real sequences: it samples
Gaussian ones, and a sensitive model may give a good score to unrealistic sequences. Next test,
without a GPU: compare the predicted cost of the CEM plan with that of the true sequence.

**Shared bias ruled out.** Two different models gave almost the same error with borrowed goals
in c5. c6 showed their plans differ (2.1 × the seed-to-seed noise floor). The agreement was a
coincidence of averages.

## Where this leaves the robot

- The offline pipeline works: a predictor that uses the action, a planner that beats the honest
  control with the goal taken from the same demonstration.
- The scenario the robot needs, a goal image from another recording or far in the future, does
  not work yet. Until the planner beats the random control in that scenario, running
  [`09_robot_mpc.py`](../scripts/09_robot_mpc.py) with `--execute` would not perform the task.
- Next steps, by expected value: train the absolute model longer (still improving at 30
  epochs); sample CEM candidates from a bank of real action sequences or penalise unrealistic
  ones; record a goal demonstration in the robot's actual scene.

## Cost

Campaigns c4, c5 and c6 cost **2.83 $, 1.93 $ and 1.29 $** of rented RTX 4090 time (vast.ai), as
recorded in their reports.
