# Architecture

LeWM-Robot is a **latent world model** for the SO-101 arm: it predicts how the scene will look,
in the feature space of a frozen vision model, after the arm executes an action. A planner then
searches, through that model, for the actions that bring the scene closest to a goal image.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img src="assets/architecture-light.svg" alt="Architecture diagram of LeWM-Robot" width="100%">
</picture>

This page describes each component and, for each design decision, the measurement that motivated
it. The measurements come from the training campaigns summarised in [results.md](results.md).

## Vocabulary

| Term | Meaning here |
|---|---|
| **Latent state** *z* | The fused DINOv3 patch features of the two camera images at one instant: 392 tokens × 384 dimensions. |
| **Predictor** | The network that maps (*z*ₜ, action *a*ₜ) to the predicted latent ẑ some frames later. |
| **Rollout** | Applying the predictor several times in a row, feeding each prediction back as input. |
| **Frameskip *k*** | The predictor jumps *k* video frames per step (at 30 fps, *k* = 5 is 1/6 s). |
| **Identity baseline** | Predicting "nothing moves" (ẑₜ₊ₖ = *z*ₜ). A useful model must beat it; `ratio vs identity` < 1. |
| **CEM** | Cross-Entropy Method: sample candidate action sequences from a Gaussian, keep the best, refit the Gaussian, repeat. |
| **MPC** | Model-predictive control: plan a sequence, execute only its first action, observe, plan again. |
| **LoRA** | Low-Rank Adaptation: small trainable matrices added to frozen layers, used here to adapt a simulation-trained predictor to real data. |

## 1. Perception — frozen DINOv3

[`src/encoders.py`](../src/encoders.py)

- Model: `facebook/dinov3-vits16-pretrain-lvd1689m` (ViT-S/16, 21 M parameters), **frozen**.
  DINOv2 (`facebook/dinov2-*`) is supported as an ungated fallback.
- Each 640×480 frame is resized to 224×224 and encoded into **196 patch tokens of 384
  dimensions**. The class token and DINOv3's 4 register tokens are dropped; the patch size and
  the number of registers are read from the loaded model rather than hard-coded (DINOv2 uses
  14-pixel patches, so 256 tokens).
- Weights in bf16 with PyTorch's scaled-dot-product attention on GPU; outputs are returned in
  fp32.

**Why frozen features?** Generating pixels is expensive and wastes capacity on textures that do
not matter for control. Self-supervised DINO features already separate objects and parts, so the
world model only has to learn how they move.

### Encoding once — [`src/latents.py`](../src/latents.py), [`scripts/02_encode_dataset.py`](../scripts/02_encode_dataset.py)

Every frame of the dataset is encoded **once**, in bf16, and stored with the episode index,
actions and joint states. Training pairs (*t*, *t*+*k*) are built afterwards, so the frameskip
can be changed without re-encoding. The full real dataset with one augmented pass is about
16 GB, small enough to sit in the VRAM of a 24 GB GPU during training.

Online image augmentation (random crop, blur, colour jitter, sensor noise, the same draw for both
cameras) is applied before encoding: [`src/augmentation.py`](../src/augmentation.py).

## 2. Multi-camera fusion

[`src/fusion.py`](../src/fusion.py), [`scripts/03_compare_fusion.py`](../scripts/03_compare_fusion.py)

The front camera sees the whole scene; the wrist camera sees the gripper and the object up
close. Four strategies were compared by training a small MLP probe to recover the action from
the fused latent:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-fusion-dark.svg">
  <img src="assets/results-fusion-light.svg" alt="Fusion comparison: bidirectional cross-attention 0.141, concatenation 0.184, concatenation with view embedding 0.186, late pooled fusion 0.187." width="520">
</picture>

**Bidirectional cross-attention** wins: the wrist tokens attend to the front tokens and the
reverse, each with a residual connection and a LayerNorm, and both sets are concatenated
(392 tokens, ~1.2 M parameters).

**Frozen during predictor training.** The training target ẑₜ₊ₖ also goes through the fusion.
When the fusion is trained together with the predictor, it learns to map every image to the same
latent, which makes the loss trivially small: the variance across examples dropped 170-fold in
100 steps. The fusion is therefore trained once with the action probe, then frozen
(`04 --train-fusion` exists but detaches the target and is not recommended).

## 3. Dynamics — the predictor

[`src/predictor.py`](../src/predictor.py), [`scripts/04_train_predictor.py`](../scripts/04_train_predictor.py)

A transformer in the style of DINO-WM:

- input: the 392 latent tokens plus **one action token** (a linear projection of the 6 joint
  values), with learned positional embeddings;
- 6 transformer blocks (384-d, pre-norm, multi-head self-attention, MLP), about **11 M
  parameters**;
- output: the 392 tokens of the predicted latent.

Options that the campaigns tested, and what was kept:

| Option | Flag | Finding |
|---|---|---|
| Frameskip | `--frameskip 5` | At 30 fps the arm moves very little between two frames. Predicting 5 frames ahead made the model depend on the action: shuffling the actions multiplies the validation error by 3.5 (×1.4 with delta actions). |
| Action encoding | `--action-mode absolute\|delta` | Absolute joint targets or target − current state; actions are z-scored per joint with statistics stored in the checkpoint. |
| Output | `--residual` | Residual output (ẑ = *z* + head(·), head initialised at zero) starts exactly at the identity baseline. It reaches the same validation loss as the absolute output but **ignores the action** and plans worse: dropped. |
| Multi-step loss | `--rollout-horizon H` | Trains on *H*-step rollouts with gradient checkpointing. *H* = 8 cut the 8-step rollout error by 12.5 % and gave the best planner of campaign c4. |
| Checkpoint selection | `--select-on rollout` | Select on the rollout error rather than the one-step error. |

**Validation is split by episode** ([`src/data.py`](../src/data.py)): consecutive frames are
almost identical, and a split by pair left about 96 % of validation pairs sharing a frame with a
training pair. Whole episodes (8 of 40) are held out, and augmented copies never cross the split.

**Metrics.** The validation loss alone did not tell a usable model from a useless one. Each run
also logs the ratio to the identity baseline, and the diagnostics of
[`scripts/10_action_sensitivity.py`](../scripts/10_action_sensitivity.py) measure whether the
predictor actually distinguishes actions: rank of the true action among alternatives
(`true_rank`) and how often it falls in the CEM's elite set (`elite_hit`).

## 4. Sim-to-real adaptation — LoRA

[`src/lora.py`](../src/lora.py), [`scripts/05_train_lora.py`](../scripts/05_train_lora.py)

The predictor can be trained on the Isaac Sim dataset, then frozen; LoRA adapters (rank 4–16)
are injected into the attention projections (q, k, v, o) and trained on the real
demonstrations. The adapters can be merged back into the weights for inference.

The simulation data come from [`Sim-to-Real-SO-101-Robot/`](../Sim-to-Real-SO-101-Robot/), our
adaptation of NVIDIA's Isaac Sim SO-101 workshop: scripted reaching, pushing and free play, with
randomised scene colours and objects.

## 5. Planning — CEM

[`src/planner.py`](../src/planner.py), [`scripts/08_eval_planner.py`](../scripts/08_eval_planner.py)

1. Encode the current images and the goal image into *z*ₜ and *z*_goal.
2. Sample *N* = 1 000 action sequences of length *H* from a Gaussian, clipped to each joint's
   range (in normalised units).
3. Roll every sequence out through the predictor (bf16, in chunks to bound memory).
4. Score each sequence by `1 − cos(ẑₜ₊ₕ, z_goal)` (`mse` and a per-patch weighted MSE are also
   available).
5. Keep the best 10 %, refit the mean and standard deviation, repeat 3 times.
6. Return the mean sequence; its first action is executed.

Offline evaluation (`08`) plans from 128 starts in the validation episodes and compares the first
planned action with the action actually demonstrated. The score is the ratio of its error to the
error of the dataset's mean action, with a 95 % bootstrap confidence interval. A `random` cost
gives the control: what CEM returns when the cost carries no information.

## 6. Control — MPC on the real arm

[`src/control.py`](../src/control.py), [`scripts/09_robot_mpc.py`](../scripts/09_robot_mpc.py)

The control loop reads both cameras, encodes, plans with CEM (warm-started from the previous
plan shifted by one step), and sends the first action as a joint target. Each step is clamped
to at most 15° per joint away from the current state (`--max-step-deg`), on top of LeRobot's own
limits. Without `--execute` the loop runs **dry**: it plans and logs but does not move the arm.
Goals can be a saved image, a frame of a recorded episode, or a moving sub-goal that follows a
reference demonstration ([`src/subgoals.py`](../src/subgoals.py)).

The loop has been tested against a simulated robot with the real encoder. It has not yet been run
successfully on the physical arm: see [results.md](results.md#where-this-leaves-the-robot).

## Engineering notes

- **One config, many machines.** [`configs/default.yaml`](../configs/default.yaml) sets
  everything to `auto` (precision, where latents live, workers); [`configs/rtx4090.yaml`](../configs/rtx4090.yaml)
  only lists what changes. GPU scripts cap the board at 80 % of its power limit by default.
- **Unattended campaigns.** [`scripts/campaign.py`](../scripts/campaign.py) runs sweeps from a
  YAML file, skips finished runs, resumes interrupted ones at their last epoch, survives a failed
  run and projects the remaining time from measured epoch durations.
- **Reproducibility.** Fixed seeds, atomic checkpoint writes, action statistics and frameskip
  stored in every checkpoint, optional [Weights & Biases](experiment-tracking.md) tracking.
- **Offline clusters.** The loaders accept local dataset paths and fail fast with an actionable
  message when a model is missing from the cache.
