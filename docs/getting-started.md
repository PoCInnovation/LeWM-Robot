# Getting started

## Requirements

- Linux or WSL2 (Windows natively through [`run_windows.ps1`](../run_windows.ps1)).
- Python 3.10–3.12 (3.12 recommended for LeRobot).
- An NVIDIA GPU with a recent driver for training. Every script also runs on CPU, slowly; the
  test suite needs no GPU.
- `ffmpeg` for video decoding (`sudo apt install ffmpeg`). If `torchcodec` cannot load its FFmpeg
  libraries, the loaders fall back to PyAV automatically.
- A [Hugging Face](https://huggingface.co/settings/tokens) token whose account has accepted the
  [DINOv3 license](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) (the weights
  are gated).
- Disk: about 16 GB for the encoded real dataset, plus the datasets themselves.

## Install

```bash
git clone https://github.com/PoCInnovation/LeWM-Robot.git
cd LeWM-Robot
make install
```

`make install` creates `.venv`, installs PyTorch 2.10 built for CUDA 12.8, the dependencies of
[`requirements_wm.txt`](../requirements_wm.txt) and LeRobot 0.5.1, then checks the GPU.
To do it by hand:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_wm.txt
pip install "lerobot==0.5.1" -c requirements_wm.txt
```

### Hugging Face token

Never commit a token. Either export it for the session:

```bash
export HF_TOKEN=hf_...
```

or write it to `configs/hf_token.txt`, which is listed in `.gitignore` and read by `bench.sh`,
the `Makefile` and the Windows scripts. `HF_TOKEN` takes precedence over the file.

## First run

```bash
make check     # CUDA kernels used by training, then a DINOv3 forward pass
make smoke     # miniature pipeline (200 pairs, 2 epochs), a few minutes
make test      # pytest suite
```

Run `make smoke` first on any new machine: it goes through every stage with tiny settings and
catches installation problems before a long run.

## The pipeline, stage by stage

| Stage | Script | Output |
|---|---|---|
| Hardware check | `00_check_gpu.py` | CUDA, bf16, attention and fused-optimizer kernels |
| Encoder check | `01_test_dinov3.py` | throughput, bf16 vs fp32 agreement |
| Encode | `02_encode_dataset.py` | `results/encoded/encoded_data.pt`: DINOv3 latents of every frame, actions, states |
| Fusion | `03_compare_fusion.py` | `results/fusion_comparison.json` and the trained fusion weights |
| Predictor | `04_train_predictor.py` | predictor checkpoint, with action statistics and frameskip |
| LoRA | `05_train_lora.py` | LoRA adapters trained on real demonstrations |
| Demo | `06_inference_demo.py` | plans one action from a dataset image toward a goal image |
| Benchmark | `07_benchmark.py` | timed mini-trainings to estimate a full run on this GPU |
| Planner evaluation | `08_eval_planner.py` | CEM ratio with 95 % CI on validation starts |
| Robot loop | `09_robot_mpc.py` | MPC on the real SO-101 (dry run unless `--execute`) |
| Diagnostics | `10_action_sensitivity.py`, `11_shared_bias.py`, `compare_cem.py` | action sensitivity, error correlation between models, paired comparison of two CEM evaluations |

`make run` chains stages 01 → 06 through [`run_local.sh`](../run_local.sh), one log per stage in
`logs/`. Useful variables:

```bash
PY_CONFIG=configs/rtx4090.yaml make run            # rented 24 GB GPU
SKIP_ENCODE=1 make run                              # reuse results/encoded/encoded_data.pt
REAL_DATASET=divisio74/duck_dataset_v3 \
DATASET_ID=OctoEnSueur/so101_sim_wm make run        # train on simulation, then LoRA on real data
TRAIN_ARGS="--n-epochs 30 --frameskip 5 --action-mode delta" make run
```

Each script documents its options: `python scripts/<script>.py --help`.

### Main training options (`04_train_predictor.py`)

| Option | Default | Effect |
|---|---|---|
| `--frameskip k` | 1 | predict *k* frames ahead (5 in the later campaigns) |
| `--action-mode absolute\|delta` | absolute | joint targets, or target − current state |
| `--residual` | off | predict the change of the latent instead of the latent (not recommended, see [results](results.md#c6--output-parameterisation-and-the-real-baseline)) |
| `--rollout-horizon H` | 1 | multi-step loss over *H* chained predictions |
| `--select-on one_step\|rollout` | one_step | metric used to keep the best checkpoint |
| `--resume` | off | restart an interrupted run at its last epoch |
| `--train-fusion` | off | also train the fusion (target detached; not recommended) |
| `--compile` | off | `torch.compile` the predictor |

## Training campaigns

A campaign is a YAML file in [`configs/`](../configs/) that lists sweeps of `04`, optional LoRA
runs and CEM evaluations. [`scripts/campaign.py`](../scripts/campaign.py) runs it unattended:

```bash
python scripts/campaign.py --campaign configs/campaign_c6_residual.yaml --dry-run   # list runs and epochs
python scripts/campaign.py --campaign configs/campaign_c6_residual.yaml
```

- every run gets its own folder under `results/campaign/<name>/` with its log;
- finished runs are skipped and interrupted ones resume, so the command can simply be relaunched;
- a failing run is recorded and the campaign moves on;
- the best predictor is copied to `results/campaign/<name>/best_predictor.pt`, and the best CEM
  setting to `best.json`.

The campaigns used for [results.md](results.md) are `campaign_rtx4090.yaml` (c1),
`campaign_sim_lora.yaml` (c2), `campaign_fs5_*.yaml` (c3), `campaign_c4_*.yaml`,
`campaign_c5_*.yaml` and `campaign_c6_residual.yaml`.

Renting a GPU, power limits, memory budget and troubleshooting:
[deployment.md](deployment.md) (in French).

## Evaluate a planner offline

```bash
python scripts/08_eval_planner.py \
    --encoded-data results/encoded/encoded_data.pt \
    --predictor-ckpt results/campaign/c6_residual/best_predictor.pt \
    --horizon 10 --n-samples 1000 --n-iter 3 --cost cosine --n-starts 128
```

Add `--cost random` for the control run, and compare two outputs start by start with
`scripts/compare_cem.py`.

## Run on the real arm

[`scripts/09_robot_mpc.py`](../scripts/09_robot_mpc.py) drives an SO-101 through LeRobot. It
needs the calibration of the arm (`--robot-id`), both cameras placed as in the training dataset,
and a GPU on the robot's computer for real-time planning.

```bash
# 1. capture a goal image (scene in the desired final state)
python scripts/09_robot_mpc.py --port /dev/ttyACM0 --robot-id <id> \
    --wrist-cam 0 --front-cam 2 --save-goal results/goals/duck.pt

# 2. dry run: plans and logs, sends nothing to the motors
python scripts/09_robot_mpc.py --predictor-ckpt <checkpoint.pt> \
    --port /dev/ttyACM0 --robot-id <id> --wrist-cam 0 --front-cam 2 \
    --goal-file results/goals/duck.pt

# 3. execute (joint steps are clamped, --max-step-deg 15 by default)
... --execute

# without hardware, to test the chain
... --fake
```

> [!WARNING]
> The planner does not yet perform the task reliably (see
> [results](results.md#where-this-leaves-the-robot)). Keep the arm's workspace clear and a hand on
> the power switch when using `--execute`.

## Tests

```bash
python -m pytest tests/ -q
```

The suite runs on CPU (GPU-only tests are skipped) and covers the latent format, the training
fixes, multi-step rollouts, the campaign runner, the control loop with a fake robot, the
sub-goal tracker and the diagnostics.

## Regenerate the figures

```bash
python docs/figures/make_figures.py    # result charts, from results/campaign/
python docs/figures/make_diagram.py    # architecture diagram
```
