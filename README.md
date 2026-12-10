<p align="center">
  <img src="docs/assets/banner.png" alt="LeWM-Robot: a latent world model that plans robot-arm motions from camera images" width="100%">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="#team">Team</a>
</p>

<p align="center">
  <img alt="Python 3.10–3.12" src="https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.10" src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="LeRobot 0.5.1" src="https://img.shields.io/badge/LeRobot-0.5.1-FFD21E?logo=huggingface&logoColor=black">
  <img alt="Encoder: DINOv3" src="https://img.shields.io/badge/encoder-DINOv3-0467DF?logo=meta&logoColor=white">
  <img alt="Isaac Sim" src="https://img.shields.io/badge/sim-Isaac%20Sim-76B900?logo=nvidia&logoColor=white">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Status: research prototype" src="https://img.shields.io/badge/status-research%20prototype-orange">
</p>

**LeWM-Robot** teaches a low-cost [SO-101](https://github.com/TheRobotStudio/SO-ARM100) robot arm
to *imagine* what its cameras will see after it moves, then uses that imagination to choose its
next move. Instead of learning one task by imitation, it learns the arm's **dynamics** in the
feature space of a frozen [DINOv3](https://arxiv.org/abs/2508.10104) vision model, so that any
goal image can, in principle, be reached by **planning**, with no new training.

<p align="center">
  <img src="docs/assets/demo-real-robot.gif" alt="SO-101 arm picking a blue rubber duck and dropping it into a cardboard box, seen from a front camera and a wrist camera" width="100%">
  <br>
  <sub>One of the 40 recorded demonstrations the model learns from (front and wrist cameras, 2× speed).
  Task: <i>pick the blue rubber duck and place it in the cardboard box.</i></sub>
</p>

> [!NOTE]
> **Research prototype.** The world model and the planner are trained and evaluated **offline**, on
> recorded demonstrations. The closed-loop controller for the real arm is written
> ([`scripts/09_robot_mpc.py`](scripts/09_robot_mpc.py)) and tested against a simulated robot,
> but it has **not** solved the task on hardware yet. The [results](#results) below say what works
> and what does not.

## Why a world model?

Most robot-learning projects train a **policy**: a network that maps an image straight to an
action, for one task. A **world model** learns something more general: *given what I see now and
the action I take, what will I see next?* Once that is learned, a **planner** can search, at run
time, for the actions whose predicted outcome looks like a goal image.

LeWM-Robot follows the recipe of [DINO-WM](https://arxiv.org/abs/2411.04983) (Zhou et al., 2024)
and adapts it to a real, cheap, two-camera arm:

- the world is represented by the **patch features of a frozen DINOv3 encoder**, not by pixels,
  so the model never has to generate images;
- a **transformer** predicts how those features change under a 6-joint action;
- the **Cross-Entropy Method (CEM)** searches action sequences against that model, and the arm
  replays only the first action before planning again (**model-predictive control**, MPC).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Architecture: front and wrist images go through a frozen DINOv3 encoder, a cross-attention fusion and a transformer predictor; a CEM planner uses the predictor to reach a goal image and the SO-101 arm runs the first action before re-planning." width="100%">
</picture>

| Step | What happens | Where |
|---|---|---|
| **1. Encode** | Each camera frame (front + wrist) goes through **DINOv3 ViT-S/16**, frozen: 196 patch tokens of 384 dimensions per image. | [`src/encoders.py`](src/encoders.py) |
| **2. Fuse** | A **bidirectional cross-attention** lets the wrist view attend to the front view and the reverse, giving 392 tokens, the latent state *z*. | [`src/fusion.py`](src/fusion.py) |
| **3. Predict** | A 6-layer **transformer** (~11 M parameters) takes *z* and an action token and predicts the latent state a few frames later. Trained with a one-step or multi-step loss. | [`src/predictor.py`](src/predictor.py) |
| **4. Plan** | **CEM** samples 1 000 action sequences, rolls each one out through the predictor, scores it by cosine distance to the goal latent, keeps the best 10 % and repeats 3 times. | [`src/planner.py`](src/planner.py) |
| **5. Act** | The arm executes the first action, with per-joint safety limits, observes again and re-plans. | [`src/control.py`](src/control.py) |

### Sim-to-real

Real demonstrations are expensive, so the predictor can first be trained on simulated episodes
from a **5 000-episode** Isaac Sim dataset with **domain randomisation** (scene colours, objects),
then adapted to the real arm with small **LoRA** adapters (low-rank weight updates)
trained on the 40 real demonstrations.

<p align="center">
  <img src="docs/assets/sim-domain-randomization.jpg" alt="Six simulated SO-101 scenes with randomised wall and floor colours, some with cubes and spheres" width="80%">
  <br>
  <sub>Frames from the simulated dataset: same arm, randomised scenes.</sub>
</p>

### Data

| Dataset | Source | Episodes | Frames | Content |
|---|---|---:|---:|---|
| [`divisio74/duck_dataset_v3`](https://huggingface.co/datasets/divisio74/duck_dataset_v3) | real SO-101, recorded with LeRobot | 40 | 17 518 | front + wrist cameras (640×480, 30 fps), 6 joint targets, 1 task |
| [`OctoEnSueur/so101_sim_wm`](https://huggingface.co/datasets/OctoEnSueur/so101_sim_wm) | Isaac Sim | 5 000 | 881 942 | same cameras and joints; reaching, pushing, free play and counterfactual pairs |

Both datasets use the [LeRobot](https://github.com/huggingface/lerobot) format and are public
under Apache-2.0.

## Results

Everything below is measured **offline** on the 8 validation demonstrations (the split is by
episode, so no frame of a validation demo is seen in training). The numbers come from the
campaign outputs in [`results/campaign/`](results/campaign/) and the charts are regenerated by
[`docs/figures/make_figures.py`](docs/figures/make_figures.py).

<table>
  <tr>
    <td width="50%">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-action-ranking-dark.svg">
        <img src="docs/assets/results-action-ranking-light.svg" alt="Share of validation starts where the real action sequence ranks in the top 10 percent of candidates, by planning horizon: absolute output rises from 33 to 86 percent, residual output stays around 30 percent, chance is 10 percent." width="100%">
      </picture>
    </td>
    <td width="50%">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-planner-dark.svg">
        <img src="docs/assets/results-planner-light.svg" alt="CEM planning error relative to the mean action, with 95 percent confidence intervals: absolute output lr 1e-4 0.889, absolute lr 3e-4 0.952, residual lr 3e-4 0.960, residual lr 1e-4 0.980, random-cost control 1.088." width="100%">
      </picture>
    </td>
  </tr>
</table>

**What works**

- **The model does use the action, once it is set up right.** The first models, which predicted
  the next frame (the arm barely moves in 1/30 s) as a *change* of the latent, mostly ignored the
  action. Two changes fixed it. Predicting **5 frames ahead**: shuffling the actions now
  multiplies the validation error by **3.5** ([log](results/remote_logs/c3/test_fs.log)).
  Predicting the next latent **directly** instead of its change: same validation loss, but the
  action is actually used (chart on the left).
- **Ranking real motions.** Put the action sequence that was really played among 64 real
  sequences taken from other moments: the predictor ranks it in the top 10 % for **86 %** of
  validation starts at a 20-step horizon (chance: 10 %).
- **Planning beats the controls offline.** With the best model, the first action chosen by CEM is
  **11 % closer** to the demonstrated action than the dataset's mean action (ratio 0.889,
  95 % CI 0.864–0.914), and clearly better than the same CEM driven by a **random cost**
  (1.088), the honest baseline.
- **Fusion choice backed by data.** Bidirectional cross-attention keeps the most action
  information of the four fusion strategies tested (probe error 0.141 against 0.184–0.187).

**What does not work yet**

- **Far goals.** When the goal image is 20 steps (≈ 3 s) ahead, every model plans worse than the
  mean action (ratios 1.19–1.32).
- **Goals borrowed from another demonstration**, as the real robot would need, do even worse than
  the random-cost control (1.42).
- **Simulation pre-training + LoRA** has not beaten training on the real data alone so far.

The full research log, campaign by campaign (c1 → c6, with confidence intervals, costs and dead
ends), is in **[docs/results.md](docs/results.md)**.

## Quick start

Requirements: Linux or WSL2, Python 3.10–3.12, an NVIDIA GPU for training (the code also runs on
CPU for tests), `ffmpeg`, and a Hugging Face token with access to the
[gated DINOv3 weights](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).

```bash
git clone https://github.com/PoCInnovation/LeWM-Robot.git
cd LeWM-Robot

make install                 # venv + PyTorch (CUDA 12.8) + dependencies + LeRobot 0.5.1
export HF_TOKEN=hf_...       # or put it in configs/hf_token.txt (git-ignored)

make check                   # GPU kernels + DINOv3 sanity check
make smoke                   # tiny end-to-end run: encode → fuse → train → plan
make test                    # unit tests (CPU)
```

Full pipeline and training campaigns:

```bash
make run                                   # stages 01 → 06 on the real dataset

# unattended campaign: list the runs, then run them (resumable)
python scripts/campaign.py --campaign configs/campaign_c6_residual.yaml --dry-run
python scripts/campaign.py --campaign configs/campaign_c6_residual.yaml

python scripts/08_eval_planner.py --help   # offline CEM evaluation with confidence intervals
```

Step-by-step instructions, every script and every option: **[docs/getting-started.md](docs/getting-started.md)**.

## Repository layout

```
LeWM-Robot/
├── src/                        library: encoder, fusion, predictor, LoRA, CEM planner, MPC control
├── scripts/
│   ├── 00–01                   hardware and encoder checks
│   ├── 02_encode_dataset.py    DINOv3 latents for every frame (bf16, cached once)
│   ├── 03_compare_fusion.py    multi-camera fusion benchmark
│   ├── 04_train_predictor.py   world-model training (one-step or multi-step, frameskip, resume)
│   ├── 05_train_lora.py        sim → real adaptation
│   ├── 06–09                   demo, benchmark, offline planner evaluation, real-robot MPC loop
│   ├── 10–11                   diagnostics: action sensitivity, shared bias between models
│   └── campaign.py             unattended training campaigns from a YAML file
├── configs/                    default.yaml, rtx4090.yaml and one YAML per campaign
├── tests/                      pytest suite (CPU)
├── results/campaign/           metrics, logs and reports of every campaign (no checkpoints)
├── data_augmentation/          offline augmentation tool for LeRobot datasets
├── Sim-to-Real-SO-101-Robot/   Isaac Sim scenes and data generation (based on NVIDIA's workshop)
└── docs/                       documentation, figures and their generators
```

## Documentation

| Document | Content |
|---|---|
| [Architecture](docs/architecture.md) | every component, the design decisions and the measurements behind them |
| [Getting started](docs/getting-started.md) | installation, pipeline, scripts, campaigns, tests |
| [Results](docs/results.md) | research log of campaigns c1 → c6 |
| [Cloud GPU training](docs/deployment.md) *(in French)* | RTX 5090 / rented RTX 4090 setup, tuning, troubleshooting |
| [Experiment tracking](docs/experiment-tracking.md) *(in French)* | Weights & Biases integration |
| [Simulation](Sim-to-Real-SO-101-Robot/SIMULATION.md) *(in French)* | Isaac Sim data generation |

## Hardware

<img align="right" src="docs/assets/so101-follower.jpg" alt="SO-101 follower arm" width="260">

The **SO-101** is an open-source, 3D-printable arm with six motors: shoulder pan, shoulder lift,
elbow flex, wrist flex, wrist roll and gripper. Our setup adds two cameras: one fixed in front
of the scene and one on the wrist. Each action is the vector of six joint targets.

<sub>Photo: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), Apache-2.0.</sub>

<br clear="right">

## Team

Built by a team of [PoC Innovation](https://www.poc-innovation.fr/).

| [<img src="https://github.com/A-Kamil.png?size=85" width=85><br><sub>A-Kamil</sub>](https://github.com/A-Kamil) | [<img src="https://github.com/divisio74.png?size=85" width=85><br><sub>divisio74</sub>](https://github.com/divisio74) | [<img src="https://github.com/edouardsilvestre.png?size=85" width=85><br><sub>edouardsilvestre</sub>](https://github.com/edouardsilvestre) | [<img src="https://github.com/AlexandreRsll.png?size=85" width=85><br><sub>AlexandreRsll</sub>](https://github.com/AlexandreRsll) | [<img src="https://github.com/SachaHenneveux.png?size=85" width=85><br><sub>SachaHenneveux</sub>](https://github.com/SachaHenneveux) |
| :---: | :---: | :---: | :---: | :---: |

Want to contribute? Read the [contributing guide](CONTRIBUTING.md).

## Acknowledgements

- [DINO-WM](https://github.com/gaoyuezhou/dino_wm) (Zhou et al., 2024), the approach this project adapts.
- [DINOv3](https://github.com/facebookresearch/dinov3) by Meta AI. Its weights are gated and
  distributed under their own license, separate from this repository's.
- [LeRobot](https://github.com/huggingface/lerobot) by Hugging Face, for the dataset format and the robot drivers.
- [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100) by TheRobotStudio.
- [Sim-to-Real SO-101 Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop) by
  NVIDIA, Apache-2.0, on which [`Sim-to-Real-SO-101-Robot/`](Sim-to-Real-SO-101-Robot/) is based.

Image credits are listed in [docs/assets/CREDITS.md](docs/assets/CREDITS.md).

## License

[Apache-2.0](LICENSE).

<p align="center">
  <a href="https://www.linkedin.com/company/pocinnovation/mycompany/"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"></a>
  <a href="https://www.instagram.com/pocinnovation/"><img src="https://img.shields.io/badge/Instagram-E4405F?style=for-the-badge&logo=instagram&logoColor=white" alt="Instagram"></a>
  <a href="https://twitter.com/PoCInnovation"><img src="https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white" alt="Twitter"></a>
  <a href="https://discord.com/invite/Yqq2ADGDS7"><img src="https://img.shields.io/badge/Discord-7289DA?style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://www.poc-innovation.fr/"><img src="https://img.shields.io/badge/WebSite-1a2b6d?style=for-the-badge&logo=GitHub%20Sponsors&logoColor=white" alt="Website"></a>
</p>

<p align="center"><sub>Made with ❤️ by PoC</sub></p>
