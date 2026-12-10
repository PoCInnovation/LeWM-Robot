"""Goals intermédiaires sur une démo de référence (src/subgoals.py, 08, 09) — CPU only."""

import importlib.util
from pathlib import Path

import pytest
import torch

from src.control import FakeRobot, image_to_chw, run_mpc
from src.subgoals import SubgoalTracker
from test_control import make_agent

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def trajectory(T=10, N=3, D=8, seed=0):
    """Démo jouet : latents distincts, le dernier égal au premier (bras au repos)."""
    z = torch.randn(T, N, D, generator=torch.Generator().manual_seed(seed))
    z[-1] = z[0]
    return z


def test_follows_the_demo_and_aims_lookahead_steps_ahead():
    z = trajectory()
    tr = SubgoalTracker(z, lookahead=3)
    for t in range(4):
        goal, g = tr.update(z[t] + 0.01)
        assert tr.index == t and g == t + 3 and torch.equal(goal, z[t + 3])


def test_start_scene_is_not_mistaken_for_the_end():
    z = trajectory()
    tr = SubgoalTracker(z, lookahead=2)
    tr.locate(z[0])
    assert tr.index == 0 and not tr.done


def arc(T=10, N=3, D=8):
    """Démo continue : la similarité décroît avec l'écart en pas."""
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(N, D, generator=g), torch.randn(N, D, generator=g)
    theta = torch.linspace(0, 1.5, T).view(T, 1, 1)
    return torch.cos(theta) * a + torch.sin(theta) * b


def test_never_goes_back_and_jumps_at_most_window_steps():
    z = arc()
    tr = SubgoalTracker(z, lookahead=2, window=3)
    tr.locate(z[8])                       # hors fenêtre : au plus loin, 0 + 3
    assert tr.index == 3
    tr.locate(z[1])                       # la scène « recule » : on reste
    assert tr.index == 3


def test_goal_is_clamped_to_the_last_frame_and_done_at_the_end():
    z = trajectory()
    tr = SubgoalTracker(z, lookahead=4, window=20)
    _, g = tr.update(z[8])
    assert g == 9 and not tr.done
    tr.update(z[9])
    assert tr.done and tr.progress == 1.0
    tr.reset()
    assert tr.index == 0


def test_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        SubgoalTracker(torch.zeros(1, 3, 8), lookahead=1)
    with pytest.raises(ValueError):
        SubgoalTracker(torch.zeros(5, 3, 8), lookahead=0)


def test_phase_chain_runs_from_the_episode_start_in_model_steps():
    eval_planner = load_script("08_eval_planner")
    row_of = {(0, f): f for f in range(12)}
    assert eval_planner.phase_chain(row_of, 0, 0, 11, 5) == [1, 6, 11]
    assert eval_planner.phase_chain(row_of, 0, 0, 10, 5) == [0, 5, 10]
    assert eval_planner.phase_chain(row_of, 0, 0, 3, 5) == [3]


def gray(value):
    return torch.full((3, 48, 64), value, dtype=torch.uint8)


def test_agent_follows_the_reference_and_logs_the_subgoal():
    robot = FakeRobot(height=48, width=64)
    agent = make_agent()
    agent.set_reference([(gray(v), gray(v)) for v in (0, 40, 80, 120, 160, 200)],
                        lookahead=2)
    obs = robot.get_observation()        # images aléatoires : gris moyen ≈ 127
    step = agent.act(image_to_chw(obs["wrist"]), image_to_chw(obs["front"]),
                     torch.zeros(6))
    assert step.ref_index == 3 and step.goal_index == 5


def test_mpc_stops_when_the_scene_matches_the_end_of_the_demo():
    robot = FakeRobot(height=48, width=64)
    agent = make_agent()
    agent.set_reference([(gray(0), gray(0)), (gray(128), gray(128))], lookahead=1)
    log = run_mpc(robot, agent, frameskip=5, max_steps=10, verbose=False)
    assert len(log) == 1 and log[0]["ref_index"] == 1 and log[0]["goal_index"] == 1


def test_set_goal_drops_the_reference():
    agent = make_agent()
    agent.set_reference([(gray(0), gray(0)), (gray(9), gray(9))], lookahead=1)
    agent.set_goal(gray(5), gray(5))
    assert agent.tracker is None and agent.z_goal is not None
