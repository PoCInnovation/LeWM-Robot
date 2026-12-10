"""Mesure de sensibilité à l'action (scripts/10) sur une dynamique jouet — CPU only."""

import importlib.util
from pathlib import Path

import torch

from src.latents import ActionStats, build_frame_index

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("sens", ROOT / "scripts" / "10_action_sensitivity.py")
sens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sens)

P, D = 4, 8
W = torch.randn(6, P * D, generator=torch.Generator().manual_seed(1))


def linear_data(n_frames=40):
    """z_{t+1} = z_t + W·a : l'action détermine entièrement le pas suivant."""
    g = torch.Generator().manual_seed(0)
    pair_frames = list(range(n_frames - 1))
    frames, idx_t, idx_t1 = build_frame_index(pair_frames, delta=1)
    actions = torch.randn(len(pair_frames), 6, generator=g)
    z = [torch.randn(P, D, generator=g)]
    for a in actions:
        z.append(z[-1] + (a @ W).view(P, D))
    z = torch.stack(z)
    return {"format_version": 2, "z_wrist": z, "z_global": torch.zeros_like(z),
            "idx_t": idx_t, "idx_t1": idx_t1, "action": actions,
            "episode_idx": torch.zeros(len(pair_frames), dtype=torch.long),
            "frame_idx": torch.tensor(pair_frames), "pair_id": torch.arange(len(pair_frames)),
            "is_augmented": torch.zeros(len(pair_frames), dtype=torch.long), "embed_dim": D}


class WristOnly(torch.nn.Module):
    def forward(self, zw, zg):
        return zw


class ActionDriven(torch.nn.Module):
    def forward(self, z, a):
        return z + 0.9 * (a @ W).view(-1, P, D)      # bonne direction, erreur non nulle


class Ignores(torch.nn.Module):
    def forward(self, z, a):
        return z + 0.0 * a.sum()


def run(predictor, monkeypatch):
    meta = {"action_stats": ActionStats(mean=[0.0] * 6, std=[1.0] * 6, low=[-9.0] * 6,
                                        high=[9.0] * 6, mode="absolute"),
            "frameskip": 1, "has_lora": False}
    monkeypatch.setattr(sens, "load_world_model", lambda *a: (predictor, WristOnly(), meta))
    return sens.measure(Path("toy.pt"), linear_data(), "all", {"seed": 0},
                        n_states=10, n_actions=16, seed=0, device="cpu")


def test_an_action_driven_predictor_ranks_the_true_action_first(monkeypatch):
    r = run(ActionDriven(), monkeypatch)
    assert r["true_rank"] == 0.0 and r["top1"] == 1.0
    assert r["spread_ratio"] > 0.5 and r["shuffled_ratio"] > 10
    assert all(v > 0 for v in r["joint_effect"].values())


def test_a_predictor_that_ignores_the_action_has_no_spread(monkeypatch):
    r = run(Ignores(), monkeypatch)
    assert r["spread_ratio"] == 0.0 and r["true_effect_ratio"] == 0.0
    assert abs(r["shuffled_ratio"] - 1.0) < 1e-6
    assert r["true_rank"] == 0.5 and r["top1"] == 0.0
    assert all(v == 0 for v in r["joint_effect"].values())


def run_horizons(predictor, monkeypatch, horizons=(1, 2, 3)):
    meta = {"action_stats": ActionStats(mean=[0.0] * 6, std=[1.0] * 6, low=[-9.0] * 6,
                                        high=[9.0] * 6, mode="absolute"),
            "frameskip": 1, "has_lora": False}
    monkeypatch.setattr(sens, "load_world_model", lambda *a: (predictor, WristOnly(), meta))
    return sens.measure_horizons(Path("toy.pt"), linear_data(), "all", {"seed": 0},
                                 list(horizons), n_states=8, n_actions=16, seed=0,
                                 device="cpu", elite_fraction=0.1)


def test_horizon_sweep_ranks_the_played_sequence_first_when_the_action_drives(monkeypatch):
    r = run_horizons(ActionDriven(), monkeypatch)
    assert set(r["horizons"]) == {"1", "2", "3"}
    for m in r["horizons"].values():
        assert m["true_rank"] == 0.0 and m["elite_hit"] == 1.0 and m["top1"] == 1.0
        assert m["cost_true"] < m["cost_identity"]


def test_horizon_sweep_is_chance_when_the_action_is_ignored(monkeypatch):
    r = run_horizons(Ignores(), monkeypatch)
    for m in r["horizons"].values():
        assert m["true_rank"] == 0.5 and m["elite_hit"] == 0.0 and m["top1"] == 0.0
        assert m["spread_vs_error"] == 0.0


def test_chains_stay_inside_one_episode():
    data = {"episode_idx": torch.tensor([0, 0, 0, 1, 1]), "frame_idx": torch.tensor([0, 1, 2, 3, 4])}
    assert sens.chains(data, torch.arange(5), 2, 1) == [[0, 1], [1, 2], [3, 4]]
