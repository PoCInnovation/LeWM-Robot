"""Biais partagé entre predictors (scripts/11) et comparaison appariée du CEM — CPU only."""

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bias = load_script("11_shared_bias")
compare = load_script("compare_cem")

g = torch.Generator().manual_seed(0)
DELTA = torch.randn(200, 64, generator=g)
COMMON = torch.randn(64, generator=g)


def run(e):
    return {"e": e, "delta": DELTA, "spread": torch.ones(len(e))}


def test_two_identities_agree_by_construction_but_share_no_residual():
    a, b = run(-DELTA.clone()), run(-DELTA.clone())
    p = bias.pair_metrics(a, b)
    assert p["cos_error"] > 0.999 and p["cos_global_bias"] > 0.999
    assert abs(p["cos_residual"]) < 1e-3
    assert bias.model_metrics(a)["identity_share"] > 0.999


def test_a_common_bias_off_the_motion_shows_in_the_residual():
    noise = lambda s: 0.1 * torch.randn(200, 64, generator=torch.Generator().manual_seed(s))
    shared = bias.pair_metrics(run(-0.8 * DELTA + COMMON + noise(1)),
                               run(-0.8 * DELTA + COMMON + noise(2)))
    own = bias.pair_metrics(run(-0.8 * DELTA + noise(1) + torch.randn(64, generator=g)),
                            run(-0.8 * DELTA + noise(2) + torch.randn(64, generator=g)))
    assert shared["cos_residual"] > 0.9
    assert abs(own["cos_residual"]) < 0.3


def per_start(maes, plans):
    return {"name": "x", "mae_first_ratio": sum(maes) / len(maes),
            "per_start": [{"episode": 0, "frame": i, "mae_first": m, "base_first": 1.0,
                           "plan_first": p} for i, (m, p) in enumerate(zip(maes, plans))]}


def test_paired_bootstrap_detects_a_small_constant_gap():
    base = [0.5 + 0.4 * (i % 7) / 7 for i in range(64)]
    a = per_start([m + 0.01 for m in base], [[0.0] * 6] * 64)
    b = per_start(base, [[0.5] * 6] * 64)
    d = compare.paired_diff(a["per_start"], b["per_start"])
    assert abs(d["diff_ratio"] - 0.01) < 1e-6 and d["diff_ratio_ci95"][0] > 0
    assert abs(compare.plan_gap(a["per_start"], b["per_start"]) - 0.5) < 1e-6
