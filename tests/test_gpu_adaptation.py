"""
Tests de l'adaptation GPU (RTX 5090) — CPU-only sauf les tests marqués GPU.

Lancer :  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.device as device_module
from src.device import (autocast_ctx, choose_data_device, configure_backend,
                        configure_power_limit, make_adamw, maybe_compile,
                        place_tensors, resolve_amp_dtype, resolve_num_workers,
                        unwrap)
from src.config import hardware_config
from src.planner import CEMConfig, CEMPlanner
from src.predictor import PredictorConfig, WorldModelPredictor
from src.lora import LoRAConfig, inject_lora, merge_lora
from src.device import validate_cuda_runtime
from src.fusion import CrossAttentionBidirectional


class TestBlackwellRuntime:
    @pytest.mark.parametrize("torch_version,cuda_version,compatible", [
        ("2.6.0+cu126", "12.6", False),
        ("2.10.0+cu126", "12.6", False),
        ("2.10.0+cu128", "12.8", True),
        ("2.10.0+cu130", "13.0", True),
    ])
    def test_runtime_versions(self, monkeypatch, torch_version, cuda_version, compatible):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.version, "cuda", cuda_version)
        monkeypatch.setattr(torch, "__version__", torch_version)
        if compatible:
            validate_cuda_runtime()
        else:
            with pytest.raises(RuntimeError, match="Blackwell sm_120"):
                validate_cuda_runtime()

    def test_cpu_optional_or_required(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        validate_cuda_runtime()
        with pytest.raises(RuntimeError, match="GPU CUDA indisponible"):
            validate_cuda_runtime(require_cuda=True)

    def test_ada_keeps_older_cuda_support(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
        monkeypatch.setattr(torch.version, "cuda", "12.6")
        validate_cuda_runtime()


def test_fusion_sdpa_matches_attention_reference():
    """Le chemin sans poids d'attention conserve sorties et gradients."""
    import copy
    torch.manual_seed(2)
    fusion = CrossAttentionBidirectional(dim=32, n_heads=4)
    ref = copy.deepcopy(fusion)
    zw, zg = torch.randn(2, 8, 32), torch.randn(2, 8, 32)
    actual = fusion(zw, zg)
    w, _ = ref.attn_w_to_g(zw, zg, zg, need_weights=True)
    g, _ = ref.attn_g_to_w(zg, zw, zw, need_weights=True)
    expected = torch.cat([ref.norm_w(zw + w), ref.norm_g(zg + g)], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    target = torch.randn_like(actual)
    (actual * target).sum().backward()
    (expected * target).sum().backward()
    for p, q in zip(fusion.parameters(), ref.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)


def test_benchmark_releases_models_after_oom(monkeypatch):
    import importlib.util
    import weakref
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts/07_benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    refs = []
    model_class = bench.WorldModelPredictor

    def build_model(cfg):
        # Le modèle de l'essai précédent ne doit plus occuper de mémoire.
        assert all(ref() is None for ref in refs)
        model = model_class(cfg)
        refs.append(weakref.ref(model))
        return model

    calls = 0

    def timed_step(fn, warmup, steps):
        nonlocal calls
        calls += 1
        fn()
        if calls == 1:
            raise torch.cuda.OutOfMemoryError("OOM simulé après backward")
        return 0.01

    monkeypatch.setattr(bench, "WorldModelPredictor", build_model)
    monkeypatch.setattr(bench, "time_steps", timed_step)
    data = {k: torch.randn(8, 4, 32) for k in
            ("z_wrist_t", "z_global_t", "z_wrist_t1", "z_global_t1")}
    data["action"] = torch.randn(8, 6)
    args = SimpleNamespace(batch_sizes=[2, 4], fusion="cross_attn_bd",
                           n_layers=1, steps=1, n_epochs=1)
    result = bench.bench_predictor({"seed": 42}, args, "cpu", None, data, 8)
    assert result["per_batch_size"]["2"] == {"oom": True}
    assert result["fastest_batch_size"] == 4
    assert all(ref() is None for ref in refs)


# ────────────────────────────────────────────────────────────────
# Helpers device
# ────────────────────────────────────────────────────────────────

class TestDeviceHelpers:
    def test_amp_dtype_cpu_is_none(self):
        assert resolve_amp_dtype("cpu", "auto") is None
        assert resolve_amp_dtype("cpu", "bf16") is None
        assert resolve_amp_dtype("cpu", "fp32") is None

    def test_amp_dtype_invalid(self):
        with pytest.raises(ValueError):
            resolve_amp_dtype("cpu", "int8")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
    def test_amp_dtype_cuda(self):
        assert resolve_amp_dtype("cuda", "fp32") is None
        assert resolve_amp_dtype("cuda", "fp16") is torch.float16
        if torch.cuda.is_bf16_supported():
            assert resolve_amp_dtype("cuda", "auto") is torch.bfloat16

    def test_autocast_ctx_disabled_on_cpu(self):
        x = torch.randn(4, 4)
        with autocast_ctx("cpu", None):
            assert (x @ x).dtype == torch.float32

    def test_num_workers(self):
        assert resolve_num_workers(3) == 3
        assert resolve_num_workers("5") == 5
        assert 0 <= resolve_num_workers("auto") <= 8
        assert resolve_num_workers(None) == resolve_num_workers("auto")

    def test_choose_data_device_cpu_fallbacks(self):
        assert choose_data_device(10 ** 9, "auto", "cpu").type == "cpu"
        assert choose_data_device(10 ** 9, "cpu", "cpu").type == "cpu"
        assert choose_data_device(10 ** 9, "cuda", "cpu").type == "cpu"

    def test_place_tensors_cpu(self):
        t = {"a": torch.randn(10, 4), "b": torch.randn(10)}
        out, dev = place_tensors(t, "auto", "cpu", verbose=False)
        assert dev.type == "cpu"
        assert torch.equal(out["a"], t["a"])
        assert torch.equal(out["a"][torch.tensor([1, 3])], t["a"][[1, 3]])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
    def test_place_tensors_cuda(self):
        t = {"a": torch.randn(10, 4)}
        out, dev = place_tensors(t, "cuda", "cuda", verbose=False)
        assert dev.type == "cuda" and out["a"].device.type == "cuda"
        # indexation avec un index CPU → reste sur le GPU
        assert out["a"][torch.tensor([0, 2])].device.type == "cuda"

    def test_configure_backend_noop_on_cpu(self):
        configure_backend(verbose=False)   # ne doit pas lever sans GPU

    def test_power_limit_noop_on_cpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert configure_power_limit(verbose=False) is None

    def test_power_limit_is_applied_and_verified(self, monkeypatch):
        queries = iter([
            (575.0, 575.0, 200.0, 600.0),
            (460.0, 575.0, 200.0, 600.0),
        ])
        set_calls = []
        restore_calls = []
        device_module._POWER_LIMIT_STATES.clear()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(device_module, "_find_nvidia_smi", lambda: "nvidia-smi")
        monkeypatch.setattr(device_module, "_query_power_limits",
                            lambda executable, index: next(queries))
        monkeypatch.setattr(device_module, "_set_power_limit",
                            lambda executable, index, watts: set_calls.append((index, watts)))
        monkeypatch.setattr(device_module.atexit, "register",
                            lambda fn, *args: restore_calls.append((fn, args)))

        assert configure_power_limit(verbose=False) == 460.0
        assert set_calls == [(0, 460.0)]
        assert device_module._POWER_LIMIT_STATES[0] == ("nvidia-smi", 575.0)
        assert len(restore_calls) == 1
        device_module._POWER_LIMIT_STATES.clear()

    def test_power_limit_fails_closed(self, monkeypatch):
        device_module._POWER_LIMIT_STATES.clear()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(device_module, "_find_nvidia_smi", lambda: None)
        with pytest.raises(RuntimeError, match="Impossible de garantir"):
            configure_power_limit(required=True, verbose=False)

    @pytest.mark.parametrize("percent", [0, 101])
    def test_power_limit_rejects_invalid_percentage(self, monkeypatch, percent):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        with pytest.raises(ValueError):
            configure_power_limit(percent=percent, verbose=False)

    def test_maybe_compile_disabled_returns_same(self):
        m = torch.nn.Linear(2, 2)
        assert maybe_compile(m, enabled=False) is m
        assert unwrap(m) is m

    def test_make_adamw_cpu(self):
        m = torch.nn.Linear(4, 4)
        opt = make_adamw(m.parameters(), 1e-3, 1e-4, "cpu")
        assert isinstance(opt, torch.optim.AdamW)

    def test_hardware_config_defaults_and_override(self):
        hw = hardware_config({})
        assert hw["precision"] == "auto" and hw["tf32"] is True
        assert hw["power_limit_percent"] == 80
        assert hw["power_limit_required"] is True
        hw = hardware_config({"hardware": {"precision": "fp32", "compile": True}})
        assert hw["precision"] == "fp32" and hw["compile"] is True
        assert hw["data_device"] == "auto"       # défaut conservé


# ────────────────────────────────────────────────────────────────
# CEM planner : chunks + autocast
# ────────────────────────────────────────────────────────────────

class _LinearWorld(torch.nn.Module):
    """Monde jouet : z' = z + W·a (l'action pousse le latent linéairement)."""

    def __init__(self, N=8, D=16, A=6):
        super().__init__()
        torch.manual_seed(7)
        self.W = torch.nn.Parameter(torch.randn(A, N * D) * 0.05,
                                    requires_grad=False)
        self.N, self.D = N, D

    def forward(self, z, a):
        delta = (a @ self.W).reshape(-1, self.N, self.D)
        return z + delta


class TestCEMGpuOptions:
    def test_chunked_rollout_matches_unchunked(self):
        """Le découpage en chunks ne change pas le résultat."""
        N, D, A = 8, 16, 6
        world = _LinearWorld(N, D, A)
        z0, zg = torch.randn(N, D), torch.randn(N, D)
        outs = []
        for chunk in (0, 7):
            cfg = CEMConfig(horizon=3, n_samples=32, n_elites=4, n_iterations=2,
                            action_dim=A, device="cpu", rollout_chunk=chunk,
                            precision="fp32")
            torch.manual_seed(0)
            outs.append(CEMPlanner(world, cfg).plan(z0, zg))
        assert torch.allclose(outs[0], outs[1], atol=1e-6)

    def test_precision_auto_is_off_on_cpu(self):
        planner = CEMPlanner(_LinearWorld(), CEMConfig(device="cpu", precision="auto"))
        assert planner.amp_dtype is None

    def test_cost_decreases_toward_reachable_goal(self):
        N, D, A = 8, 16, 6
        world = _LinearWorld(N, D, A)
        z0 = torch.randn(N, D)
        a_star = torch.tensor([1.0, -0.5, 0.7, 0.2, -1.0, 0.4])
        with torch.no_grad():
            z_goal = world(z0.unsqueeze(0), a_star.unsqueeze(0))[0]
        cfg = CEMConfig(horizon=1, n_samples=256, n_elites=16, n_iterations=4,
                        action_dim=A, action_low=-2.0, action_high=2.0,
                        cost_type="mse", device="cpu", rollout_chunk=100)
        torch.manual_seed(0)
        actions, diag = CEMPlanner(world, cfg).plan(z0, z_goal, return_diagnostics=True)
        assert diag["best_cost"][-1] <= diag["best_cost"][0]
        assert (actions[0] - a_star).abs().mean() < 0.5

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
    def test_bf16_rollout_close_to_fp32(self):
        N, D, A = 8, 16, 6
        world = _LinearWorld(N, D, A).cuda()
        z0, zg = torch.randn(N, D), torch.randn(N, D)
        res = {}
        for prec in ("fp32", "auto"):
            cfg = CEMConfig(horizon=3, n_samples=64, n_elites=8, n_iterations=2,
                            action_dim=A, device="cuda", precision=prec)
            torch.manual_seed(0)
            res[prec] = CEMPlanner(world, cfg).plan(z0, zg).cpu()
        assert (res["fp32"] - res["auto"]).abs().mean() < 0.2


# ────────────────────────────────────────────────────────────────
# Predictor + LoRA sous autocast (chemin d'entraînement de 04/05)
# ────────────────────────────────────────────────────────────────

class TestPredictorTrainingPath:
    def _predictor(self):
        return WorldModelPredictor(PredictorConfig(
            embed_dim=32, action_dim=6, n_layers=2, n_heads=4, ffn_dim=64))

    def test_forward_backward_cpu(self):
        pred = self._predictor()
        opt = make_adamw(pred.parameters(), 1e-3, 1e-4, "cpu")
        z, a = torch.randn(3, 20, 32), torch.randn(3, 6)
        with autocast_ctx("cpu", None):
            out = pred(z, a)
        loss = torch.nn.functional.mse_loss(out.float(), z)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        assert out.shape == (3, 20, 32)

    def test_unwrap_state_dict_keys_clean(self):
        pred = self._predictor()
        keys = unwrap(maybe_compile(pred, enabled=False)).state_dict().keys()
        assert not any(k.startswith("_orig_mod.") for k in keys)

    def test_lora_merge_equivalence(self):
        torch.manual_seed(0)
        pred = self._predictor()
        inject_lora(pred, LoRAConfig(rank=4), verbose=False)
        for m in pred.modules():
            if hasattr(m, "lora_A"):
                torch.nn.init.normal_(m.lora_A, std=0.05)
                torch.nn.init.normal_(m.lora_B, std=0.05)
        pred.eval()
        z, a = torch.randn(2, 10, 32), torch.randn(2, 6)
        with torch.no_grad():
            before = pred(z, a)
            after = merge_lora(pred)(z, a)
        assert torch.allclose(before, after, atol=1e-5)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
    def test_bf16_autocast_training_step_cuda(self):
        pred = self._predictor().cuda()
        amp = resolve_amp_dtype("cuda", "auto")
        opt = make_adamw(pred.parameters(), 1e-3, 1e-4, "cuda")
        z, a = torch.randn(4, 20, 32, device="cuda"), torch.randn(4, 6, device="cuda")
        with autocast_ctx("cuda", amp):
            out = pred(z, a)
        loss = torch.nn.functional.mse_loss(out.float(), z)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        assert torch.isfinite(loss)


class TestRandomCostControl:
    def test_random_cost_ignores_the_model_and_is_reproducible(self):
        class Exploding(torch.nn.Module):
            def forward(self, z, a):
                raise AssertionError("le coût aléatoire ne doit pas dérouler le modèle")
        cfg = dict(horizon=2, n_samples=64, n_elites=8, n_iterations=3, action_dim=6,
                   device="cpu", cost_type="random", random_cost_seed=3)
        z0, zg = torch.zeros(4, 8), torch.ones(4, 8)
        torch.manual_seed(0)
        p1, d1 = CEMPlanner(Exploding(), CEMConfig(**cfg)).plan(z0, zg, return_diagnostics=True)
        torch.manual_seed(0)
        p2 = CEMPlanner(Exploding(), CEMConfig(**cfg)).plan(z0, zg)
        assert torch.equal(p1, p2)
        assert len(d1["cost_spread"]) == 3 and all(s > 0 for s in d1["cost_spread"])
