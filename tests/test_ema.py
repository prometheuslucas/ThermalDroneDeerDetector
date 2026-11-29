"""
tests/test_ema.py
-----------------
Tests for the weight EMA: it must track the live model without ever
being trained, average buffers as well as parameters, and leave the
live weights untouched.
"""

import copy

import pytest
import torch
import torch.nn as nn

from models.ema import ModelEMA


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4))


class TestModelEMA:
    def test_starts_as_a_copy(self):
        model = _model()
        ema = ModelEMA(model)
        for a, b in zip(model.state_dict().values(), ema.module.state_dict().values()):
            assert torch.equal(a, b)

    def test_shadow_is_not_trainable_and_in_eval_mode(self):
        ema = ModelEMA(_model())
        assert not ema.module.training
        assert all(not p.requires_grad for p in ema.module.parameters())

    def test_update_moves_toward_live_weights_without_reaching_them(self):
        model = _model()
        ema = ModelEMA(model, decay=0.9, warmup=1)
        original = copy.deepcopy(ema.module.state_dict()["0.weight"])

        with torch.no_grad():
            model[0].weight.add_(1.0)          # move the live model
        ema.update(model)

        shadow = ema.module.state_dict()["0.weight"]
        assert not torch.equal(shadow, original), "shadow must move"
        assert not torch.equal(shadow, model[0].weight), "shadow must lag"
        # It should sit between the two.
        assert (shadow > original).all() and (shadow < model[0].weight).all()

    def test_update_does_not_modify_the_live_model(self):
        model = _model()
        before = copy.deepcopy(model.state_dict())
        ema = ModelEMA(model, decay=0.9, warmup=1)
        with torch.no_grad():
            model[0].weight.add_(0.5)
        ema.update(model)
        # only our own edit changed the live model, not the EMA update
        expected = before["0.weight"] + 0.5
        assert torch.allclose(model[0].weight, expected)

    def test_converges_toward_a_static_live_model(self):
        model = _model()
        ema = ModelEMA(model, decay=0.9, warmup=1)
        with torch.no_grad():
            model[0].weight.add_(1.0)
        for _ in range(200):
            ema.update(model)
        assert torch.allclose(ema.module.state_dict()["0.weight"],
                              model[0].weight, atol=1e-4)

    def test_averages_batchnorm_buffers(self):
        model = _model()
        ema = ModelEMA(model, decay=0.5, warmup=1)
        with torch.no_grad():
            model[1].running_mean.add_(2.0)
        ema.update(model)
        rm = ema.module.state_dict()["1.running_mean"]
        assert rm.abs().sum() > 0, "running stats must be averaged, not frozen"
        assert not torch.equal(rm, model[1].running_mean), "and must lag"

    def test_integer_buffers_are_copied_not_averaged(self):
        model = _model()
        ema = ModelEMA(model, decay=0.9, warmup=1)
        model[1].num_batches_tracked += 7
        ema.update(model)
        assert ema.module.state_dict()["1.num_batches_tracked"].item() == 7

    def test_warmup_ramps_decay(self):
        ema = ModelEMA(_model(), decay=0.999, warmup=100)
        ema.updates = 1
        early = ema.current_decay()
        ema.updates = 10_000
        late = ema.current_decay()
        assert early < late <= 0.999
        assert early < 0.1, "first steps must barely retain the random init"

    def test_rejects_invalid_decay(self):
        for bad in (0.0, 1.0, -0.5, 1.5):
            with pytest.raises(ValueError, match="decay"):
                ModelEMA(_model(), decay=bad)


class TestTrainerEMAWiring:
    @staticmethod
    def _trainer(tmp_path, **extra):
        from training.trainer import Trainer
        cfg = {"lambda_coord": 5.0, "lambda_noobj": 0.5, "learning_rate": 1e-3,
               "weight_decay": 0.0, "epochs": 1, "patience": 3,
               "checkpoint_dir": str(tmp_path / "c"), "log_dir": str(tmp_path / "l"),
               **extra}
        return Trainer(_model(), [], [], cfg, torch.device("cpu"), grid_size=8)

    def test_disabled_by_default(self, tmp_path):
        t = self._trainer(tmp_path)
        assert t.ema is None
        assert t.eval_model is t.model

    def test_enabled_uses_shadow_for_evaluation(self, tmp_path):
        t = self._trainer(tmp_path, use_ema=True)
        assert t.ema is not None
        assert t.eval_model is t.ema.module
        assert t.eval_model is not t.model

    def test_server_config_enables_ema_others_do_not(self):
        import yaml
        from pathlib import Path
        root = Path(__file__).parent.parent
        srv = yaml.safe_load((root / "config/config_server.yaml").read_text(encoding="utf-8"))
        assert srv["training"]["use_ema"] is True
        for other in ("config/config.yaml", "config/config_baseline.yaml"):
            cfg = yaml.safe_load((root / other).read_text(encoding="utf-8"))
            assert not cfg["training"].get("use_ema", False), (
                f"{other} should keep EMA off so its results stay comparable"
            )


class TestPinPolicyInAllConfigs:
    """Pinning is a computed rule, not a list. Every config must carry
    the same thresholds, or the three of them would split differently."""

    def test_all_configs_share_one_pin_policy(self):
        import yaml
        from pathlib import Path
        root = Path(__file__).parent.parent
        seen = []
        for name in ("config.yaml", "config_baseline.yaml", "config_server.yaml"):
            cfg = yaml.safe_load((root / "config" / name).read_text(encoding="utf-8"))
            assert "force_train_groups" not in cfg["data"], (
                f"{name} still carries the hand-maintained list")
            pin = cfg["data"]["pin_policy"]
            assert pin["density_threshold"] == 5.0
            assert pin["contrast_threshold"] == 0.0
            seen.append(sorted(pin["manual_exempt"]))
        assert seen[0] == seen[1] == seen[2], f"exemptions differ: {seen}"
