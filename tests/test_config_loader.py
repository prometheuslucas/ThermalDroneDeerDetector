"""Tests for config/config_loader.py: the `base:` chain and the shipped presets."""

from pathlib import Path

import pytest

from config.config_loader import load_config

ROOT = Path(__file__).parent.parent
PRESETS = ("config.yaml", "config_baseline.yaml", "config_bambi_frames.yaml")


def _write(folder, name, text):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def _flat(cfg, prefix=""):
    out = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


class TestBaseChain:
    def test_config_without_base_loads_unchanged(self, tmp_path):
        p = _write(tmp_path, "a.yaml", "training:\n  epochs: 5\n")
        assert load_config(p) == {"training": {"epochs": 5}}

    def test_override_merges_sections_and_drops_base_key(self, tmp_path):
        _write(tmp_path, "base.yaml",
               "data:\n  image_size: 624\n  exempt: [a, b]\n"
               "training:\n  epochs: 100\n  seed: 42\n")
        p = _write(tmp_path, "child.yaml",
                   "base: base.yaml\ndata:\n  exempt: [c]\ntraining:\n  epochs: 50\n")
        assert load_config(p) == {
            "data": {"image_size": 624, "exempt": ["c"]},   # lists are replaced whole
            "training": {"epochs": 50, "seed": 42},
        }

    def test_chain_of_two_bases(self, tmp_path):
        _write(tmp_path, "a.yaml", "x: 1\ny: 1\nz: 1\n")
        _write(tmp_path, "b.yaml", "base: a.yaml\ny: 2\n")
        p = _write(tmp_path, "c.yaml", "base: b.yaml\nz: 3\n")
        assert load_config(p) == {"x": 1, "y": 2, "z": 3}

    def test_unknown_key_is_rejected(self, tmp_path):
        _write(tmp_path, "base.yaml", "training:\n  epochs: 100\n")
        p = _write(tmp_path, "child.yaml", "base: base.yaml\ntraining:\n  epoch: 50\n")
        with pytest.raises(KeyError, match="training.epoch"):
            load_config(p)

    def test_section_replaced_by_value_is_rejected(self, tmp_path):
        _write(tmp_path, "base.yaml", "training:\n  epochs: 100\n")
        p = _write(tmp_path, "child.yaml", "base: base.yaml\ntraining: 5\n")
        with pytest.raises(TypeError, match="training"):
            load_config(p)

    def test_missing_base_is_reported(self, tmp_path):
        p = _write(tmp_path, "child.yaml", "base: nowhere.yaml\n")
        with pytest.raises(FileNotFoundError, match="nowhere.yaml"):
            load_config(p)

    def test_loop_is_reported(self, tmp_path):
        _write(tmp_path, "a.yaml", "base: b.yaml\n")
        p = _write(tmp_path, "b.yaml", "base: a.yaml\n")
        with pytest.raises(ValueError, match="loops"):
            load_config(p)


class TestShippedPresets:
    def test_every_preset_has_the_server_keys_exactly(self):
        server = _flat(load_config(ROOT / "config/config_server.yaml"))
        for name in PRESETS:
            assert set(_flat(load_config(ROOT / "config" / name))) == set(server), name

    def test_bambi_frames_differs_from_server_only_by_data(self):
        server = _flat(load_config(ROOT / "config/config_server.yaml"))
        bambi = _flat(load_config(ROOT / "config/config_bambi_frames.yaml"))
        changed = {k for k in server if server[k] != bambi[k]}
        assert changed == {"data.max_images_per_group",
                           "training.checkpoint_dir", "training.log_dir"}

    def test_reported_model_size(self):
        cfg = load_config(ROOT / "config/config_server.yaml")
        assert cfg["data"]["image_size"] == 624
        assert cfg["model"]["base_channels"] == 64
        assert cfg["model"]["head_channels"] == 384
