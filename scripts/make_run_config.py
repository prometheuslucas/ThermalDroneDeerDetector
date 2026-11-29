"""
scripts/make_run_config.py
--------------------------
Create a variant config from a base config, overriding dotted keys.
The base is loaded with its own `base:` chain resolved, so the variant
is written out in full and does not depend on other files.

Parallel runs on a multi-GPU server MUST each have their own
checkpoint_dir and log_dir: the Trainer archives whatever it finds in
those folders when it starts, so two runs sharing them would archive
each other's in-progress files. Redirecting the console log to a
different file is NOT enough -- that only moves stdout.

Usage:
    python scripts/make_run_config.py --base config/config_server.yaml \
        --out config/run_seed7.yaml \
        --set training.seed=7 \
              training.checkpoint_dir=checkpoints_seed7 \
              training.log_dir=runs_seed7
"""

import argparse
import copy
import sys
from pathlib import Path

import yaml

# Runs from scripts/, so put the project root on the path before
# importing project modules.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import load_config


def parse_value(text: str):
    """YAML-parse a scalar so ints/floats/bools keep their type."""
    return yaml.safe_load(text)


def set_dotted(cfg: dict, dotted_key: str, value) -> None:
    """Set one existing config value by its dotted path, in place.

    Args:
        cfg (dict): The loaded config.
        dotted_key (str): Path such as "training.seed".
        value: The new value.

    Raises:
        KeyError: If a section or the key does not exist (no new keys are invented).
    """
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            raise KeyError(f"'{key}' is not a section in the base config")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"'{dotted_key}' does not exist in the base config "
                       f"(refusing to invent a key -- check the spelling)")
    node[keys[-1]] = value


def main() -> None:
    """Write a variant config: the base config plus dotted overrides."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="config/config_server.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", nargs="+", required=True, metavar="KEY=VALUE",
                        help="Dotted overrides, e.g. training.seed=7")
    args = parser.parse_args()

    base = load_config(args.base)
    cfg = copy.deepcopy(base)

    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"Bad override '{item}' -- expected KEY=VALUE")
        key, raw = item.split("=", 1)
        set_dotted(cfg, key, parse_value(raw))
        print(f"  {key} = {parse_value(raw)!r}")

    Path(args.out).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Wrote {args.out}")

    ckpt = cfg["training"]["checkpoint_dir"]
    log = cfg["training"]["log_dir"]
    if ckpt == base["training"]["checkpoint_dir"]:
        print("WARNING: checkpoint_dir is unchanged from the base config -- "
              "parallel runs will clobber each other's archives.")
    print(f"Run it with:\n  CUDA_VISIBLE_DEVICES=<gpu> nohup python -u "
          f"prepare_and_train.py --config {args.out} > {log}.log 2>&1 &")


if __name__ == "__main__":
    main()
