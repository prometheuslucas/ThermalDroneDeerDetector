"""
config/config_loader.py
-----------------------
Single Responsibility: loads and validates the YAML config.
"""

from pathlib import Path
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Read the YAML file and return a plain Python dict.

    Args:
        config_path (str): Path to the config file relative to the project root.
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found at '{path.resolve()}'. "
            "Make sure you run from the project root."
        )

    with path.open("r") as f:
        config = yaml.safe_load(f)

    return config
