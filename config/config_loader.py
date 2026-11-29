"""
config/config_loader.py
-----------------------
Single Responsibility: loads and validates the YAML config.

A config can name another one with a top-level `base:` key. The base is
loaded first (recursively) and the config's own values replace the base
values key by key; sections are merged, lists and scalars are replaced
whole. This keeps every preset to the settings that make it different
from the reported one (config_server.yaml).

An override may only change a key that already exists in its base, so a
misspelt key fails at load time instead of being silently ignored by the
code that reads the config.
"""

from pathlib import Path

import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Read a YAML config, resolve its `base:` chain and return a plain dict.

    Args:
        config_path (str): Path to the config file relative to the project root.

    Returns:
        dict: The fully merged config, without the `base` key.

    Raises:
        FileNotFoundError: If the config or one of its bases does not exist.
        KeyError: If an override names a key its base does not have.
        TypeError: If an override replaces a section with a value or the
            other way round.
        ValueError: If the `base:` chain loops back on itself.
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found at '{path.resolve()}'. "
            "Make sure you run from the project root."
        )

    return _load(path, chain=())


def _load(path: Path, chain: tuple) -> dict:
    """Load one config file and merge it onto its base, if it names one.

    Args:
        path (Path): The config file.
        chain (tuple): Resolved paths already being loaded, to detect loops.

    Returns:
        dict: The merged config.
    """
    resolved = path.resolve()
    if resolved in chain:
        loop = " -> ".join(p.name for p in (*chain, resolved))
        raise ValueError(f"Config 'base:' chain loops: {loop}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    base_name = config.pop("base", None)
    if base_name is None:
        return config

    base_path = path.parent / base_name
    if not base_path.exists():
        raise FileNotFoundError(
            f"{path.name}: base config '{base_name}' not found at "
            f"'{base_path.resolve()}' (the path is relative to {path.name})."
        )
    merged = _load(base_path, chain + (resolved,))
    _merge(merged, config, path.name)
    return merged


def _merge(base: dict, override: dict, source: str, prefix: str = "") -> None:
    """Write the override values into the base, in place.

    Args:
        base (dict): The loaded base config (modified in place).
        override (dict): The values the derived config sets.
        source (str): File name of the derived config, for error messages.
        prefix (str): Dotted path of the current section, for error messages.
    """
    for key, value in override.items():
        dotted = f"{prefix}{key}"
        if key not in base:
            raise KeyError(
                f"{source}: '{dotted}' does not exist in its base config "
                "(check the spelling, or add the key to the base first)"
            )
        base_is_section = isinstance(base[key], dict)
        if base_is_section and isinstance(value, dict):
            _merge(base[key], value, source, f"{dotted}.")
        elif base_is_section or isinstance(value, dict):
            raise TypeError(
                f"{source}: '{dotted}' is a section in one file and a value "
                "in the other"
            )
        else:
            base[key] = value
