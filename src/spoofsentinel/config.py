"""YAML config loading: experiment files are deep-merged over configs/base.yaml."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

BASE_NAME = "base.yaml"


class Cfg(dict):
    """dict with attribute access for nested keys (cfg.data.max_len)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(f"config has no key '{key}'") from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        return _plain(self)


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    return obj


def deep_merge(base: dict, override: dict) -> dict:
    """Return base updated recursively with override (override wins; lists are replaced)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def find_base(path: Path) -> Path:
    """Locate base.yaml by walking up from a config file (an experiment yaml or a run folder)."""
    for parent in [path.parent, *path.parents]:
        for cand in (parent / BASE_NAME, parent / "configs" / BASE_NAME):
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"no {BASE_NAME} found above {path}")


def load_config(path: str | Path, overrides: Iterable[str | Path] = ()) -> Cfg:
    """Load base.yaml, merge the given file over it, then each override in order.

    Relative entries under `paths` are resolved against the project root and
    stored as absolute strings; `_meta` records the source files.
    """
    path = Path(path).resolve()
    base_path = find_base(path)
    cfg = _read_yaml(base_path)
    if path != base_path:
        cfg = deep_merge(cfg, _read_yaml(path))
    for ov in overrides:
        cfg = deep_merge(cfg, _read_yaml(Path(ov)))
    root = base_path.parent.parent
    # Every string under `paths` is a filesystem path except file extensions;
    # nested mappings (protocol file names, audio dirs) are relative to their *_root.
    for k, v in cfg.get("paths", {}).items():
        if isinstance(v, str) and not k.endswith("_ext"):
            p = Path(v)
            cfg["paths"][k] = str(p if p.is_absolute() else (root / p))
    for k in ("wave_cache",):
        v = cfg.get("data", {}).get(k)
        if isinstance(v, str) and not Path(v).is_absolute():
            cfg["data"][k] = str(root / v)
    cfg["_meta"] = {
        "config_file": str(path),
        "base_file": str(base_path),
        "overrides": [str(Path(o).resolve()) for o in overrides],
        "project_root": str(root),
    }
    return _wrap(cfg)


def read_resolved(path: str | Path) -> Cfg:
    """A run's config.resolved.yaml as-is (already merged; no base.yaml needed, e.g. in api/model/)."""
    return _wrap(_read_yaml(Path(path)))


def save_config(cfg: Cfg | dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_plain(cfg), f, sort_keys=False)
