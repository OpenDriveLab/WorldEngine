"""Compose BWM generation settings with an AlgEngine scene selection."""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
from typing import Any, NamedTuple

from omegaconf import DictConfig, OmegaConf


WORLDENGINE_ROOT = Path(__file__).resolve().parents[5]
BWM_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = BWM_ROOT / "configs" / "default.yaml"


RUNTIME_PATH_KEYS = (
    "checkpoint",
    "digitaltwin_data_root",
    "openscene_data_root",
    "scenario_builder.data_root",
    "scenario_builder.map_root",
    "scenario_builder.sensor_root",
)


OUTPUT_PATH_KEYS = (
    "output_dir",
    "log_dir",
    "publish_root",
)

REPOSITORY_PATH_KEYS = RUNTIME_PATH_KEYS + OUTPUT_PATH_KEYS

# Keep execution order independent of the order of keys in scenario overrides.
GENERATION_TASKS = (
    "goal_conditional_copy_with_noise",
    "intent_attack_with_goal_selection",
)

# Provisional rejection thresholds, not calibrated quality guarantees.
DEFAULT_MOTION_LIMITS = {
    "max_speed_mps": 45.0,
    "max_acceleration_mps2": 10.0,
    "max_velocity_error_mps": 5.0,
}

class ConfigError(ValueError):
    """Raised when BWM configuration composition is invalid."""


def resolve_motion_limits(settings=None):
    """Merge and validate the optional motion-validation overrides."""
    if settings is None:
        settings = {}
    if not isinstance(settings, (dict, DictConfig)):
        raise ConfigError("motion_validation must be a mapping")
    unknown = set(settings) - set(DEFAULT_MOTION_LIMITS)
    if unknown:
        raise ConfigError("Unknown motion_validation settings: " + ", ".join(sorted(unknown)))
    limits = {**DEFAULT_MOTION_LIMITS, **settings}
    for key, value in limits.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ConfigError(f"motion_validation.{key} must be a finite positive number")
    return limits


class LoadedGenerationConfig(NamedTuple):
    """Configuration selected for a BWM pipeline invocation."""

    config: DictConfig
    mode: str
    source: Path


def _resolve_path(path: str | Path, repo_root: Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = repo_root / resolved
    return resolved.resolve()


def _anchor_runtime_path(path: str | Path, repo_root: Path) -> Path:
    """Anchor a runtime path without dereferencing repository symlinks."""
    anchored = Path(path).expanduser()
    if not anchored.is_absolute():
        anchored = repo_root / anchored
    return anchored.absolute()


def _resolve_runtime_paths(cfg: DictConfig, repo_root: Path) -> DictConfig:
    """Resolve configured runtime inputs after all config layers are merged."""
    for key in REPOSITORY_PATH_KEYS:
        value = OmegaConf.select(cfg, key)
        if value:
            OmegaConf.update(
                cfg,
                key,
                str(_anchor_runtime_path(value, repo_root)),
                merge=False,
            )
    return cfg


def validate_runtime_paths(cfg: DictConfig) -> None:
    """Fail when a required layered runtime input is unset or missing."""
    missing = []
    for key in RUNTIME_PATH_KEYS:
        value = OmegaConf.select(cfg, key)
        if not value:
            missing.append(f"{key}=<unset>")
        elif not Path(str(value)).exists():
            missing.append(f"{key}={value}")
    if missing:
        raise ConfigError(
            "Missing layered runtime paths: " + ", ".join(missing)
        )


def validate_generation_settings(cfg: DictConfig) -> None:
    """Check generation controls before loading the model or creating outputs."""
    resolve_motion_limits(cfg.get("motion_validation", {}))
    if "max_iterations" in cfg:
        raise ConfigError("Use generation.tasks.<task>.max_attempts for generation budgets")
    if "worker" in cfg:
        raise ConfigError("Unsupported BWM setting 'worker': generation runs sequentially")
    generation = cfg.get("generation")
    if not isinstance(generation, (dict, DictConfig)) or set(generation) != {"tasks"}:
        raise ConfigError("generation must contain a tasks mapping")
    tasks = generation.get("tasks")
    if not isinstance(tasks, (dict, DictConfig)) or set(tasks) != set(GENERATION_TASKS):
        raise ConfigError("generation.tasks must contain exactly: " + ", ".join(GENERATION_TASKS))
    for task in GENERATION_TASKS:
        budget = tasks[task]
        prefix = f"generation.tasks.{task}"
        if not isinstance(budget, (dict, DictConfig)) or set(budget) != {"max_attempts", "max_success"}:
            raise ConfigError(f"{prefix} must contain max_attempts and max_success")
        for key in ("max_attempts", "max_success"):
            if type(budget[key]) is not int or budget[key] < 0:
                raise ConfigError(f"{prefix}.{key} must be a non-negative integer")
    if type(cfg.get("save_scenario_description")) is not bool:
        raise ConfigError("save_scenario_description must be true or false")


def _load_config_file(path: Path, label: str) -> DictConfig:
    if not path.is_file():
        raise ConfigError(f"{label} config does not exist: {path}")
    return OmegaConf.load(path)


def load_generation_config(
    scenario_config_path: str | Path,
    *,
    default_config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    repo_root: str | Path | None = None,
) -> DictConfig:
    """Load default, scenario, and command-line layers for BWM generation."""
    root = Path(repo_root).resolve() if repo_root is not None else WORLDENGINE_ROOT
    default_path = _resolve_path(default_config_path or DEFAULT_CONFIG_PATH, root)
    scenario_path = _resolve_path(scenario_config_path, root)

    default_cfg = _load_config_file(default_path, "Default")
    scenario_cfg = _load_config_file(scenario_path, "Scenario")
    for selection_key in ("log_names", "tokens"):
        if selection_key in scenario_cfg:
            raise ConfigError(
                f"{selection_key} must be provided through scene_filter_path"
            )

    override_cfg = OmegaConf.create(overrides or {})
    cfg = OmegaConf.merge(default_cfg, scenario_cfg, override_cfg)

    scene_filter_value = cfg.get("scene_filter_path")
    if not scene_filter_value:
        raise ConfigError("scenario config must define scene_filter_path")
    scene_filter_path = _resolve_path(scene_filter_value, root)
    scene_filter_cfg = _load_config_file(scene_filter_path, "SceneFilter")
    selection = {
        key: scene_filter_cfg.get(key)
        for key in ("log_names", "tokens")
        if scene_filter_cfg.get(key) is not None
    }
    if not selection:
        raise ConfigError("SceneFilter must define log_names or tokens")

    cfg = OmegaConf.merge(cfg, selection, override_cfg)
    cfg.scene_filter_path = str(scene_filter_path)
    return _resolve_runtime_paths(cfg, root)


def load_entrypoint_config(
    scenario_config_path: str | Path | None = None,
) -> LoadedGenerationConfig:
    """Compose the explicit layered scenario selected by a public entrypoint."""
    if scenario_config_path is None:
        raise ConfigError(
            "A layered BWM scenario config is required; pass --config"
        )

    source = _resolve_path(scenario_config_path, WORLDENGINE_ROOT)
    config = load_generation_config(scenario_config_path)
    return LoadedGenerationConfig(config, "layered", source)
