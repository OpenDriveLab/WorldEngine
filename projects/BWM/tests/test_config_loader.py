import importlib.util
from pathlib import Path
import pytest


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
CONFIG_LOADER_PATH = (
    WORLDENGINE_ROOT
    / "projects"
    / "BWM"
    / "scripts"
    / "generation_general"
    / "utils"
    / "config_loader.py"
)


def _load_config_loader():
    assert CONFIG_LOADER_PATH.is_file(), "BWM config loader has not been implemented"
    spec = importlib.util.spec_from_file_location(
        "bwm_config_loader", CONFIG_LOADER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_composes_layers_and_imports_only_scene_selection(tmp_path):
    default_path = tmp_path / "configs" / "default.yaml"
    scenario_path = tmp_path / "configs" / "scenarios" / "sample.yaml"
    scene_filter_path = tmp_path / "filters" / "sample.yaml"
    default_path.parent.mkdir(parents=True)
    scenario_path.parent.mkdir(parents=True)
    scene_filter_path.parent.mkdir(parents=True)

    default_path.write_text(
        "\n".join(
            [
                "data_type: default",
                "max_iterations: 30",
                "num_history_frames: 4",
                "num_future_frames: 16",
                "model:",
                "  diffuser:",
                "    steps: 32",
                "    hidden_dim: 256",
            ]
        ),
        encoding="utf-8",
    )
    scenario_path.write_text(
        "\n".join(
            [
                "data_type: sample",
                "max_iterations: 20",
                "scene_filter_path: filters/sample.yaml",
                "model:",
                "  diffuser:",
                "    steps: 16",
            ]
        ),
        encoding="utf-8",
    )
    scene_filter_path.write_text(
        "\n".join(
            [
                "log_names:",
                "  - log-a",
                "tokens:",
                "  - token-a",
                "num_history_frames: 99",
                "num_future_frames: 99",
            ]
        ),
        encoding="utf-8",
    )

    config_loader = _load_config_loader()
    cfg = config_loader.load_generation_config(
        "configs/scenarios/sample.yaml",
        default_config_path="configs/default.yaml",
        overrides={"max_iterations": 1, "model": {"diffuser": {"steps": 8}}},
        repo_root=tmp_path,
    )

    assert cfg.data_type == "sample"
    assert cfg.max_iterations == 1
    assert cfg.model.diffuser.steps == 8
    assert cfg.model.diffuser.hidden_dim == 256
    assert cfg.num_history_frames == 4
    assert cfg.num_future_frames == 16
    assert list(cfg.log_names) == ["log-a"]
    assert list(cfg.tokens) == ["token-a"]
    assert cfg.scene_filter_path == str(scene_filter_path.resolve())

@pytest.mark.parametrize("selection_key", ["log_names", "tokens"])
def test_rejects_scene_selection_embedded_in_scenario(tmp_path, selection_key):
    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    scene_filter_path = tmp_path / "scene_filter.yaml"
    default_path.write_text("num_history_frames: 4\n", encoding="utf-8")
    scenario_path.write_text(
        "\n".join(
            [
                "scene_filter_path: scene_filter.yaml",
                f"{selection_key}:",
                "  - embedded-value",
            ]
        ),
        encoding="utf-8",
    )
    scene_filter_path.write_text("tokens:\n  - selected-token\n", encoding="utf-8")

    config_loader = _load_config_loader()
    with pytest.raises(
        config_loader.ConfigError,
        match=f"{selection_key}.*scene_filter_path",
    ):
        config_loader.load_generation_config(
            "scenario.yaml",
            default_config_path="default.yaml",
            repo_root=tmp_path,
        )

def test_reports_missing_scene_filter_file(tmp_path):
    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    default_path.write_text("num_history_frames: 4\n", encoding="utf-8")
    scenario_path.write_text(
        "scene_filter_path: filters/missing.yaml\n",
        encoding="utf-8",
    )

    config_loader = _load_config_loader()
    with pytest.raises(
        config_loader.ConfigError,
        match=r"SceneFilter config does not exist: .*filters/missing\.yaml",
    ):
        config_loader.load_generation_config(
            "scenario.yaml",
            default_config_path="default.yaml",
            repo_root=tmp_path,
        )

def test_requires_scene_filter_path(tmp_path):
    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    default_path.write_text("num_history_frames: 4\n", encoding="utf-8")
    scenario_path.write_text("data_type: sample\n", encoding="utf-8")

    config_loader = _load_config_loader()
    with pytest.raises(
        config_loader.ConfigError,
        match="scenario config must define scene_filter_path",
    ):
        config_loader.load_generation_config(
            "scenario.yaml",
            default_config_path="default.yaml",
            repo_root=tmp_path,
        )

def test_rejects_scene_filter_without_supported_selection(tmp_path):
    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    scene_filter_path = tmp_path / "scene_filter.yaml"
    default_path.write_text("num_history_frames: 4\n", encoding="utf-8")
    scenario_path.write_text(
        "scene_filter_path: scene_filter.yaml\n",
        encoding="utf-8",
    )
    scene_filter_path.write_text("has_route: true\n", encoding="utf-8")

    config_loader = _load_config_loader()
    with pytest.raises(
        config_loader.ConfigError,
        match="SceneFilter must define log_names or tokens",
    ):
        config_loader.load_generation_config(
            "scenario.yaml",
            default_config_path="default.yaml",
            repo_root=tmp_path,
        )

@pytest.mark.parametrize(
    ("missing_file", "error_label"),
    [
        ("default.yaml", "Default"),
        ("scenario.yaml", "Scenario"),
    ],
)
def test_reports_missing_generation_config_file(tmp_path, missing_file, error_label):
    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    if missing_file != "default.yaml":
        default_path.write_text("num_history_frames: 4\n", encoding="utf-8")
    if missing_file != "scenario.yaml":
        scenario_path.write_text(
            "scene_filter_path: scene_filter.yaml\n",
            encoding="utf-8",
        )

    config_loader = _load_config_loader()
    with pytest.raises(
        config_loader.ConfigError,
        match=rf"{error_label} config does not exist: .*{missing_file}",
    ):
        config_loader.load_generation_config(
            "scenario.yaml",
            default_config_path="default.yaml",
            repo_root=tmp_path,
        )

def test_repository_example_composes_with_bwm_temporal_settings():
    config_loader = _load_config_loader()
    cfg = config_loader.load_generation_config(
        "projects/BWM/configs/scenarios/navtrain_50pct_ep_1pct.yaml"
    )

    assert cfg.data_type == "navtrain_ep_per1"
    assert cfg.num_history_frames == 4
    assert cfg.num_future_frames == 16
    assert cfg.model.diffuser.steps == 32
    assert list(cfg.log_names)
    assert list(cfg.tokens)
    assert cfg.scene_filter_path == str(
        (
            WORLDENGINE_ROOT
            / "projects"
            / "AlgEngine"
            / "configs"
            / "navsim_splits"
            / "navtrain_split"
            / "e2e_vadv2_50pct_rare"
            / "navtrain_50pct_ep_1pct.yaml"
        ).resolve()
    )


def test_entrypoint_defaults_to_repository_legacy_config():
    config_loader = _load_config_loader()

    loaded = config_loader.load_entrypoint_config()

    assert loaded.mode == "legacy"
    assert loaded.source == config_loader.LEGACY_CONFIG_PATH.resolve()
    assert loaded.config.data_type == "navtrain_ep_per1"
    assert loaded.config.num_history_frames == 4
    assert loaded.config.num_future_frames == 16


def test_entrypoint_selects_layered_scenario_config():
    config_loader = _load_config_loader()
    scenario_path = "projects/BWM/configs/scenarios/navtrain_50pct_ep_1pct.yaml"

    loaded = config_loader.load_entrypoint_config(scenario_path)

    assert loaded.mode == "layered"
    assert loaded.source == (WORLDENGINE_ROOT / scenario_path).resolve()
    assert loaded.config.scenario_name == "navtrain_50pct_ep_1pct"
    assert loaded.config.num_future_frames == 16
