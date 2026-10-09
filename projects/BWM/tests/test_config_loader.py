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
                "generation:",
                "  tasks:",
                "    goal_conditional_copy_with_noise:",
                "      max_attempts: 30",
                "      max_success: 7",
                "    intent_attack_with_goal_selection:",
                "      max_attempts: 20",
                "      max_success: 3",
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
                "generation:",
                "  tasks:",
                "    goal_conditional_copy_with_noise:",
                "      max_attempts: 10",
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
        overrides={
            "generation": {"tasks": {"goal_conditional_copy_with_noise": {"max_success": 2}}},
            "model": {"diffuser": {"steps": 8}},
        },
        repo_root=tmp_path,
    )

    assert cfg.data_type == "sample"
    assert cfg.generation.tasks.goal_conditional_copy_with_noise.max_attempts == 10
    assert cfg.generation.tasks.goal_conditional_copy_with_noise.max_success == 2
    assert cfg.generation.tasks.intent_attack_with_goal_selection.max_attempts == 20
    assert cfg.generation.tasks.intent_attack_with_goal_selection.max_success == 3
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

@pytest.mark.parametrize("selection", [
    "has_route: true\n", "log_names: null\n", "log_names: null\ntokens: null\n",
])
def test_rejects_scene_filter_without_supported_selection(tmp_path, selection):
    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    scene_filter_path = tmp_path / "scene_filter.yaml"
    default_path.write_text("num_history_frames: 4\n", encoding="utf-8")
    scenario_path.write_text(
        "scene_filter_path: scene_filter.yaml\n",
        encoding="utf-8",
    )
    scene_filter_path.write_text(selection, encoding="utf-8")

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

@pytest.mark.parametrize("selection_key", ["log_names", "tokens"])
@pytest.mark.parametrize("include_null_other", [False, True])
def test_preserves_explicit_empty_scene_selection(tmp_path, selection_key, include_null_other):
    (tmp_path / "default.yaml").write_text("num_history_frames: 4\n", encoding="utf-8")
    (tmp_path / "scenario.yaml").write_text("scene_filter_path: filter.yaml\n", encoding="utf-8")
    selection = f"{selection_key}: []\n"
    if include_null_other:
        other_key = "tokens" if selection_key == "log_names" else "log_names"
        selection += f"{other_key}: null\n"
    (tmp_path / "filter.yaml").write_text(selection, encoding="utf-8")
    cfg = _load_config_loader().load_generation_config(
        "scenario.yaml", default_config_path="default.yaml", repo_root=tmp_path,
    )
    assert cfg.get(selection_key) is not None
    assert list(cfg[selection_key]) == []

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


def test_entrypoint_requires_explicit_layered_config():
    config_loader = _load_config_loader()

    with pytest.raises(
        config_loader.ConfigError,
        match="layered BWM scenario config is required",
    ):
        config_loader.load_entrypoint_config()


def test_entrypoint_selects_layered_scenario_config():
    config_loader = _load_config_loader()
    scenario_path = "projects/BWM/configs/scenarios/navtrain_50pct_ep_1pct.yaml"

    loaded = config_loader.load_entrypoint_config(scenario_path)

    assert loaded.mode == "layered"
    assert loaded.source == (WORLDENGINE_ROOT / scenario_path).resolve()
    assert loaded.config.scenario_name == "navtrain_50pct_ep_1pct"
    assert loaded.config.num_future_frames == 16


def test_resolves_runtime_paths_after_layer_merge_without_dereferencing_symlinks(
    tmp_path,
):
    physical_data = tmp_path / "physical-data"
    physical_data.mkdir()
    (tmp_path / "data").symlink_to(physical_data, target_is_directory=True)

    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    scene_filter_path = tmp_path / "scene_filter.yaml"
    absolute_checkpoint = tmp_path / "external" / "nuplan.ckpt"

    default_path.write_text(
        "\n".join(
            [
                "checkpoint: data/default.ckpt",
                "digitaltwin_data_root: data/default-assets",
                "openscene_data_root: data/default-openscene",
                "scenario_builder:",
                "  data_root: data/default-db",
                "  map_root: data/default-maps",
                "  sensor_root: data/default-sensors",
            ]
        ),
        encoding="utf-8",
    )
    scenario_path.write_text(
        "\n".join(
            [
                "scene_filter_path: scene_filter.yaml",
                "digitaltwin_data_root: data/scenario-assets",
            ]
        ),
        encoding="utf-8",
    )
    scene_filter_path.write_text("tokens:\n  - token-a\n", encoding="utf-8")

    config_loader = _load_config_loader()
    cfg = config_loader.load_generation_config(
        "scenario.yaml",
        default_config_path="default.yaml",
        overrides={
            "checkpoint": str(absolute_checkpoint),
            "scenario_builder": {"map_root": "data/override-maps"},
        },
        repo_root=tmp_path,
    )

    assert cfg.checkpoint == str(absolute_checkpoint)
    assert cfg.digitaltwin_data_root == str(tmp_path / "data/scenario-assets")
    assert cfg.openscene_data_root == str(
        tmp_path / "data/default-openscene"
    )
    assert cfg.scenario_builder.data_root == str(tmp_path / "data/default-db")
    assert cfg.scenario_builder.map_root == str(tmp_path / "data/override-maps")
    assert cfg.scenario_builder.sensor_root == str(
        tmp_path / "data/default-sensors"
    )


def test_resolves_output_paths_against_repository_root(tmp_path):
    default_path = tmp_path / "default.yaml"
    scenario_path = tmp_path / "scenario.yaml"
    scene_filter_path = tmp_path / "scene_filter.yaml"
    absolute_log_dir = tmp_path / "external-logs"

    default_path.write_text(
        "\n".join(
            [
                "scenario_name: default",
                "output_dir: projects/BWM/outputs/${scenario_name}",
                "log_dir: projects/BWM/logs",
                "publish_root: data/sim_engine/scenarios/augmented",
            ]
        ),
        encoding="utf-8",
    )
    scenario_path.write_text(
        "\n".join(
            [
                "scenario_name: sample",
                "scene_filter_path: scene_filter.yaml",
            ]
        ),
        encoding="utf-8",
    )
    scene_filter_path.write_text("tokens:\n  - token-a\n", encoding="utf-8")

    config_loader = _load_config_loader()
    cfg = config_loader.load_generation_config(
        "scenario.yaml",
        default_config_path="default.yaml",
        overrides={"log_dir": str(absolute_log_dir)},
        repo_root=tmp_path,
    )

    assert cfg.output_dir == str(
        tmp_path / "projects/BWM/outputs/sample"
    )
    assert cfg.log_dir == str(absolute_log_dir)
    assert cfg.publish_root == str(
        tmp_path / "data/sim_engine/scenarios/augmented"
    )


def test_validate_runtime_paths_reports_unset_and_missing_values(tmp_path):
    existing_path = tmp_path / "existing"
    existing_path.mkdir()
    missing_sensor_root = tmp_path / "missing-sensors"

    config_loader = _load_config_loader()
    cfg = config_loader.OmegaConf.create(
        {
            "checkpoint": None,
            "digitaltwin_data_root": str(existing_path),
            "scenario_builder": {
                "data_root": str(existing_path),
                "map_root": str(existing_path),
                "sensor_root": str(missing_sensor_root),
            },
        }
    )

    with pytest.raises(config_loader.ConfigError) as error:
        config_loader.validate_runtime_paths(cfg)

    message = str(error.value)
    assert "checkpoint=<unset>" in message
    assert "openscene_data_root=<unset>" in message
    assert (
        f"scenario_builder.sensor_root={missing_sensor_root}"
        in message
    )
