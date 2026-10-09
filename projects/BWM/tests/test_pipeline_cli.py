import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_PATH = (
    WORLDENGINE_ROOT
    / "projects"
    / "BWM"
    / "scripts"
    / "generation_general"
    / "pipeline_w_opt.py"
)
SCENARIO_PATH = "projects/BWM/configs/scenarios/navtrain_50pct_ep_1pct.yaml"


def _run_pipeline(*arguments):
    source = PIPELINE_PATH.read_text(encoding="utf-8")
    assert "--validate-config" in source, "validation CLI has not been implemented"
    return subprocess.run(
        [sys.executable, str(PIPELINE_PATH), *arguments],
        cwd=WORLDENGINE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _load_pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(PIPELINE_PATH.parent))
    spec = importlib.util.spec_from_file_location("bwm_pipeline", PIPELINE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_config_requires_explicit_layered_config():
    result = _run_pipeline("--validate-config")

    assert result.returncode == 2
    assert "--config" in result.stderr
    assert "=== Pipeline Started ===" not in result.stdout
    assert "Logs will be saved to:" not in result.stdout


def test_validate_config_composes_explicit_layered_scenario():
    result = _run_pipeline(
        "--config",
        SCENARIO_PATH,
        "--validate-config",
    )

    assert result.returncode == 0, result.stderr
    assert "mode: layered" in result.stdout
    assert "scenario_name: navtrain_50pct_ep_1pct" in result.stdout
    assert "data_type: navtrain_ep_per1" in result.stdout
    assert "num_history_frames: 4" in result.stdout
    assert "num_future_frames: 16" in result.stdout
    assert "log_names_count:" in result.stdout
    assert "tokens_count:" in result.stdout
    assert "generation_execution: sequential" in result.stdout
    assert "goal_conditional_copy_with_noise: max_attempts=30, max_success=7" in result.stdout
    assert "intent_attack_with_goal_selection: max_attempts=20, max_success=3" in result.stdout
    assert "save_scenario_description: true" in result.stdout
    expected_runtime_paths = {
        "checkpoint": "data/alg_engine/ckpts/nuplan.ckpt",
        "digitaltwin_data_root": (
            "data/sim_engine/assets/navtrain/assets"
        ),
        "scenario_builder.data_root": (
            "data/raw/nuplan/dataset/nuplan-v1.1/trainval"
        ),
        "scenario_builder.map_root": "data/raw/nuplan/dataset/maps",
        "scenario_builder.sensor_root": (
            "data/raw/nuplan/dataset/nuplan-v1.1/sensor_blobs"
        ),
    }
    for key, relative_path in expected_runtime_paths.items():
        assert f"{key}: {WORLDENGINE_ROOT / relative_path}" in result.stdout
    assert "runtime_unset: none" in result.stdout
    assert "=== Pipeline Started ===" not in result.stdout
    assert "Logs will be saved to:" not in result.stdout


def test_validate_config_reports_missing_layered_scenario():
    result = _run_pipeline(
        "--config",
        "projects/BWM/configs/scenarios/missing.yaml",
        "--validate-config",
    )

    assert result.returncode == 2
    assert "Configuration error: Scenario config does not exist:" in result.stderr
    assert "=== Pipeline Started ===" not in result.stdout


def test_layered_run_rejects_missing_runtime_path_before_side_effects(tmp_path):
    missing_checkpoint = tmp_path / "missing.ckpt"
    scene_filter_path = (
        WORLDENGINE_ROOT
        / "projects"
        / "AlgEngine"
        / "configs"
        / "navsim_splits"
        / "navtrain_split"
        / "e2e_vadv2_50pct_rare"
        / "navtrain_50pct_ep_1pct.yaml"
    )
    scenario_path = tmp_path / "missing-runtime.yaml"
    scenario_path.write_text(
        "\n".join(
            [
                "scenario_name: missing_runtime",
                "data_type: navtrain_ep_per1",
                f"scene_filter_path: {scene_filter_path}",
                f"checkpoint: {missing_checkpoint}",
            ]
        ),
        encoding="utf-8",
    )

    result = _run_pipeline("--config", str(scenario_path))

    assert result.returncode == 2
    assert (
        f"checkpoint={missing_checkpoint}"
        in result.stderr
    )
    assert "=== Pipeline Started ===" not in result.stdout
    assert "Logs will be saved to:" not in result.stdout


@pytest.mark.filterwarnings("ignore::pyparsing.PyparsingDeprecationWarning")
def test_main_dispatches_layered_digitaltwin_root(monkeypatch):
    pipeline = _load_pipeline(monkeypatch)
    layered_root = "/worldengine/data/layered-assets"
    layered_cfg = pipeline.OmegaConf.merge(
        pipeline.OmegaConf.load(WORLDENGINE_ROOT / "projects/BWM/configs/default.yaml"),
        {
            "data_type": "navtrain_ep_per1",
            "digitaltwin_data_root": layered_root,
            "log_dir": "/unused",
            "task_type": "layered-test",
        }
    )
    loaded_by_source = {
        "scenario.yaml": SimpleNamespace(
            config=layered_cfg,
            mode="layered",
            source=Path("scenario.yaml"),
        ),
    }
    model = object()
    feature_builder = object()
    processed_roots = []

    monkeypatch.setattr(
        pipeline,
        "load_entrypoint_config",
        lambda source: loaded_by_source[source],
    )
    monkeypatch.setattr(pipeline, "validate_runtime_paths", lambda cfg: None)
    monkeypatch.setattr(
        pipeline,
        "setup_logging",
        lambda log_dir, log_filename: "/tmp/bwm-test.log",
    )
    monkeypatch.setattr(
        pipeline,
        "setup_model_and_feature_builder",
        lambda cfg: (model, feature_builder),
    )

    def record_processing(cfg, actual_model, actual_feature_builder, root):
        assert actual_model is model
        assert actual_feature_builder is feature_builder
        processed_roots.append(root)

    monkeypatch.setattr(
        pipeline,
        "process_database_based_approach",
        record_processing,
    )

    assert pipeline.main(["--config", "scenario.yaml"]) == 0
    assert processed_roots == [layered_root]


@pytest.mark.filterwarnings("ignore::pyparsing.PyparsingDeprecationWarning")
def test_setup_model_uses_inference_checkpoint_loader(monkeypatch):
    pipeline = _load_pipeline(monkeypatch)
    loaded = []

    class FakeModel:
        def load_state_dict(self, state_dict, strict):
            loaded.append((state_dict, strict))

        def get_list_of_required_feature(self):
            return ["feature-builder"]

    model = FakeModel()
    source_state = {"model.weight": object()}
    monkeypatch.setattr(
        pipeline,
        "build_torch_module_wrapper",
        lambda cfg: model,
    )
    monkeypatch.setattr(
        pipeline,
        "load_inference_state_dict",
        lambda path, map_location: source_state,
        raising=False,
    )
    monkeypatch.setattr(
        pipeline.torch.cuda,
        "is_available",
        lambda: False,
    )
    cfg = pipeline.OmegaConf.create(
        {
            "model": {},
            "checkpoint": "/tmp/model.ckpt",
        }
    )

    actual_model, feature_builder = (
        pipeline.setup_model_and_feature_builder(cfg)
    )

    assert actual_model is model
    assert feature_builder == "feature-builder"
    assert loaded == [
        ({"weight": source_state["model.weight"]}, True)
    ]
