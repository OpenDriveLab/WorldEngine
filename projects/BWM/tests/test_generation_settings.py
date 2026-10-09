"""Verify generation budgets, saving, and validation without model inference."""

import copy
import importlib
import pickle
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf


TASKS = ("goal_conditional_copy_with_noise", "intent_attack_with_goal_selection")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/default.yaml"


@pytest.fixture
def pipeline(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "projects/BWM"))
    monkeypatch.syspath_prepend(str(root / "projects/BWM/scripts/generation_general"))
    return importlib.import_module("pipeline_w_opt")


@pytest.fixture
def cfg():
    return OmegaConf.merge(OmegaConf.load(DEFAULT_CONFIG), {"scenario_name": "test"})


@pytest.fixture
def harness(pipeline, monkeypatch):
    state = SimpleNamespace(
        calls=[], original_visualizations=[], accepted_visualizations=[], metrics=[],
        outcome=lambda task, index: "pass",
        wrapper=SimpleNamespace(scene_tensor=None, trans=None, center=None, offset=None, base="base"),
    )

    def infer(wrapper, model, task):
        index = state.calls.count(task)
        state.calls.append(task)
        outcome = state.outcome(task, index)
        if outcome == "error":
            raise RuntimeError("test candidate failure")
        wrapper.outcome = outcome
        return wrapper, {"scenario_valid": outcome != "invalid", "attack_agent_token": "car"}

    def convert(wrapper, *args):
        return {wrapper.base: {
            "id": wrapper.base, "name": wrapper.base, "token": wrapper.base,
            "outcome": wrapper.outcome,
        }}

    def check(scene, agents, *args):
        assert agents == ["ego", "car"]
        state.metrics.append(scene)
        return None if next(iter(scene.values()))["outcome"] == "reject" else scene

    monkeypatch.setattr(pipeline, "process_scene_tensor", infer)
    monkeypatch.setattr(pipeline, "convert_scene_tensor_wrapper_to_scenario_description", convert)
    monkeypatch.setattr(pipeline, "metric_check", check)
    monkeypatch.setattr(pipeline, "visualize_scene_tensor_global",
                        lambda **kwargs: state.original_visualizations.append(kwargs))
    monkeypatch.setattr(pipeline, "visualize_scenario_description",
                        lambda scene, **kwargs: state.accepted_visualizations.append(scene))
    return state


def generate(pipeline, harness, cfg):
    pipeline.validate_generation_settings(cfg)
    return pipeline.generate_valid_scenarios(
        harness.wrapper, None, cfg.generation.tasks, None, "unused", "unused", "unused",
    )


@pytest.mark.parametrize("outcome, expected_calls, expected_successes", [
    ("pass", (7, 3), 10), ("reject", (30, 20), 0),
])
def test_default_limits_order_and_output_ids(pipeline, cfg, harness, outcome, expected_calls, expected_successes):
    before = OmegaConf.to_container(cfg)
    harness.outcome = lambda task, index: outcome
    result = generate(pipeline, harness, cfg)
    assert harness.calls == [TASKS[0]] * expected_calls[0] + [TASKS[1]] * expected_calls[1]
    assert list(result) == [f"base-{i:03d}" for i in range(expected_successes)]
    for i, (key, scene) in enumerate(result.items()):
        assert scene["id"] == scene["name"] == key
        assert scene["token"] == f"base-{TASKS[0] if i < 7 else TASKS[1]}"
    assert len(harness.accepted_visualizations) == expected_successes
    assert OmegaConf.to_container(cfg) == before


def test_attempts_include_errors_invalid_candidates_and_metric_rejections(pipeline, cfg, harness):
    for task in TASKS:
        cfg.generation.tasks[task] = {"max_attempts": 4, "max_success": 2}
    harness.outcome = lambda task, index: ["error", "invalid", "reject", "pass"][index]
    result = generate(pipeline, harness, cfg)
    assert Counter(harness.calls) == {task: 4 for task in TASKS}
    assert len(harness.metrics) == 4
    assert list(result) == ["base-000", "base-001"]


def test_custom_success_limits_stop_each_task_early(pipeline, cfg, harness):
    # Reverse YAML key order; runtime order must remain fixed.
    cfg.generation.tasks = {
        TASKS[1]: {"max_attempts": 6, "max_success": 1},
        TASKS[0]: {"max_attempts": 5, "max_success": 2},
    }
    result = generate(pipeline, harness, cfg)
    assert harness.calls == [TASKS[0], TASKS[0], TASKS[1]]
    assert list(result) == ["base-000", "base-001", "base-002"]


@pytest.mark.parametrize("key", ["max_attempts", "max_success"])
def test_zero_skips_only_that_task(pipeline, cfg, harness, key):
    cfg.generation.tasks[TASKS[0]][key] = 0
    generate(pipeline, harness, cfg)
    assert harness.calls == [TASKS[1]] * 3


@pytest.mark.parametrize("saving", [True, False])
def test_database_run_applies_budgets_per_base_and_controls_final_pkls(
    pipeline, cfg, harness, monkeypatch, tmp_path, capsys, saving,
):
    assets = tmp_path / "assets"
    for base in ("log-a-ta", "log-b-tb"):
        folder = assets / base
        folder.mkdir(parents=True)
        (folder / "video_scene_dict.pkl").touch()
    cfg.tokens = ["ta", "tb"]
    cfg.output_dir = str(tmp_path / "outputs")
    cfg.save_scenario_description = saving
    for task in TASKS:
        cfg.generation.tasks[task] = {"max_attempts": 3, "max_success": 1}
    before = OmegaConf.to_container(cfg)
    monkeypatch.setattr(pipeline, "NuPlanDB", lambda **kwargs: SimpleNamespace(
        log=SimpleNamespace(map_version="test-map")))
    monkeypatch.setattr(pipeline, "get_maps_api", lambda *args: None)

    def features(builder, log, token, *args, **kwargs):
        wrapper = copy.deepcopy(harness.wrapper)
        wrapper.base = f"{log}-{token}"
        return wrapper

    monkeypatch.setattr(pipeline, "get_features_from_db", features)
    pipeline.process_database_based_approach(cfg, None, None, str(assets))
    assert harness.calls == list(TASKS) * 2
    assert len(harness.metrics) == len(harness.accepted_visualizations) == 4
    assert len(harness.original_visualizations) == 2
    files = sorted(Path(cfg.output_dir).rglob("*.pkl"))
    assert len(files) == (2 if saving else 0)
    for path in files:
        assert path.stem == path.parent.name
        result = pickle.loads(path.read_bytes())
        assert list(result) == [f"{path.stem}-000", f"{path.stem}-001"]
    assert OmegaConf.to_container(cfg) == before
    output = capsys.readouterr().out
    assert ("scene PKL saving is disabled" in output) == (not saving)
    assert "No valid scenario description" not in output


@pytest.mark.parametrize("key, value, message", [
    (f"generation.tasks.{TASKS[0]}.max_attempts", -1, "non-negative integer"),
    (f"generation.tasks.{TASKS[0]}.max_attempts", True, "non-negative integer"),
    (f"generation.tasks.{TASKS[0]}.max_attempts", 1.5, "non-negative integer"),
    (f"generation.tasks.{TASKS[0]}.max_success", "2", "non-negative integer"),
    (f"generation.tasks.{TASKS[0]}.max_success", None, "non-negative integer"),
    (f"generation.tasks.{TASKS[0]}.typo", 1, "max_attempts and max_success"),
    (f"generation.tasks.{TASKS[0]}", {"max_attempts": 1}, "max_attempts and max_success"),
    ("generation.tasks.unknown_task", {}, "must contain exactly"),
    ("generation.tasks", [], "must contain exactly"),
    ("generation", None, "tasks mapping"),
    ("generation.typo", 1, "tasks mapping"),
    ("save_scenario_description", "false", "true or false"),
    ("save_scenario_description", 0, "true or false"),
    ("max_iterations", 3, "max_attempts"),
    ("worker", {"max_workers": 36}, "runs sequentially"),
])
def test_invalid_generation_settings_fail_before_side_effects(
    pipeline, cfg, monkeypatch, capsys, key, value, message,
):
    OmegaConf.update(cfg, key, value, merge=False)
    monkeypatch.setattr(pipeline, "load_entrypoint_config", lambda path: SimpleNamespace(config=cfg))

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid settings must fail before runtime setup")

    for name in ("validate_runtime_paths", "setup_logging", "setup_model_and_feature_builder"):
        monkeypatch.setattr(pipeline, name, unexpected)
    assert pipeline.main(["--config", "unused"]) == 2
    assert message in capsys.readouterr().err


def test_partial_scenario_override_is_visible_in_validation(pipeline, monkeypatch, tmp_path, capsys):
    scene_filter = tmp_path / "filter.yaml"
    scene_filter.write_text("tokens: [ta]\n")
    scenario = tmp_path / "scenario.yaml"
    OmegaConf.save(OmegaConf.create({
        "scenario_name": "test", "scene_filter_path": str(scene_filter),
        "generation": {"tasks": {TASKS[0]: {"max_attempts": 10, "max_success": 2}}},
        "save_scenario_description": False,
    }), scenario)
    monkeypatch.setattr(pipeline, "validate_runtime_paths", lambda cfg: None)
    monkeypatch.setattr(pipeline, "setup_model_and_feature_builder",
                        lambda cfg: pytest.fail("Validation must not load the model"))
    loaded = pipeline.load_entrypoint_config(str(scenario))
    assert loaded.config.model == OmegaConf.load(DEFAULT_CONFIG).model
    assert pipeline.main(["--config", str(scenario), "--validate-config"]) == 0
    output = capsys.readouterr().out
    assert f"{TASKS[0]}: max_attempts=10, max_success=2" in output
    assert f"{TASKS[1]}: max_attempts=20, max_success=3" in output
    assert "save_scenario_description: false" in output
