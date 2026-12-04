"""Exercise scene membership through the database generation entry point."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf


@pytest.fixture
def pipeline(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "projects/BWM"))
    monkeypatch.syspath_prepend(str(root / "projects/BWM/scripts/generation_general"))
    return importlib.import_module("pipeline_w_opt")


@pytest.fixture
def generation(pipeline, monkeypatch, tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in ("log-a-ta", "log-a-tc", "log-b-tb"):
        folder = assets / name
        folder.mkdir()
        (folder / "video_scene_dict.pkl").touch()
    # An asset folder without its source metadata must never reach generation.
    (assets / "log-a-missing").mkdir()
    (assets / "README.txt").touch()
    loaded, generated, saved = [], [], []

    def load_features(builder, log, token, *args, **kwargs):
        loaded.append((log, token))
        return (log, token)

    def generate(wrapper, *args, **kwargs):
        generated.append(wrapper)
        return {"generated": {}}

    monkeypatch.setattr(pipeline, "NuPlanDB", lambda **kwargs: SimpleNamespace(
        log=SimpleNamespace(map_version="test-map")))
    monkeypatch.setattr(pipeline, "get_maps_api", lambda *args: object())
    monkeypatch.setattr(pipeline, "get_features_from_db", load_features)
    monkeypatch.setattr(pipeline, "generate_valid_scenarios", generate)
    monkeypatch.setattr(pipeline, "save_scenario_description",
                        lambda scene, output, prefix: saved.append(prefix))
    return SimpleNamespace(assets=assets, loaded=loaded, generated=generated, saved=saved)


def make_config(tmp_path, selection, source):
    defaults = Path(__file__).resolve().parents[1] / "configs/default.yaml"
    cfg = OmegaConf.merge(OmegaConf.load(defaults), {
        "scenario_builder": {"data_root": "unused", "map_root": "unused"},
        "openscene_data_root": "unused", "output_dir": str(tmp_path / "outputs"),
        "num_history_frames": 4, "num_future_frames": 16,
        "world_engine_compatible": True,
    })
    if source == "file":
        path = tmp_path / "filter.yaml"
        OmegaConf.save(OmegaConf.create(selection), path)
        cfg.scene_filter_path = str(path)
        # The referenced SceneFilter remains the source of membership rules.
        cfg.log_names = ["stale-log"]
        cfg.tokens = ["stale-token"]
    else:
        cfg = OmegaConf.merge(cfg, selection)
    return cfg


@pytest.mark.parametrize("source", ["file", "direct"])
@pytest.mark.parametrize(
    "selection, expected",
    [
        ({"log_names": ["log-a"], "tokens": ["ta", "tb"]}, {("log-a", "ta")}),
        ({"log_names": ["log-b", "log-a"], "tokens": ["ta"]}, {("log-a", "ta")}),
        ({"log_names": ["log-a"]}, {("log-a", "ta"), ("log-a", "tc")}),
        ({"tokens": ["tb", "tc"]}, {("log-b", "tb"), ("log-a", "tc")}),
        ({"log_names": None, "tokens": ["tb"]}, {("log-b", "tb")}),
        ({"log_names": ["log-a"], "tokens": None}, {("log-a", "ta"), ("log-a", "tc")}),
        ({"tokens": []}, set()),
        ({"log_names": []}, set()),
        ({"log_names": ["log-a"], "tokens": []}, set()),
        ({"log_names": [], "tokens": ["ta"]}, set()),
        ({"log_names": [], "tokens": []}, set()),
        ({"tokens": ["missing", "unknown"]}, set()),
    ],
    ids=["intersection", "independent_lists", "logs_only", "tokens_only", "null_logs",
         "null_tokens", "empty_tokens", "empty_logs", "logs_with_empty_tokens",
         "tokens_with_empty_logs", "both_empty", "unavailable_assets"],
)
def test_only_selected_available_scenes_reach_generation(
    pipeline, generation, tmp_path, source, selection, expected,
):
    cfg = make_config(tmp_path, selection, source)
    pipeline.process_database_based_approach(cfg, None, None, str(generation.assets))
    assert set(generation.loaded) == expected
    assert generation.generated == generation.loaded
    assert set(generation.saved) == {f"{log}-{token}" for log, token in expected}


@pytest.mark.parametrize("source", ["file", "direct"])
@pytest.mark.parametrize("selection", [{}, {"log_names": None, "tokens": None}])
def test_missing_selection_cannot_expand_to_all_assets(pipeline, generation, tmp_path, source, selection):
    cfg = make_config(tmp_path, selection, source)
    with pytest.raises(pipeline.ConfigError, match="SceneFilter must define log_names or tokens"):
        pipeline.process_database_based_approach(cfg, None, None, str(generation.assets))
    assert generation.loaded == generation.generated == generation.saved == []


def test_existing_canonical_output_is_still_skipped(pipeline, generation, tmp_path):
    cfg = make_config(tmp_path, {"log_names": ["log-a"]}, "file")
    existing = Path(cfg.output_dir) / "log-a-ta" / "log-a-ta.pkl"
    existing.parent.mkdir(parents=True)
    existing.touch()
    pipeline.process_database_based_approach(cfg, None, None, str(generation.assets))
    assert generation.generated == [("log-a", "tc")]


def test_scene_identity_preserves_both_log_and_token(pipeline, generation, tmp_path):
    duplicate_token = generation.assets / "log-b-ta"
    duplicate_token.mkdir()
    (duplicate_token / "video_scene_dict.pkl").touch()
    cfg = make_config(tmp_path, {"tokens": ["ta"]}, "file")
    pipeline.process_database_based_approach(cfg, None, None, str(generation.assets))
    assert set(generation.generated) == {("log-a", "ta"), ("log-b", "ta")}
