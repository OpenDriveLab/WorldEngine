import importlib.util
import pickle
import sys
from pathlib import Path

import pytest


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
PUBLISHER_PATH = (
    WORLDENGINE_ROOT
    / "projects"
    / "BWM"
    / "scripts"
    / "generation_general"
    / "publish_scenarios.py"
)


def _load_publisher():
    assert PUBLISHER_PATH.is_file(), "BWM publisher has not been implemented"
    spec = importlib.util.spec_from_file_location("bwm_publisher", PUBLISHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _scenario(scenario_id):
    return {
        "id": scenario_id,
        "name": scenario_id,
        "token": f"{scenario_id}-token",
        "dataset": "bwm.nuplan",
        "map": "sg-one-north",
        "log_length": 20,
        "sample_rate": 10,
        "base_timestamp": 123,
        "metadata": {},
        "cameras": {},
        "lidar": {},
        "object_track": {},
        "sdc_id": "ego",
        "map_features": {},
        "dynamic_map_states": {},
    }


def _write_source(staging, source_name, scenarios):
    source_dir = staging / source_name
    source_dir.mkdir(parents=True)
    source_path = source_dir / f"{source_name}.pkl"
    with source_path.open("wb") as stream:
        pickle.dump(scenarios, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return source_path


def test_discovers_only_sorted_canonical_source_pickles(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source_b = _write_source(staging, "b", {"b": _scenario("b")})
    source_a = _write_source(staging, "a", {"a": _scenario("a")})
    (staging / "loose.pkl").write_bytes(b"ignored")
    (staging / "a" / "other.pkl").write_bytes(b"ignored")
    nested = staging / "nested" / "c"
    nested.mkdir(parents=True)
    (nested / "c.pkl").write_bytes(b"ignored")

    discovered = publisher.discover_source_files(staging)

    assert discovered == [source_a, source_b]


def test_merges_multiple_valid_sources_deterministically(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source_b = _write_source(staging, "b", {"b": _scenario("b")})
    source_a = _write_source(staging, "a", {"a": _scenario("a")})

    merged = publisher.merge_source_files([source_a, source_b])

    assert list(merged) == ["a", "b"]
    assert merged["a"]["token"] == "a-token"
    assert merged["b"]["token"] == "b-token"


def test_rejects_missing_canonical_sources(tmp_path):
    publisher = _load_publisher()

    with pytest.raises(publisher.PublicationError, match="No canonical"):
        publisher.merge_source_files([])


def test_reports_corrupt_source_pickle(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source_dir = staging / "broken"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "broken.pkl"
    source_path.write_bytes(b"not a pickle")

    with pytest.raises(
        publisher.PublicationError,
        match=r"Unable to load.*broken\.pkl",
    ):
        publisher.merge_source_files([source_path])


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "must contain a mapping"),
        ({}, "must not be empty"),
    ],
)
def test_rejects_invalid_top_level_values(tmp_path, payload, message):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source = _write_source(staging, "invalid", payload)

    with pytest.raises(publisher.PublicationError, match=message):
        publisher.merge_source_files([source])


def test_rejects_non_string_scenario_id(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source = _write_source(staging, "invalid", {1: _scenario("one")})

    with pytest.raises(
        publisher.PublicationError,
        match="non-empty string scenario ID",
    ):
        publisher.merge_source_files([source])


def test_rejects_non_mapping_scenario(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source = _write_source(staging, "invalid", {"sample": []})

    with pytest.raises(
        publisher.PublicationError,
        match="scenario 'sample' must be a mapping",
    ):
        publisher.merge_source_files([source])


def test_rejects_missing_required_scenario_field(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    scenario = _scenario("sample")
    del scenario["dynamic_map_states"]
    source = _write_source(staging, "invalid", {"sample": scenario})

    with pytest.raises(
        publisher.PublicationError,
        match="missing required fields: dynamic_map_states",
    ):
        publisher.merge_source_files([source])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "different"),
        ("name", "different"),
    ],
)
def test_rejects_key_identity_mismatch(tmp_path, field, value):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    scenario = _scenario("sample")
    scenario[field] = value
    source = _write_source(staging, "invalid", {"sample": scenario})

    with pytest.raises(
        publisher.PublicationError,
        match=rf"scenario 'sample'.*{field}.*top-level key",
    ):
        publisher.merge_source_files([source])


@pytest.mark.parametrize("token", ["", None, 123])
def test_rejects_invalid_scenario_token(tmp_path, token):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    scenario = _scenario("sample")
    scenario["token"] = token
    source = _write_source(staging, "invalid", {"sample": scenario})

    with pytest.raises(
        publisher.PublicationError,
        match="token must be a non-empty string",
    ):
        publisher.merge_source_files([source])


def test_rejects_duplicate_ids_and_names_both_sources(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source_a = _write_source(staging, "a", {"duplicate": _scenario("duplicate")})
    source_b = _write_source(staging, "b", {"duplicate": _scenario("duplicate")})

    with pytest.raises(publisher.PublicationError) as error:
        publisher.merge_source_files([source_a, source_b])

    message = str(error.value)
    assert "Duplicate scenario ID 'duplicate'" in message
    assert str(source_a) in message
    assert str(source_b) in message
