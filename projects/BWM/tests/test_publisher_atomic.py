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
    spec = importlib.util.spec_from_file_location(
        "bwm_atomic_publisher",
        PUBLISHER_PATH,
    )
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


def _temporary_publication_files(destination):
    return list(destination.parent.glob(f".{destination.name}.*.tmp"))


def test_publishes_exact_simengine_pickle_contract(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source_b = _write_source(staging, "b", {"b": _scenario("b")})
    source_a = _write_source(staging, "a", {"a": _scenario("a")})
    publish_root = tmp_path / "augmented"

    result = publisher.publish_scenarios(
        staging,
        publish_root,
        "sample",
    )

    destination = publish_root / "sample" / "all_scenarios.pkl"
    assert result.destination == destination
    assert result.source_files == (source_a, source_b)
    assert result.source_count == 2
    assert result.scenario_count == 2
    assert result.replaced is False
    with destination.open("rb") as stream:
        assert pickle.load(stream) == {
            "a": _scenario("a"),
            "b": _scenario("b"),
        }
    assert _temporary_publication_files(destination) == []


def test_refuses_existing_destination_by_default(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    _write_source(staging, "new", {"new": _scenario("new")})
    publish_root = tmp_path / "augmented"
    destination = publish_root / "sample" / "all_scenarios.pkl"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"existing")

    with pytest.raises(publisher.PublicationError, match="already exists"):
        publisher.publish_scenarios(staging, publish_root, "sample")

    assert destination.read_bytes() == b"existing"
    assert _temporary_publication_files(destination) == []


def test_explicit_overwrite_replaces_existing_destination(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    _write_source(staging, "new", {"new": _scenario("new")})
    publish_root = tmp_path / "augmented"
    destination = publish_root / "sample" / "all_scenarios.pkl"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"existing")

    result = publisher.publish_scenarios(
        staging,
        publish_root,
        "sample",
        overwrite=True,
    )

    assert result.replaced is True
    with destination.open("rb") as stream:
        assert pickle.load(stream) == {"new": _scenario("new")}
    assert _temporary_publication_files(destination) == []


def test_invalid_replacement_preserves_existing_destination(tmp_path):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    source_dir = staging / "broken"
    source_dir.mkdir(parents=True)
    (source_dir / "broken.pkl").write_bytes(b"not a pickle")
    publish_root = tmp_path / "augmented"
    destination = publish_root / "sample" / "all_scenarios.pkl"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"existing")

    with pytest.raises(publisher.PublicationError, match="Unable to load"):
        publisher.publish_scenarios(
            staging,
            publish_root,
            "sample",
            overwrite=True,
        )

    assert destination.read_bytes() == b"existing"
    assert _temporary_publication_files(destination) == []


def test_write_failure_removes_temporary_file(tmp_path, monkeypatch):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    _write_source(staging, "new", {"new": _scenario("new")})
    publish_root = tmp_path / "augmented"
    destination = publish_root / "sample" / "all_scenarios.pkl"

    def fail_after_partial_write(value, stream, protocol):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(publisher.pickle, "dump", fail_after_partial_write)

    with pytest.raises(publisher.PublicationError, match="Unable to publish"):
        publisher.publish_scenarios(staging, publish_root, "sample")

    assert not destination.exists()
    assert _temporary_publication_files(destination) == []


def test_no_clobber_commit_preserves_concurrent_destination(tmp_path, monkeypatch):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    _write_source(staging, "new", {"new": _scenario("new")})
    publish_root = tmp_path / "augmented"
    destination = publish_root / "sample" / "all_scenarios.pkl"
    competing_value = {"other": _scenario("other")}

    def install_competing_destination(source, target):
        with Path(target).open("wb") as stream:
            pickle.dump(competing_value, stream)
        raise FileExistsError(target)

    monkeypatch.setattr(publisher.os, "link", install_competing_destination)

    with pytest.raises(publisher.PublicationError, match="already exists"):
        publisher.publish_scenarios(staging, publish_root, "sample")

    with destination.open("rb") as stream:
        assert pickle.load(stream) == competing_value
    assert _temporary_publication_files(destination) == []


@pytest.mark.parametrize(
    "scenario_name",
    ["", ".", "..", "nested/name", r"nested\name"],
)
def test_rejects_unsafe_scenario_name(tmp_path, scenario_name):
    publisher = _load_publisher()
    staging = tmp_path / "staging"
    _write_source(staging, "new", {"new": _scenario("new")})

    with pytest.raises(
        publisher.PublicationError,
        match="safe path component",
    ):
        publisher.publish_scenarios(
            staging,
            tmp_path / "augmented",
            scenario_name,
        )
