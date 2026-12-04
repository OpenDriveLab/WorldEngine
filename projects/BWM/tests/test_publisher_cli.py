import pickle
import subprocess
import sys
from pathlib import Path


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
PUBLISHER_PATH = (
    WORLDENGINE_ROOT
    / "projects"
    / "BWM"
    / "scripts"
    / "generation_general"
    / "publish_scenarios.py"
)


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


def _build_fixture(tmp_path):
    staging = tmp_path / "staging"
    source_dir = staging / "source"
    source_dir.mkdir(parents=True)
    with (source_dir / "source.pkl").open("wb") as stream:
        pickle.dump({"sample": _scenario("sample")}, stream)

    scene_filter = tmp_path / "scene-filter.yaml"
    scene_filter.write_text("tokens:\n  - token-a\n", encoding="utf-8")
    publish_root = tmp_path / "augmented"
    config = tmp_path / "scenario.yaml"
    config.write_text(
        "\n".join(
            [
                "scenario_name: sample",
                "data_type: navtrain_ep_per1",
                f"scene_filter_path: {scene_filter}",
                f"output_dir: {staging}",
                f"publish_root: {publish_root}",
            ]
        ),
        encoding="utf-8",
    )
    return config, staging, publish_root


def _run_publisher(tmp_path, config, *extra_arguments):
    return subprocess.run(
        [
            sys.executable,
            str(PUBLISHER_PATH),
            "--config",
            str(config),
            *extra_arguments,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_publishes_layered_config_from_any_working_directory(tmp_path):
    config, staging, publish_root = _build_fixture(tmp_path)

    result = _run_publisher(tmp_path, config)

    destination = publish_root / "sample" / "all_scenarios.pkl"
    assert result.returncode == 0, result.stderr
    assert f"staging: {staging}" in result.stdout
    assert f"destination: {destination}" in result.stdout
    assert "source_files: 1" in result.stdout
    assert "scenarios: 1" in result.stdout
    assert "replaced: no" in result.stdout
    with destination.open("rb") as stream:
        assert pickle.load(stream) == {"sample": _scenario("sample")}


def test_cli_requires_explicit_overwrite(tmp_path):
    config, _, publish_root = _build_fixture(tmp_path)
    destination = publish_root / "sample" / "all_scenarios.pkl"

    first = _run_publisher(tmp_path, config)
    refused = _run_publisher(tmp_path, config)
    replaced = _run_publisher(tmp_path, config, "--overwrite")

    assert first.returncode == 0, first.stderr
    assert refused.returncode == 2
    assert "Publication error:" in refused.stderr
    assert "already exists" in refused.stderr
    assert replaced.returncode == 0, replaced.stderr
    assert "replaced: yes" in replaced.stdout
    assert destination.is_file()


def test_cli_reports_missing_scenario_config(tmp_path):
    result = _run_publisher(tmp_path, tmp_path / "missing.yaml")

    assert result.returncode == 2
    assert "Configuration error:" in result.stderr
