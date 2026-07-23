import subprocess
import sys
from pathlib import Path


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


def test_validate_config_uses_legacy_mode_without_config_argument():
    result = _run_pipeline("--validate-config")

    assert result.returncode == 0, result.stderr
    assert "mode: legacy" in result.stdout
    assert "data_type: navtrain_ep_per1" in result.stdout
    assert "num_history_frames: 4" in result.stdout
    assert "num_future_frames: 16" in result.stdout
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
    assert (
        "runtime_unset: checkpoint, scenario_builder.data_root, "
        "scenario_builder.map_root, scenario_builder.sensor_root"
    ) in result.stdout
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
