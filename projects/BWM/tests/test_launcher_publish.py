import os
import subprocess
from pathlib import Path


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = WORLDENGINE_ROOT / "scripts" / "run_bwm.sh"
PUBLISHER = (
    WORLDENGINE_ROOT
    / "projects"
    / "BWM"
    / "scripts"
    / "generation_general"
    / "publish_scenarios.py"
)
SCENARIO = "projects/BWM/configs/scenarios/navtrain_50pct_ep_1pct.yaml"


def _run_launcher(tmp_path, *arguments, exit_code=0):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_path = tmp_path / "python-arguments.txt"
    fake_python = bin_dir / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$@" > "$BWM_LAUNCHER_CAPTURE"\n'
        'exit "${BWM_FAKE_EXIT_CODE:-0}"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["BWM_LAUNCHER_CAPTURE"] = str(capture_path)
    env["BWM_FAKE_EXIT_CODE"] = str(exit_code)
    result = subprocess.run(
        ["bash", str(LAUNCHER), *arguments],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    captured = (
        capture_path.read_text(encoding="utf-8").splitlines()
        if capture_path.exists()
        else []
    )
    return result, captured


def test_dispatches_publish_from_any_working_directory(tmp_path):
    result, captured = _run_launcher(
        tmp_path,
        "publish",
        "--config",
        SCENARIO,
        "--overwrite",
    )

    assert result.returncode == 0, result.stderr
    assert captured == [
        str(PUBLISHER),
        "--config",
        SCENARIO,
        "--overwrite",
    ]


def test_propagates_publisher_exit_code(tmp_path):
    result, _ = _run_launcher(
        tmp_path,
        "publish",
        "--config",
        SCENARIO,
        exit_code=9,
    )

    assert result.returncode == 9


def test_usage_lists_publish(tmp_path):
    result, captured = _run_launcher(tmp_path, "unknown")

    assert result.returncode == 2
    assert (
        "Usage: scripts/run_bwm.sh {validate|generate|publish}"
        in result.stderr
    )
    assert captured == []
