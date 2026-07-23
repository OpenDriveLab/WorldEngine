import os
import subprocess
from pathlib import Path

import pytest


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = WORLDENGINE_ROOT / "scripts" / "run_bwm.sh"
PIPELINE = (
    WORLDENGINE_ROOT
    / "projects"
    / "BWM"
    / "scripts"
    / "generation_general"
    / "pipeline_w_opt.py"
)
SCENARIO = "projects/BWM/configs/scenarios/navtrain_50pct_ep_1pct.yaml"


def _fake_python(tmp_path, *, exit_code=0):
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
    return env, capture_path


def _run_launcher(tmp_path, *arguments, exit_code=0):
    env, capture_path = _fake_python(tmp_path, exit_code=exit_code)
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


@pytest.mark.parametrize(
    ("subcommand", "expected"),
    [
        (
            "validate",
            [str(PIPELINE), "--validate-config", "--config", SCENARIO],
        ),
        (
            "generate",
            [str(PIPELINE), "--config", SCENARIO],
        ),
    ],
)
def test_dispatches_from_any_working_directory(tmp_path, subcommand, expected):
    result, captured = _run_launcher(
        tmp_path,
        subcommand,
        "--config",
        SCENARIO,
    )

    assert result.returncode == 0, result.stderr
    assert captured == expected


@pytest.mark.parametrize(
    "arguments",
    [
        (),
        ("unknown",),
    ],
)
def test_rejects_missing_or_unknown_subcommand(tmp_path, arguments):
    result, captured = _run_launcher(tmp_path, *arguments)

    assert result.returncode == 2
    assert "Usage: scripts/run_bwm.sh {validate|generate|publish}" in result.stderr
    assert captured == []


def test_propagates_pipeline_exit_code(tmp_path):
    result, _ = _run_launcher(
        tmp_path,
        "generate",
        "--config",
        SCENARIO,
        exit_code=7,
    )

    assert result.returncode == 7
