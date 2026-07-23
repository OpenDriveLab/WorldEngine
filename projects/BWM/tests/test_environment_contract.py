from pathlib import Path

import yaml


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
BWM_ROOT = WORLDENGINE_ROOT / "projects" / "BWM"
ENVIRONMENT = BWM_ROOT / "environment.yml"
RUNTIME_REQUIREMENTS = BWM_ROOT / "requirements.txt"
DEV_REQUIREMENTS = BWM_ROOT / "requirements-dev.txt"
NEXUS_REQUIREMENTS = BWM_ROOT / "requirements_nexus.txt"
PUBLIC_ENTRYPOINT = WORLDENGINE_ROOT / "scripts" / "run_bwm.sh"

NUPLAN_REQUIREMENT = (
    "nuplan-devkit @ "
    "git+https://github.com/motional/nuplan-devkit.git"
    "@e9241677997dd86bfc0bcd44817ab04fe631405b"
)


def _meaningful_lines(path):
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_environment_defines_the_single_bwm_platform():
    config = yaml.safe_load(ENVIRONMENT.read_text(encoding="utf-8"))
    dependencies = config["dependencies"]
    pip_sections = [
        dependency["pip"]
        for dependency in dependencies
        if isinstance(dependency, dict) and "pip" in dependency
    ]

    assert config["name"] == "bwm"
    assert config["channels"] == ["pytorch", "nvidia", "conda-forge"]
    assert "python=3.9" in dependencies
    assert "pytorch=2.3.0" in dependencies
    assert "torchvision=0.18.0" in dependencies
    assert "pytorch-cuda=12.1" in dependencies
    assert pip_sections == []


def test_runtime_requirements_are_public_and_inference_only():
    text = RUNTIME_REQUIREMENTS.read_text(encoding="utf-8")
    lines = _meaningful_lines(RUNTIME_REQUIREMENTS)
    banned_fragments = (
        "/cpfs01",
        "/inspire",
        "file://",
        "git+ssh",
        "flash_attn",
        "tensorflow",
        "waymo-open-dataset",
        "wandb",
        "requirements_nexus",
    )

    assert NUPLAN_REQUIREMENT in lines
    assert "pytorch-lightning==2.2.5" in lines
    assert "casadi==3.7.2" in lines
    assert "numba==0.60.0" in lines
    assert "shapely==2.0.7" in lines
    assert not any(
        line.startswith(("torch==", "torchvision==", "torchaudio=="))
        for line in lines
    )
    for fragment in banned_fragments:
        assert fragment not in text


def test_dev_requirements_extend_runtime_without_a_second_environment():
    lines = _meaningful_lines(DEV_REQUIREMENTS)

    assert lines[0] == "-r requirements.txt"
    assert "pytest==8.4.2" in lines
    assert not NEXUS_REQUIREMENTS.exists()


def test_public_runtime_surface_is_portable_and_uses_bwm_identity():
    public_files = [
        path
        for path in BWM_ROOT.rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".yaml", ".yml", ".txt"}
        and "docs" not in path.parts
        and "tests" not in path.parts
    ]
    public_files.append(PUBLIC_ENTRYPOINT)

    banned_fragments = (
        "/cpfs01",
        "/inspire",
        "scenegen.nuplan",
    )
    violations = {}
    for path in public_files:
        text = path.read_text(encoding="utf-8")
        matches = [
            fragment for fragment in banned_fragments if fragment in text
        ]
        if matches:
            violations[str(path.relative_to(WORLDENGINE_ROOT))] = matches

    assert violations == {}
