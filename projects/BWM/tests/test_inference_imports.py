import subprocess
import sys
from pathlib import Path


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
BWM_ROOT = WORLDENGINE_ROOT / "projects" / "BWM"
PIPELINE_DIR = BWM_ROOT / "scripts" / "generation_general"
DEFAULT_CONFIG = BWM_ROOT / "configs" / "default.yaml"

BLOCKED_MODULES = (
    "alf",
    "cvxpy",
    "diffusers",
    "perceiver",
    "ray",
    "rotary_embedding_torch",
    "tensorflow",
    "torchaudio",
    "wandb",
    "waymo_open_dataset",
)


def test_default_inference_graph_imports_without_optional_research_packages():
    probe = f"""
import importlib
import sys
from pathlib import Path

from omegaconf import OmegaConf

for module_name in {BLOCKED_MODULES!r}:
    sys.modules[module_name] = None

bwm_root = Path({str(BWM_ROOT)!r})
pipeline_dir = Path({str(PIPELINE_DIR)!r})
sys.path.insert(0, str(bwm_root))
sys.path.insert(0, str(pipeline_dir))

import pipeline_w_opt


def collect_targets(node):
    if isinstance(node, dict):
        target = node.get("_target_")
        if target:
            yield str(target)
        for child in node.values():
            yield from collect_targets(child)
    elif isinstance(node, list):
        for child in node:
            yield from collect_targets(child)


config = OmegaConf.to_container(
    OmegaConf.load(Path({str(DEFAULT_CONFIG)!r})),
    resolve=False,
)
targets = sorted(set(collect_targets(config)))
for target in targets:
    module_name, attribute = target.rsplit(".", 1)
    module = importlib.import_module(module_name)
    getattr(module, attribute)

print(f"loaded_targets={{len(targets)}}")
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=WORLDENGINE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "loaded_targets=" in result.stdout
