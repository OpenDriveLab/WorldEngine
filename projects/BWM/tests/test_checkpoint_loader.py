import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]
LOADER_PATH = (
    WORLDENGINE_ROOT
    / "projects"
    / "BWM"
    / "scripts"
    / "generation_general"
    / "utils"
    / "checkpoint_loader.py"
)

KNOWN_TRAINING_METADATA = (
    (
        "nuplan_extent.planning.training.modeling.objectives.diffusion_objective",
        "DiffusionObjective",
    ),
    (
        "nuplan_extent.planning.training.modeling.metrics.dummy_metric",
        "DummyMetric",
    ),
    (
        "nuplan_extent.planning.training.modeling.aggregated_metrics.behavior_prediction",
        "BehaviorPredictionMetric",
    ),
)


def _load_checkpoint_loader():
    assert LOADER_PATH.is_file(), "checkpoint loader has not been implemented"
    spec = importlib.util.spec_from_file_location(
        "bwm_checkpoint_loader",
        LOADER_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_checkpoint(
    tmp_path,
    module_name,
    class_name,
):
    checkpoint_path = tmp_path / f"{class_name}.ckpt"
    script = """
import collections
import sys
import types

import torch


checkpoint_path, module_name, class_name = sys.argv[1:]
module_parts = module_name.split(".")
for index in range(1, len(module_parts) + 1):
    current_name = ".".join(module_parts[:index])
    current_module = types.ModuleType(current_name)
    if index < len(module_parts):
        current_module.__path__ = []
    sys.modules[current_name] = current_module
    if index > 1:
        parent_name = ".".join(module_parts[: index - 1])
        setattr(
            sys.modules[parent_name],
            module_parts[index - 1],
            current_module,
        )

metadata_class = type(class_name, (), {})
metadata_class.__module__ = module_name
setattr(sys.modules[module_name], class_name, metadata_class)

torch.save(
    {
        "state_dict": collections.OrderedDict(
            {"model.weight": torch.tensor([1.0])}
        ),
        "training_metadata": metadata_class(),
    },
    checkpoint_path,
)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(checkpoint_path),
            module_name,
            class_name,
        ],
        cwd=WORLDENGINE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return checkpoint_path


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    KNOWN_TRAINING_METADATA,
)
def test_loads_state_dict_without_deleted_training_metadata(
    tmp_path,
    module_name,
    class_name,
):
    checkpoint = _write_synthetic_checkpoint(
        tmp_path,
        module_name,
        class_name,
    )
    with pytest.raises(ModuleNotFoundError):
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False,
        )

    loader = _load_checkpoint_loader()
    state_dict = loader.load_inference_state_dict(checkpoint)

    assert list(state_dict) == ["model.weight"]
    assert torch.equal(
        state_dict["model.weight"],
        torch.tensor([1.0]),
    )


def test_does_not_ignore_unknown_missing_classes(tmp_path):
    checkpoint = _write_synthetic_checkpoint(
        tmp_path,
        "removed.unrelated.metadata",
        "UnknownMetadata",
    )
    loader = _load_checkpoint_loader()

    with pytest.raises(ModuleNotFoundError):
        loader.load_inference_state_dict(checkpoint)


def test_rejects_checkpoint_without_mapping_state_dict(tmp_path):
    checkpoint = tmp_path / "malformed.ckpt"
    torch.save({"state_dict": None}, checkpoint)
    loader = _load_checkpoint_loader()

    with pytest.raises(
        loader.CheckpointFormatError,
        match="mapping-valued 'state_dict'",
    ):
        loader.load_inference_state_dict(checkpoint)
