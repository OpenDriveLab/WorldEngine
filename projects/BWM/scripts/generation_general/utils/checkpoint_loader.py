"""Compatibility loading for trusted BWM inference checkpoints."""

import pickle
from collections.abc import Mapping

import torch


_IGNORED_TRAINING_METADATA = {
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
}


class CheckpointFormatError(ValueError):
    """Raised when an inference checkpoint has no usable state dictionary."""


class _DiscardedTrainingMetadata:
    """Stand-in for training-only metadata that inference never consumes."""

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _InferenceCheckpointUnpickler(pickle.Unpickler):
    """Ignore only the known training metadata removed from public BWM."""

    def find_class(self, module, name):
        if (module, name) in _IGNORED_TRAINING_METADATA:
            return _DiscardedTrainingMetadata
        return super().find_class(module, name)


class _InferenceCheckpointPickleModule:
    """Minimal pickle-module interface consumed by ``torch.load``."""

    Unpickler = _InferenceCheckpointUnpickler
    load = staticmethod(pickle.load)


def load_inference_state_dict(checkpoint_path, map_location="cpu"):
    """Load and validate the state dictionary from a trusted BWM checkpoint."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        pickle_module=_InferenceCheckpointPickleModule,
        weights_only=False,
    )
    if not isinstance(checkpoint, Mapping):
        raise CheckpointFormatError(
            "Inference checkpoint root must be a mapping"
        )

    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise CheckpointFormatError(
            "Inference checkpoint must contain a mapping-valued 'state_dict'"
        )
    return state_dict
