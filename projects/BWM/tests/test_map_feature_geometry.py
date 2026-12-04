"""Keep database map inputs consistent with the training feature builder."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon


@pytest.mark.parametrize("feature_type", ["LANE", "LANE_CONNECTOR", "STOP_LINE", "CROSSWALK"])
@pytest.mark.parametrize("heading", [None, np.pi / 2], ids=["translated", "rotated"])
def test_map_geometry_matches_training_features(monkeypatch, feature_type, heading):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "projects/BWM"))
    monkeypatch.syspath_prepend(str(root / "projects/BWM/scripts/generation_general"))
    loader = importlib.import_module("data_loaders.database_loader")
    training = importlib.import_module(
        "nuplan_extent.planning.training.preprocessing.features.raster_builders"
    )
    map_object = SimpleNamespace(
        baseline_path=SimpleNamespace(
            linestring=LineString([(100, 200), (101, 204), (104, 210)])
        ),
        polygon=Polygon([(99, 198), (107, 198), (107, 212), (99, 212)]),
        speed_limit_mps=8.5,
    )
    offset = np.array([100.0, 200.0])
    rotation = None if heading is None else (np.cos(heading), np.sin(heading))
    actual = loader.MapObjectWrapper(map_object, feature_type, offset, rotation)

    # Match the real training geometry, including its point order.
    if feature_type in ("LANE", "LANE_CONNECTOR"):
        expected = training._linestring_to_coords(map_object) - offset
    else:
        expected = training._polygon_to_coords(map_object) - offset
    if rotation is not None:
        c, s = rotation
        expected = expected @ np.array([[c, -s], [s, c]])

    np.testing.assert_allclose(actual.coords, expected, atol=1e-12)
    assert actual.object_type == feature_type
    assert actual.speed_limit == 8.5
