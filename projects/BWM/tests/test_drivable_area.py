"""Keep DAC aligned with the complete nuPlan geometry and its polygon holes."""

import copy
import importlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, box, mapping, shape
from shapely.ops import unary_union


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    for relative in ("projects/BWM", "projects/BWM/scripts/generation_general", "projects/SimEngine"):
        monkeypatch.syspath_prepend(str(root / relative))
    return SimpleNamespace(
        export=importlib.import_module("utils.nuplan_utils"),
        converter=importlib.import_module("post_processor.eval_metric.description_converter"),
        metrics=importlib.import_module("post_processor.eval_metric.standalone_metrics"),
        native=importlib.import_module("nuplan.common.maps.nuplan_map.nuplan_map"),
        publisher=importlib.import_module("publish_scenarios"),
        sim=importlib.import_module("worldengine.scenario.scenarios.scenario_description"),
    )


@pytest.fixture
def native_map(modules):
    origin = np.array([1000.0, 2000.0])
    parking = Polygon(box(60, 0, 80, 20).exterior.coords,
                      [box(67, 7, 73, 13).exterior.coords])
    local = {
        "road_segments": [box(0, 0, 10, 10)],
        "intersections": [box(10, 0, 30, 10)],
        "generic_drivable_areas": [box(40, 0, 50, 10)],
        "carpark_areas": [MultiPolygon([parking, box(120, 0, 130, 10)])],
    }
    expected = unary_union([geometry for values in local.values() for geometry in values])
    layers = {
        name: gpd.GeoDataFrame(geometry=[translate(geometry, *origin) for geometry in values])
        for name, values in local.items()
    }
    # A remote polygon should not be included in this scene's metadata.
    layers["road_segments"] = gpd.GeoDataFrame(geometry=[
        *layers["road_segments"].geometry, box(4000, 5000, 4010, 5010),
    ])
    loaded = []

    def load_vector_layer(map_name, layer_name):
        loaded.append(layer_name)
        return layers[layer_name]

    api = modules.native.NuPlanMap(SimpleNamespace(load_vector_layer=load_vector_layer), "test-map")
    return SimpleNamespace(api=api, origin=origin, expected=expected, loaded=loaded)


def make_scene(native_map, position, authoritative=True, legacy_covers_everything=False):
    def track(token):
        track_position = np.asarray(position, dtype=float).copy()
        # Explicit rear-axle data keeps geometry tests independent of the
        # separate export-coordinate correction and exercises legacy tracks.
        coordinate_system = "rear_axle" if token == "ego" else "center"
        if token == "ego":
            track_position[0] -= get_pacifica_parameters().rear_axle_to_center
        return {
            "type": "VEHICLE",
            "state": {
                "position": np.tile([*track_position, 0.0], (5, 1)),
                "heading": np.zeros(5), "velocity": np.zeros((5, 2)),
                "valid": np.ones(5), "length": np.full((5, 1), 4.0),
                "width": np.full((5, 1), 2.0), "height": np.full((5, 1), 1.5),
            },
            "metadata": {"object_id": token, "type": "VEHICLE", "coordinate_system": coordinate_system},
        }

    lane = box(-50, -50, 250, 80) if legacy_covers_everything else box(0, 0, 10, 10)
    scene = {
        "id": "example", "name": "example", "token": "example-token", "dataset": "bwm.nuplan",
        "map": "test-map", "log_length": 5, "sample_rate": 10, "base_timestamp": 123,
        "cameras": {}, "lidar": {}, "sdc_id": "ego", "dynamic_map_states": {},
        "metadata": {"old_origin_in_current_coordinate": -native_map.origin},
        "object_track": {token: track(token) for token in ("ego", "car")},
        "map_features": {"lane": {
            "type": "LANE_SURFACE_STREET", "polygon": np.asarray(lane.exterior.coords),
            "polyline": np.array([[0.0, 5.0], [10.0, 5.0]]),
        }},
    }
    if authoritative:
        scene["metadata"]["drivable_area"] = {
            "source": "nuplan.DRIVABLE_AREA", "coordinate_system": "global",
            "geometry": mapping(translate(native_map.expected, *native_map.origin)),
        }
    return scene


def score(modules, scene, token="ego"):
    agent, _, map_info = modules.converter.convert_scenario_data_with_agent_token(scene, token)
    return modules.metrics.StandaloneMetricsCalculator().calculate_dac_metric_for_agent(agent, map_info)[0]


def test_export_uses_all_native_layers_and_preserves_holes(modules, native_map):
    payload = modules.export.extract_drivable_area(native_map.api, native_map.origin, radius=200)
    # Persist only native Python values; both JSON and pickle preserve this geometry.
    payload = pickle.loads(pickle.dumps(json.loads(json.dumps(payload))))
    assert payload["source"] == "nuplan.DRIVABLE_AREA"
    assert payload["coordinate_system"] == "global"
    local_geometry = translate(shape(payload["geometry"]), *(-native_map.origin))
    assert local_geometry.equals(native_map.expected)
    assert set(native_map.loaded) == {
        "road_segments", "intersections", "generic_drivable_areas", "carpark_areas",
    }


@pytest.mark.parametrize("token", ["ego", "car"])
@pytest.mark.parametrize(
    "position, expected, broad_legacy_lane",
    [
        ((5, 5), 1.0, False),
        ((20, 5), 1.0, False),
        ((45, 5), 1.0, False),
        ((65, 5), 1.0, False),
        ((125, 5), 1.0, False),
        ((70, 10), 0.0, True),
        ((150, 50), 0.0, True),
        ((-1, 5), 0.25, False),
    ],
    ids=["road", "intersection", "generic_area", "parking", "multipolygon_part", "hole", "off_road", "partial_overlap"],
)
def test_dac_uses_native_area_in_the_tracks_coordinate_frame(modules, native_map, token, position, expected, broad_legacy_lane):
    scene = make_scene(native_map, position, legacy_covers_everything=broad_legacy_lane)
    assert score(modules, scene, token) == pytest.approx(expected)


def test_legacy_scene_still_uses_its_lane_polygons(modules, native_map):
    assert score(modules, make_scene(native_map, (5, 5), authoritative=False)) == 1.0
    assert score(modules, make_scene(native_map, (20, 5), authoritative=False)) == 0.0


@pytest.mark.parametrize("problem", ["local_coordinates", "empty_geometry", "non_polygon"])
def test_malformed_authoritative_area_does_not_silently_fall_back(modules, native_map, problem):
    scene = make_scene(native_map, (5, 5))
    payload = scene["metadata"]["drivable_area"]
    if problem == "local_coordinates":
        payload["coordinate_system"] = "local"
    elif problem == "empty_geometry":
        payload["geometry"] = mapping(Polygon())
    else:
        payload["geometry"] = {"type": "Point", "coordinates": [1005.0, 2005.0]}
    with pytest.raises(ValueError, match="drivable.area"):
        score(modules, scene)


def test_empty_native_query_is_reported_instead_of_assuming_dac_pass(modules, native_map):
    with pytest.raises(ValueError, match="drivable.area"):
        modules.export.extract_drivable_area(native_map.api, (10000, 10000), radius=10)


def test_publication_and_simengine_loading_preserve_dac_geometry(modules, native_map, tmp_path):
    scene = make_scene(native_map, (20, 5))
    original_geometry = copy.deepcopy(scene["metadata"]["drivable_area"])
    source = tmp_path / "source.pkl"
    source.write_bytes(pickle.dumps({scene["id"]: scene}))
    published = modules.publisher.merge_source_files([source])
    loaded = modules.sim.ScenarioDescription(published[scene["id"]])
    loaded = modules.sim.ScenarioDescription.centralize_to_ego_car_initial_position(loaded)
    modules.sim.ScenarioDescription.update_summaries(loaded)
    modules.sim._recursive_check_type(loaded["metadata"]["drivable_area"], modules.sim.ScenarioDescription.ALLOW_TYPES)
    modules.sim.ScenarioDescription._check_map_features(loaded["map_features"])
    assert loaded["metadata"]["drivable_area"] == original_geometry
    assert score(modules, loaded) == 1.0
