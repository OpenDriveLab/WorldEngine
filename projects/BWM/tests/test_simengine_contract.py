"""Exercise BWM conversion against the existing SimEngine consumers on CPU."""

import copy
import importlib
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import geopandas as gpd
import pytest
from pyquaternion import Quaternion
from shapely.geometry import box, shape


WORLDENGINE_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def modules(monkeypatch):
    for relative_path in (
        "projects/BWM",
        "projects/BWM/scripts/generation_general",
        "projects/SimEngine",
    ):
        monkeypatch.syspath_prepend(str(WORLDENGINE_ROOT / relative_path))
    return SimpleNamespace(
        loader=importlib.import_module("data_loaders.database_loader"),
        converter=importlib.import_module("processors.data_converter"),
        features=importlib.import_module(
            "nuplan_extent.planning.training.preprocessing.features.scene_tensor"
        ),
        metrics=importlib.import_module("post_processor.eval_metric.description_converter"),
        baseline=importlib.import_module("worldengine.utils.dataset_utils.nuplan.nuplan_utils"),
        engine=importlib.import_module("worldengine.engine.base_engine"),
        renderer=importlib.import_module("worldengine.manager.render_manager"),
        vehicle=importlib.import_module("worldengine.components.agents.vehicle_model.vehicle_utils"),
        parameters=importlib.import_module("worldengine.components.agents.vehicle_model.pacifica_vehicle"),
    )


@pytest.fixture(params=[0.0, np.pi / 2, -2.0], ids=["east", "north", "southwest"])
def converted_scene(request, modules, monkeypatch, tmp_path):
    log_name = "example-log"
    tokens = [f"token{i}" for i in range(21)]
    pcs = {}
    for i, token in enumerate(tokens):
        quaternion = Quaternion(axis=[0, 0, 1], angle=request.param + i * 0.015)
        pose = SimpleNamespace(
            x=100.0 + i * 2.0, y=200.0 + i * 0.5,
            quaternion=quaternion,
            qw=quaternion.w, qx=quaternion.x, qy=quaternion.y, qz=quaternion.z,
            vx=4.0, vy=1.0, acceleration_x=0.0, acceleration_y=0.0,
            timestamp=1_000_000 + i * 500_000,
        )
        agent = SimpleNamespace(
            category=SimpleNamespace(name="vehicle"), track_token="other-car",
            x=pose.x + 12.0, y=pose.y + 4.0, yaw=0.0,
            vx=4.0, vy=1.0, length=4.5, width=2.0, height=1.5,
        )
        pcs[token] = SimpleNamespace(
            ego_pose=pose, timestamp=pose.timestamp, lidar_boxes=[agent],
        )
    database = SimpleNamespace(
        lidar_pc=SimpleNamespace(get=lambda token: pcs[token]),
        map_name="sg-one-north", log=SimpleNamespace(cameras=[]),
    )
    drivable_geometry = box(80, 180, 180, 240)
    map_api = SimpleNamespace(
        get_proximal_map_objects=lambda *args: {},
        _get_vector_map_layer=lambda layer: gpd.GeoDataFrame(geometry=[drivable_geometry]),
    )
    map_polyline = np.array([[90.0, 200.0], [150.0, 210.0]])
    monkeypatch.setattr(modules.loader, "NuPlanDB", lambda **kwargs: database)
    monkeypatch.setattr(modules.loader, "GPKGMapsDB", lambda **kwargs: None)
    monkeypatch.setattr(modules.loader, "get_maps_api", lambda *args: map_api)
    monkeypatch.setattr(modules.converter, "NuPlanDB", lambda **kwargs: database)
    monkeypatch.setattr(modules.converter, "extract_traffic_light", lambda **kwargs: {})
    monkeypatch.setattr(
        modules.converter, "extract_map_features",
        lambda **kwargs: {"road": {
            "type": "LANE_SURFACE_STREET",
            "polyline": map_polyline - kwargs["initial_ego_center"],
        }},
    )

    (tmp_path / f"{log_name}.db").touch()
    metadata_dir = tmp_path / "meta_datas/trainval"
    metadata_dir.mkdir(parents=True)
    with (metadata_dir / f"{log_name}.pkl").open("wb") as stream:
        pickle.dump([{"token": token, "lidar_path": f"lidar/{token}.pcd"}
                     for token in tokens], stream)
    asset_dir = tmp_path / f"{log_name}-{tokens[4]}"
    asset_dir.mkdir()
    with (asset_dir / "video_scene_dict.pkl").open("wb") as stream:
        pickle.dump({"video": {"frame_infos": [
            {"ego2global": np.eye(4)} for _ in tokens
        ]}}, stream)
    builder = SimpleNamespace(
        _radius=100.0, _map_features=[], _num_max_agents=[128, 64, 32],
        _map_num_max_polylines=128, _map_num_points_polylines=21,
        _map_dim_points_polyline=7,
    )
    wrapper = modules.loader.get_features_from_db(
        builder, log_name, tokens[4], str(tmp_path), str(tmp_path), str(tmp_path),
        past_timesteps=4, future_timesteps=16, world_engine_compatible=True,
    )
    scene = next(iter(modules.converter.convert_scene_tensor_wrapper_to_scenario_description(
        wrapper, map_api, str(tmp_path), str(tmp_path), str(tmp_path),
    ).values()))
    origin = -scene["metadata"]["old_origin_in_current_coordinate"]
    baseline = modules.baseline.parse_ego_vehicle_state_trajectory(
        "unused", list(pcs.values()), np.zeros(2), sample_interval=10,
    )
    return SimpleNamespace(
        wrapper=wrapper, scene=scene, origin=origin, pcs=list(pcs.values()),
        rear_positions=np.array([[pc.ego_pose.x, pc.ego_pose.y] for pc in pcs.values()]),
        center_positions=np.array([state["position"] for state in baseline]),
        other_positions=np.array([[pc.lidar_boxes[0].x, pc.lidar_boxes[0].y]
                                  for pc in pcs.values()]),
        map_polyline=map_polyline,
        drivable_geometry=drivable_geometry,
    )


def test_features_preserve_rear_axle_and_other_agent_positions(modules, converted_scene):
    data = converted_scene
    decoded = modules.features.decode_scene_tensor(data.wrapper.scene_tensor.tensor)
    np.testing.assert_allclose(
        decoded[0, :, :2] + data.wrapper.offset, data.rear_positions, rtol=0, atol=1e-5,
    )
    np.testing.assert_allclose(
        decoded[1, :, :2] + data.wrapper.offset, data.other_positions, rtol=0, atol=1e-5,
    )


def test_export_matches_simengine_centers_and_preserves_map_origin(converted_scene):
    data = converted_scene
    tracks = data.scene["object_track"]
    np.testing.assert_allclose(
        tracks["ego"]["state"]["position"][:, :2] + data.origin,
        data.center_positions, rtol=0, atol=1e-5,
    )
    np.testing.assert_allclose(
        tracks["other-car"]["state"]["position"][:, :2] + data.origin,
        data.other_positions, rtol=0, atol=1e-5,
    )
    np.testing.assert_allclose(
        data.scene["map_features"]["road"]["polyline"] + data.origin, data.map_polyline,
    )
    assert shape(data.scene["metadata"]["drivable_area"]["geometry"]).equals(data.drivable_geometry)


def render_frame(modules, data, frame):
    state = data.scene["object_track"]["ego"]["state"]
    agent = SimpleNamespace(
        current_position=state["position"][frame, :2], current_heading=state["heading"][frame],
        vehicle=modules.parameters.get_pacifica_parameters(),
        policy=SimpleNamespace(is_current_step_valid=True),
    )
    agent.rear_vehicle = modules.vehicle.RearVehicle(agent)
    engine = SimpleNamespace(
        episode_step=frame,
        sim_time_interval=modules.engine.BaseEngine.sim_time_interval.fget(
            SimpleNamespace(current_scene=data.scene)
        ),
        managers={"agent_manager": SimpleNamespace(get_dynamic_agents={"ego": agent})},
    )
    manager = SimpleNamespace(
        engine=engine, current_scene=data.scene,
        base_timestamp=data.scene["base_timestamp"], local2global_translation_xy=data.origin,
        renderer=SimpleNamespace(render=lambda state: state),
    )
    return modules.renderer.RenderManager.render(manager)


def test_renderer_receives_original_rear_axle_positions(modules, converted_scene):
    for frame in (0, 4, 20):
        rendered = render_frame(modules, converted_scene, frame)
        np.testing.assert_allclose(
            rendered["agent_state"]["ego"][:2], converted_scene.rear_positions[frame],
            rtol=0, atol=1e-5,
        )


def test_renderer_timestamps_follow_the_source_2hz_sequence(modules, converted_scene):
    for frame in (0, 4, 20):
        rendered = render_frame(modules, converted_scene, frame)
        assert rendered["timestamp"] == converted_scene.pcs[frame].timestamp


def test_metrics_use_the_same_ego_center_for_both_target_agents(modules, converted_scene):
    data = converted_scene
    for target_token in ("ego", "other-car"):
        target, others, _ = modules.metrics.convert_scenario_data_with_agent_token(
            data.scene, target_token,
        )
        ego = target if target_token == "ego" else next(
            track for track in others if track.object_id == "ego"
        )
        np.testing.assert_allclose(
            ego.positions + data.origin, data.center_positions, rtol=0, atol=1e-5,
        )


def test_metrics_convert_explicit_rear_axle_tracks_once(modules, converted_scene):
    data = converted_scene
    track = copy.deepcopy(data.scene["object_track"]["ego"])
    track["metadata"]["coordinate_system"] = "rear_axle"
    track["state"]["position"][:, :2] = data.rear_positions - data.origin
    trajectory = modules.metrics.ScenarioDataConverter._convert_ego_trajectory(track)
    np.testing.assert_allclose(
        trajectory.positions + data.origin, data.center_positions, rtol=0, atol=1e-5,
    )
