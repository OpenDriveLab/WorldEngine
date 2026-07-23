import math
import argparse
import shutil
from typing import Dict, List, cast, Generator

import numpy as np
from pyquaternion import Quaternion
import cv2
from tqdm import tqdm
import os

import multiprocessing
import pickle

from shapely.geometry.linestring import LineString
from shapely.geometry.multilinestring import MultiLineString
from shapely.ops import unary_union
import geopandas as gpd

from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.database.nuplan_db_orm.nuplandb_wrapper import NuPlanDBWrapper
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.database.nuplan_db import nuplan_scenario_queries
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatuses, Transform
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, StopLineType

from os import listdir
from os.path import isfile, join
import json

EGO = 'ego'

NUPLAN_REAL_LIDAR2EGO_ROTATION = [-0.0016505558783280307, -0.00023289146777086609, 0.003725490480134295, 0.9999916710390838]
NUPLAN_REAL_LIDAR2EGO_TRANSLATION = [1.5185133218765259, 0.0, 1.6308990716934204]

def normalize_to_ego_center(vector, ego_center=(0, 0)):
    "Normalize position-related vectors to the ego_center of the first frame."
    vector = np.array(vector)
    vector -= np.asarray(ego_center)
    return vector


def parse_object_state(obj_state, ego_center):
    ret = {}
    ret["position"] = normalize_to_ego_center(
        [obj_state.center.x, obj_state.center.y], ego_center)
    ret["heading"] = obj_state.center.heading
    ret["velocity"] = normalize_to_ego_center(
        [obj_state.velocity.x, obj_state.velocity.y])
    ret["valid"] = 1
    ret["length"] = obj_state.box.length
    ret["width"] = obj_state.box.width
    ret["height"] = obj_state.box.height
    return ret


def parse_ego_vehicle_state(state, ego_center):
    ret = {}
    ret["position"] = normalize_to_ego_center([state.waypoint.x, state.waypoint.y], ego_center)
    ret["heading"] = state.waypoint.heading
    ret["velocity"] = normalize_to_ego_center([state.agent.velocity.x, state.agent.velocity.y])
    ret["angular_velocity"] = state.dynamic_car_state.angular_velocity
    ret["valid"] = 1
    ret["length"] = state.agent.box.length
    ret["width"] = state.agent.box.width
    ret["height"] = state.agent.box.height
    return ret


def compute_angular_velocity(initial_heading, final_heading, dt):
    """
    Calculate the angular velocity between two headings given in radians.

    Parameters:
    initial_heading (float): The initial heading in radians.
    final_heading (float): The final heading in radians.
    dt (float): The time interval between the two headings in seconds.

    Returns:
    float: The angular velocity in radians per second.
    """

    # Calculate the difference in headings
    delta_heading = final_heading - initial_heading

    # Adjust the delta_heading to be in the range (-π, π]
    delta_heading = (delta_heading + math.pi) % (2 * math.pi) - math.pi

    # Compute the angular velocity
    angular_vel = delta_heading / dt

    return angular_vel


def parse_ego_vehicle_state_trajectory(log_file, lidar_pcs, ego_center, sample_interval):
    egos = [lidar_pc.ego_pose for lidar_pc in lidar_pcs]

    # Then convert ego_status to carfootprint.
    ego_boxes = []
    for ego in egos:
        q = Quaternion(ego.qw, ego.qx, ego.qy, ego.qz)
        ego_boxes.append(
            EgoState.build_from_rear_axle(
                StateSE2(ego.x, ego.y, q.yaw_pitch_roll[0]),
                tire_steering_angle=0.0,
                vehicle_parameters=get_pacifica_parameters(),
                time_point=TimePoint(ego.timestamp),
                rear_axle_velocity_2d=StateVector2D(ego.vx, y=ego.vy),
                rear_axle_acceleration_2d=StateVector2D(
                    x=ego.acceleration_x, y=ego.acceleration_y),
            )
        )

    data = [
        parse_ego_vehicle_state(ego_box, ego_center)
        for ego_box in ego_boxes
    ]
    dt = sample_interval * 0.05
    for i in range(len(data) - 1):
        data[i]["angular_velocity"] = compute_angular_velocity(
            initial_heading=data[i]["heading"],
            final_heading=data[i + 1]["heading"],
            dt=dt
        )
    return data


def extract_traffic(log_file, lidar_pcs, initial_ego_center, sample_interval):
    """
    Modified from:
    https://github.com/metadriverse/scenarionet/blob/main/scenarionet/converter/nuplan/utils.py#L388

    A function to store the trajectory of each object appeared in the scene.
    All coordinates are normalizaed to the ego_center at the first frame.
    """
    log_length = len(lidar_pcs)


    all_objs = set()  # for storing the track ids.
    all_objs.add(EGO)  # key of sdc.

    tracks = {
        k: dict(
            type='UNSET',
            state=dict(
                position=np.zeros(shape=(log_length, 3)),
                heading=np.zeros(shape=(log_length, )),
                velocity=np.zeros(shape=(log_length, 2)),
                valid=np.zeros(shape=(log_length, )),
                length=np.zeros(shape=(log_length, 1)),
                width=np.zeros(shape=(log_length, 1)),
                height=np.zeros(shape=(log_length, 1))
            ),
            metadata=dict(track_length=log_length, nuplan_type=None, type=None, object_id=k, nuplan_id=k)
        )
        for k in list(all_objs)
    }

    # ego
    sdc_traj = parse_ego_vehicle_state_trajectory(
        log_file, lidar_pcs, initial_ego_center, sample_interval)
    ego_track = tracks[EGO]

    for frame_idx, obj_state in enumerate(sdc_traj):
        obj_type = 'VEHICLE'
        ego_track['type'] = obj_type
        if ego_track['metadata']["nuplan_type"] is None:
            ego_track['metadata']["nuplan_type"] = 0
            ego_track['metadata']["type"] = obj_type
        state = obj_state
        ego_track["state"]["position"][frame_idx] = [state["position"][0], state["position"][1], 0.0]
        ego_track["state"]["valid"][frame_idx] = 1
        ego_track["state"]["heading"][frame_idx] = state["heading"]
        ego_track["state"]["velocity"][frame_idx] = state["velocity"]

        ego_track["state"]["length"][frame_idx] = state["length"]
        ego_track["state"]["width"][frame_idx] = state["width"]
        ego_track["state"]["height"][frame_idx] = state["height"]

    # get velocity here
    vel = ego_track["state"]["position"][1:] - ego_track["state"]["position"][:-1]
    ego_track["state"]["velocity"][:-1] = vel[..., :2] / 0.1
    ego_track["state"]["velocity"][-1] = ego_track["state"]["velocity"][-2]

    # check
    assert EGO in tracks
    for track_id in tracks:
        assert tracks[track_id]['type'] != 'UNSET'
    return tracks



# The main method to convert nuplan data into WorldEngine required pickle file.
def create_nuplan_info(
        nuplan_db_wrapper: NuPlanDBWrapper, db_names: List[str], args, return_dict,
):

    nuplan_db_path = args.nuplan_db_path
    nuplan_map_version = args.nuplan_map_version
    nuplan_map_root = args.nuplan_map_root
    nuplan_sensor_root = args.nuplan_sensor_path

    # get all db files & assign db files for current thread.
    log_sensors = os.listdir(nuplan_sensor_root)

    # For each sequence...
    for log_db_name in tqdm(db_names):
        try:
            log_db = nuplan_db_wrapper.get_log_db(log_db_name)
            log_name = log_db.log_name
            log_token = log_db.log.token
            map_location = log_db.log.map_version
            vehicle_name = log_db.log.vehicle_name

            log_file = os.path.join(nuplan_db_path, log_db_name + ".db")

            # list (sequence) of point clouds (each frame).
            lidar_pcs = log_db.lidar_pc
            lidar_pcs = lidar_pcs[::args.sample_interval]
            log_length = len(lidar_pcs)

            # Store some meta information here
            info_dict = dict(
                id=log_name,
                name=log_name,
                dataset='nuplan',
                map=map_location,
                token=log_token,
                log_length=log_length,
                sample_rate=args.sample_interval,
                base_timestamp=lidar_pcs[0].timestamp,
                metadata=dict()
            )

            ego_pose = lidar_pcs[0].ego_pose
            q = Quaternion(ego_pose.qw, ego_pose.qx, ego_pose.qy, ego_pose.qz)
            initial_ego_state = EgoState.build_from_rear_axle(
                StateSE2(ego_pose.x, ego_pose.y, q.yaw_pitch_roll[0]),
                tire_steering_angle=0.0,
                vehicle_parameters=get_pacifica_parameters(),
                time_point=TimePoint(ego_pose.timestamp),
                rear_axle_velocity_2d=StateVector2D(ego_pose.vx, y=ego_pose.vy),
                rear_axle_acceleration_2d=StateVector2D(
                    x=ego_pose.acceleration_x, y=ego_pose.acceleration_y),
            )
            initial_center = [initial_ego_state.waypoint.x,
                            initial_ego_state.waypoint.y]
            info_dict['metadata']['old_origin_in_current_coordinate'] = -np.asarray(initial_center)


            # do object track statistics.
            info_dict.update(dict(
                object_track=extract_traffic(
                    log_file=log_file,
                    lidar_pcs=lidar_pcs,
                    initial_ego_center=initial_center,
                    sample_interval=args.sample_interval),
                sdc_id=EGO,
            ))

            position = info_dict["object_track"]["ego"]["state"]['position'][:,:2]
            heading = info_dict["object_track"]["ego"]["state"]['heading']
            lidar_pcs_token = [lidar.token for lidar in lidar_pcs]

            with open (os.path.join(args.out_dir, '{}.json'.format(log_name)), 'w') as f:
                json.dump(
                    {
                        "log_token": log_name,
                        "lidar_pcs_token": lidar_pcs_token,
                        "position": position.tolist(),
                        "heading": heading.tolist()
                    }, f)
            return_dict[log_name] = info_dict
        except Exception as e:
            pass


def parse_args():
    parser = argparse.ArgumentParser(description="Train a detector")
    parser.add_argument(
        "--thread-num", type=int, default=50, help="number of threads for multi-processing."
    )

    # directory configurations.
    parser.add_argument("--nuplan-root-path", help="the path to nuplan root path.")
    parser.add_argument("--nuplan-db-path", help="the dir saving nuplan db.")
    parser.add_argument("--nuplan-sensor-path", help="the dir to nuplan sensor data.")
    parser.add_argument("--nuplan-map-version", help="nuplan mapping dataset version.")
    parser.add_argument("--nuplan-map-root", help="path to nuplan map data.")
    parser.add_argument("--out-dir", help="output path.")

    # data configurations.
    parser.add_argument(
        "--sample-interval", type=int, default=10, help="interval of key frame samples."
    )

    # split.
    parser.add_argument(
        "--filter-instance", action="store_true", help="Ignore instances in filtered_classes."
    )
    parser.add_argument("--split", type=str, default="train", help="Train/Val/Test set.")
    parser.add_argument("--idx", type=int, default=0)

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    # Map数据集
    NUPLAN_MAP_VERSION = "nuplan-maps-v1.0"
    NUPLAN_MAPS_ROOT = f"/cpfs01/user/zhouyunsong/zhouys/Datasets/nuPlan/nuplan/maps"

    # Sensor数据集
    NUPLAN_DATA_ROOT = "/cpfs01/user/zhouyunsong/zhouys/Datasets/nuPlan/nuplan/nuplan-v1.1"
    NUPLAN_DB_PATH = f"{NUPLAN_DATA_ROOT}/splits/trainval"# trainval数据集
    # NUPLAN_SENSOR_ROOT = f"{NUPLAN_DATA_ROOT}/splits/trainval_sensor"# 包含sensor的数据集
    NUPLAN_MINI_ROOT = f"{NUPLAN_DATA_ROOT}/splits/mini"
    NUPLAN_SENSOR_ROOT = NUPLAN_DB_PATH
    SAVE_PATH = "/cpfs01/user/zhouyunsong/zhouys/Datasets/hdd/zhouyunsong/nuplan/map-info/pc_token_2_traj"

    args.nuplan_root_path = NUPLAN_DATA_ROOT
    args.nuplan_db_path = NUPLAN_SENSOR_ROOT
    args.nuplan_sensor_path = NUPLAN_SENSOR_ROOT
    args.nuplan_map_version = NUPLAN_MAP_VERSION
    args.nuplan_map_root = NUPLAN_MAPS_ROOT
    args.out_dir = SAVE_PATH
    nuplan_db_path = args.nuplan_db_path
    idx = args.idx
    
    # db_names_with_extension = [
    #     f for f in tqdm(listdir(nuplan_db_path)) if isfile(join(nuplan_db_path, f))
    # ]
    # with open (os.path.join(args.out_dir, 'db_names.json'), 'w') as f:
    #     json.dump(db_names_with_extension, f)
    print('Loading NuPlan DB...')
    db_names_with_extension = listdir(nuplan_db_path)
    db_names_with_extension.sort()
    print("Done loading NuPlan DB")
    db_names_with_extension = db_names_with_extension[(1000*idx):(1000*idx+1000)]
    db_names_with_extension = [join(nuplan_db_path, f) for f in db_names_with_extension if os.path.getsize(join(nuplan_db_path, f))/1024 > 5]
    db_names = [name.split('/')[-1][:-3] for name in db_names_with_extension]
    db_names.sort()
    print("Start creating NuPlan info: ", idx)

    nuplan_db_wrapper = NuPlanDBWrapper(
        data_root=args.nuplan_root_path,
        map_root=args.nuplan_map_root,
        db_files=db_names_with_extension,
        map_version=args.nuplan_map_version,
    )

    db_names_split = np.array_split(np.array(db_names), args.thread_num)

    # return_dict = {}
    # create_nuplan_info(nuplan_db_wrapper, db_names_split[0], args, return_dict)
    print("Staring multi processing")

    manager = multiprocessing.Manager()
    return_dict = manager.dict()
    threads = []
    for x in range(args.thread_num):
        t = multiprocessing.Process(
            target=create_nuplan_info,
            name=str(x),
            args=(nuplan_db_wrapper, db_names_split[x], args, return_dict))
        threads.append(t)
    for thr in threads:
        thr.start()
    for thr in threads:
        if thr.is_alive():
            thr.join()
    print("All threads finished")

    # pkl_file_path = f"{args.out_dir}/nuplan_mini.pkl"
    # os.makedirs(args.out_dir, exist_ok=True)
    # with open(pkl_file_path, "wb") as f:
    #     pickle.dump(dict(return_dict), f, protocol=pickle.HIGHEST_PROTOCOL)