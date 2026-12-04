"""
Feature processing functionality for scene tensor computation.
"""
import sys
import numpy as np
from typing import List
from collections import Counter

from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan_extent.planning.training.preprocessing.feature_builders.horizon_vector_feature_builder_v2 import HorizonVectorV2
from nuplan_extent.planning.training.preprocessing.features.scene_tensor import (
    SceneTensor,
    N_SCENE_TENSOR_FEATURES,  
    FEATURE_MEANS,
    FEATURE_STD,
    encode_agent,
    encode_ego
)

from processors.data_converter import SceneTensorWrapper


def compute_features(builder: AbstractFeatureBuilder, vector_data: HorizonVectorV2) -> SceneTensorWrapper:
    """
    Compute scene tensor features from vector data.
    
    Args:
        builder: Feature builder instance
        vector_data: HorizonVectorV2 containing agent and map data
        
    Returns:
        SceneTensorWrapper with computed features
    """
    vehicles = vector_data.data["agents"]["VEHICLE"] # n_timesteps x n_agents x 9
    peds = vector_data.data["agents"]["PEDESTRIAN"]  
    bic = vector_data.data["agents"]["BICYCLE"]  
    ego = vector_data.data["ego"]  # t x 7 tensor
    track_token_id_mapping = vector_data.data['track_token_id_mapping']
    
    map_name = vector_data.data['map_name']
    log_name = vector_data.data['log_name']
    lidar_pc = vector_data.data['lidarpc']
    scenario_token = vector_data.data['scenario_token']
    offset = vector_data.data['offset']
    center = vector_data.data['center']
    trans = vector_data.data['trans']
    actual_past_timesteps = vector_data.data['actual_past_timesteps']

    n_timesteps = len(vehicles)

    # Get all unique track IDs
    ids_veh = np.unique(vehicles[..., 0])
    ids_ped = np.unique(peds[..., 0])
    ids_bic = np.unique(bic[..., 0])
    
    idx2token = ['ego']
    agent_type = ['vehicle']
    n_max_agents = 128
    
    # Initialize scene tensor and validity arrays
    scene_tensor = np.zeros((n_max_agents, n_timesteps, N_SCENE_TENSOR_FEATURES))
    scene_tensor_validity = np.zeros((n_max_agents, n_timesteps))

    n_agents = 0
    valid_vehicle_count = 0
    for i, id_ in enumerate(ids_veh):
        if i >= builder._num_max_agents[0]:
            break
        # only treat agent that appears in more than 5 frames as valid
        mask = vehicles[..., 0] == id_
        time_validity_ = mask.sum(axis=1).astype(bool)
        if time_validity_.sum() < 5:
            continue
        valid_vehicle_count += 1
        
        # Special handling for database_loader data format
        # vehicles data format: [id, x, y, yaw, vx, vy, length, width, height]
        agent_data = vehicles[mask]  # shape: (n_valid_timesteps, 9)
        
        # Rearrange data to match encode_agent expected format
        # encode_agent expects: [x, y, heading, vx, vy, length, width]
        encoded_agent = np.stack([
            agent_data[:, 1],  # x
            agent_data[:, 2],  # y  
            np.cos(agent_data[:, 3]),  # cos(yaw)
            np.sin(agent_data[:, 3]),  # sin(yaw)
            agent_data[:, 4],  # vx
            agent_data[:, 5],  # vy
            agent_data[:, 6],  # length
            agent_data[:, 7],  # width
        ], axis=1)
        
        if encoded_agent.shape[0] != time_validity_.sum():
            print(f"[DEBUG] encoded_agent.shape[0] != time_validity_.sum(), truncate encoded_agent")
            encoded_agent = encoded_agent[:time_validity_.sum()]
        scene_tensor[n_agents, time_validity_] = encoded_agent
        scene_tensor_validity[n_agents] = time_validity_
        
        # Add all valid vehicles to idx2token
        try:
            # Try to find token
            id_int = int(id_)
            
            # Try different key formats
            keys_to_try = [id_int, str(id_int)]
            found = False
            
            for key in keys_to_try:
                if key in track_token_id_mapping['VEHICLE']:
                    idx2token.append(track_token_id_mapping['VEHICLE'][key])
                    agent_type.append('vehicle')
                    n_agents += 1
                    found = True
                    break
        except Exception:
            pass
    
    for i, id_ in enumerate(ids_ped):
        if i >= builder._num_max_agents[1]:
            break
        # only treat agent that appears in more than 5 frames as valid
        mask = peds[..., 0] == id_
        time_validity_ = mask.sum(axis=1).astype(bool)
        if time_validity_.sum() < 5:
            continue

        # Special handling for database_loader data format  
        # peds data format: [id, x, y, yaw, vx, vy, length, width, height]
        agent_data = peds[mask]  # shape: (n_valid_timesteps, 9)
        
        # Rearrange data to match encode_agent expected format
        encoded_agent = np.stack([
            agent_data[:, 1],  # x
            agent_data[:, 2],  # y  
            np.cos(agent_data[:, 3]),  # cos(yaw)
            np.sin(agent_data[:, 3]),  # sin(yaw)
            agent_data[:, 4],  # vx
            agent_data[:, 5],  # vy
            agent_data[:, 6],  # length
            agent_data[:, 7],  # width
        ], axis=1)
        
        if encoded_agent.shape[0] != time_validity_.sum():
            encoded_agent = encoded_agent[:time_validity_.sum()]
        scene_tensor[n_agents, time_validity_] = encoded_agent
        scene_tensor_validity[n_agents] = time_validity_
        
        # Add all valid pedestrians to idx2token
        try:
            # Try to find token
            id_int = int(id_)
            
            # Try different key formats
            keys_to_try = [id_int, str(id_int)]
            found = False
            
            for key in keys_to_try:
                if key in track_token_id_mapping['PEDESTRIAN']:
                    idx2token.append(track_token_id_mapping['PEDESTRIAN'][key])
                    agent_type.append('pedestrian')
                    n_agents += 1
                    found = True
                    break
        except Exception:
            pass

    for i, id_ in enumerate(ids_bic):
        if i >= builder._num_max_agents[2]:
            break
        # only treat agent that appears in more than 5 frames as valid
        mask = bic[..., 0] == id_
        time_validity_ = mask.sum(axis=1).astype(bool)
        if time_validity_.sum() < 5:
            continue
            
        # Special handling for database_loader data format
        # bic data format: [id, x, y, yaw, vx, vy, length, width, height]
        agent_data = bic[mask]  # shape: (n_valid_timesteps, 9)
        
        # Rearrange data to match encode_agent expected format
        encoded_agent = np.stack([
            agent_data[:, 1],  # x
            agent_data[:, 2],  # y  
            np.cos(agent_data[:, 3]),  # cos(yaw)
            np.sin(agent_data[:, 3]),  # sin(yaw)
            agent_data[:, 4],  # vx
            agent_data[:, 5],  # vy
            agent_data[:, 6],  # length
            agent_data[:, 7],  # width
        ], axis=1)
        
        if encoded_agent.shape[0] != time_validity_.sum():
            encoded_agent = encoded_agent[:time_validity_.sum()]
        scene_tensor[n_agents, time_validity_] = encoded_agent
        scene_tensor_validity[n_agents] = time_validity_
        
        # Add all valid bicycles to idx2token
        try:
            # Try to find token
            id_int = int(id_)
            
            # Try different key formats
            keys_to_try = [id_int, str(id_int)]
            found = False
            
            for key in keys_to_try:
                if key in track_token_id_mapping['BICYCLE']:
                    idx2token.append(track_token_id_mapping['BICYCLE'][key])
                    agent_type.append('bicycle')
                    n_agents += 1
                    found = True
                    break
        except Exception:
            pass

    # Append the ego state
    ego_state = encode_ego(ego)

    scene_tensor = np.concatenate(
        [np.expand_dims(ego_state, 0), scene_tensor], axis=0
    )
    
    # Normalize the scene tensor
    scene_tensor = (scene_tensor - np.array(FEATURE_MEANS)) / (
        2.0 * np.array(FEATURE_STD)
    )
    scene_tensor_validity = np.concatenate(
        [np.ones((1, n_timesteps)), scene_tensor_validity], axis=0
    )

    # Encode road graph
    road_graph = np.zeros(
        shape=(
            builder._map_num_max_polylines,
            builder._map_num_points_polylines,
            builder._map_dim_points_polyline,
        ),
        dtype=np.float32,
    )
    road_graph_validity = np.zeros_like(road_graph)
    map_data = vector_data.data["map"]

    for i in range(min(builder._map_num_max_polylines, len(map_data))):
        road_graph[i], road_graph_validity[i] = builder._encode_map_object(map_data[i])

    # Apply normalization for local coordinates - now map data is also in local coordinates
    road_graph[..., :2] = (road_graph[..., :2] - np.array(FEATURE_MEANS)[:2]) / (
        2 * np.array(FEATURE_STD)[:2]
    )

    scene_tensor = SceneTensor(
        tensor=scene_tensor.astype(np.float32),
        validity=scene_tensor_validity.astype(np.float32),
        road_graph=road_graph.astype(np.float32),
        road_graph_validity=road_graph_validity.astype(np.float32),
    )

    scene_tensor_wrapper = SceneTensorWrapper(
        scene_tensor=scene_tensor,
        trans=trans,
        center=center,
        offset=offset,
        idx2token=idx2token,
        log_name=log_name,
        scenario_token=scenario_token,
        map_name=map_name,
        lidar_pc=lidar_pc,
        agent_type=agent_type,
        actual_past_timesteps=actual_past_timesteps
    )
    return scene_tensor_wrapper 