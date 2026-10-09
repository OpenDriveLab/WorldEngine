"""
Direct database access data loading functionality.
"""
import sys
import os
import numpy as np
from typing import List
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from utils.utils_core import NpEgoState
from nuplan_extent.planning.training.preprocessing.feature_builders.horizon_vector_feature_builder_v2 import HorizonVectorV2

from processors.feature_processor import compute_features
from processors.data_converter import SceneTensorWrapper


class MapObjectWrapper:
    """Simple wrapper to convert NuPlan map objects to expected format."""
    def __init__(self, map_object, object_type_name, offset=None, rotation_matrix=None):
        self.map_object = map_object
        
        # Match MapVectorBuilder's training inputs: lane centerlines and area polygons.
        if object_type_name in ("LANE", "LANE_CONNECTOR"):
            source_coords = map_object.baseline_path.linestring.coords
        else:
            source_coords = map_object.polygon.exterior.coords
        coords_list = []
        for coord in source_coords:
            x, y = coord[0], coord[1]
            # Convert to relative coordinates by subtracting offset (like scenario approach)
            if offset is not None:
                x = x - offset[0]
                y = y - offset[1]
                
                # Apply rotation if rotation matrix is provided
                if rotation_matrix is not None:
                    cos_ref, sin_ref = rotation_matrix
                    x_rotated = x * cos_ref + y * sin_ref
                    y_rotated = -x * sin_ref + y * cos_ref
                    x, y = x_rotated, y_rotated
                    
            coords_list.append([x, y])  # Only x, y for 2D coords
        self.coords = np.array(coords_list)
        
        self.object_type = object_type_name
        
        # Extract speed limit
        if hasattr(map_object, 'speed_limit_mps') and map_object.speed_limit_mps is not None:
            self.speed_limit = map_object.speed_limit_mps
        elif hasattr(map_object, 'speed_limit') and map_object.speed_limit is not None:
            self.speed_limit = map_object.speed_limit
        else:
            self.speed_limit = None
        
    def __getattr__(self, name):
        # Delegate other attributes to the original map object
        return getattr(self.map_object, name)

def get_openscenes_lidarpc_tokens(openscene_dataroot: str, log_name: str) -> List[str]:
    """
    Get all lidarpc tokens from openscene data.
    """
    import pickle
    openscene_data_infos = os.path.join(openscene_dataroot, 'meta_datas', 'trainval', f"{log_name}.pkl")
    if not os.path.exists(openscene_data_infos):
        openscene_data_infos = os.path.join(openscene_dataroot, 'meta_datas', 'test', f"{log_name}.pkl")
    if not os.path.exists(openscene_data_infos):
        assert False, f"OpenScene data not found: {openscene_data_infos}"
    try:
        openscene_data = pickle.load(open(openscene_data_infos, 'rb'))
        lidar_pc_tokens = []
        for os_data in openscene_data:
            lidar_path = os_data['lidar_path']
            lidar_pc_tokens.append(lidar_path.split('/')[-1].split('.')[0])
        return lidar_pc_tokens
    except Exception as e:
        assert False, f"Failed to load OpenScene data: {e}"



def get_features_from_db(
    builder: AbstractFeatureBuilder, 
    log_name: str, 
    lidarpc_token: str,
    data_root: str,
    map_root: str,
    openscene_data_root: str,
    past_timesteps: int,
    future_timesteps: int,
    world_engine_compatible: bool = False,
) -> SceneTensorWrapper:
    """
    Extract features directly from nuplan database without using scenario.
    All coordinates are converted to local coordinate system relative to the first frame ego pose,
    matching the coordinate system expected by the downstream processing pipeline.
    
    Args:
        builder: Feature builder
        log_name: Name of the nuplan log
        lidarpc_token: Token of the lidar point cloud
        data_root: Path to nuplan data
        map_root: Path to nuplan maps
        openscene_data_root: Path to OpenScene metadata
        past_timesteps: Number of past timesteps to extract
        future_timesteps: Number of future timesteps to extract
        world_engine_compatible: Whether keep bicycle and pedestrian type since worldengine does not support bicycle and pedestrian type
    Returns:
        SceneTensorWrapper containing the extracted features in local coordinates
    """
    # Load the database
    db_file = os.path.join(data_root, f"{log_name}.db")
    if not os.path.exists(db_file):
        raise FileNotFoundError(f"Database file not found: {db_file}")
    
    db = NuPlanDB(data_root=data_root, load_path=log_name)
    maps_db = GPKGMapsDB(map_root=map_root, map_version="nuplan-maps-v1.0")
    
    openscene_lidarpc_tokens = get_openscenes_lidarpc_tokens(
        openscene_data_root,
        log_name,
    )
    
    # Get lidarpc from token
    lidarpc = db.lidar_pc.get(token=lidarpc_token)
    if lidarpc is None:
        raise ValueError(f"LidarPC with token {lidarpc_token} not found in database {log_name}")
    
    # Get map name
    map_name = db.map_name

    # Get past and future lidarpc tokens based on OpenScene token list
    # Find current token index in OpenScene lidar token list
    try:
        current_idx = openscene_lidarpc_tokens.index(lidarpc_token)
    except ValueError:
        assert False, f"LidarPC token {lidarpc_token} not found in OpenScene data for log {log_name}"

    # Calculate start and end indices for the sequence
    start_idx = max(0, current_idx - past_timesteps)
    end_idx = min(len(openscene_lidarpc_tokens), current_idx + future_timesteps + 1)
    
    if current_idx - past_timesteps < 0:
        actual_past_timesteps = current_idx
    else:
        actual_past_timesteps = past_timesteps

    # Extract tokens based on OpenScene sequence
    all_tokens = openscene_lidarpc_tokens[start_idx:end_idx]
    n_timesteps = len(all_tokens)
        
    # Extract ego and agent data for each frame
    ego_states = []
    agent_data = {
        'VEHICLE': [],
        'PEDESTRIAN': [],
        'BICYCLE': []
    }
    
    # Track token to ID mapping
    track_token_id_mapping = {
        'VEHICLE': {},
        'PEDESTRIAN': {},
        'BICYCLE': {}
    }
    
    # Store bidirectional mapping from track_token to ID
    token_to_id_mapping = {
        'VEHICLE': {},
        'PEDESTRIAN': {},
        'BICYCLE': {}
    }
    
    # Get reference ego pose from first frame for consistent coordinate system
    reference_ego_pose = db.lidar_pc.get(token=all_tokens[0]).ego_pose
    
    rear_axle_to_center_dist = get_pacifica_parameters().rear_axle_to_center
    # Convert reference position from center to rear axle
    reference_heading = reference_ego_pose.quaternion.yaw_pitch_roll[0]
    rear_axle_offset_x = -rear_axle_to_center_dist * np.cos(reference_heading)
    rear_axle_offset_y = -rear_axle_to_center_dist * np.sin(reference_heading)
    
    reference_x = reference_ego_pose.x + rear_axle_offset_x
    reference_y = reference_ego_pose.y + rear_axle_offset_y
    
    # Process each token
    for token in all_tokens:
        pc = db.lidar_pc.get(token=token)
        ego_pose = pc.ego_pose
        
        # Convert ego center position to rear axle position for WorldEngine compatibility
        ego_heading = ego_pose.quaternion.yaw_pitch_roll[0]
        ego_rear_axle_offset_x = -rear_axle_to_center_dist * np.cos(ego_heading)
        ego_rear_axle_offset_y = -rear_axle_to_center_dist * np.sin(ego_heading)
        
        ego_rear_axle_x = ego_pose.x + ego_rear_axle_offset_x
        ego_rear_axle_y = ego_pose.y + ego_rear_axle_offset_y
        
        # Keep ego coordinates in global frame, only subtract offset (like scenario approach)
        ego_state = [
            ego_rear_axle_x - reference_x,            # x (relative to reference position only)
            ego_rear_axle_y - reference_y,            # y (relative to reference position only)  
            ego_heading,                              # heading (keep global, like scenario approach)
            ego_pose.vx,                              # vx (global velocity)
            ego_pose.vy,                              # vy (global velocity)
            ego_pose.acceleration_x,                  # ax (global acceleration)
            ego_pose.acceleration_y                   # ay (global acceleration)
        ]

        ego_states.append(ego_state)
        
        # Extract agents for this frame
        agents = pc.lidar_boxes
        
        # Process each agent type
        for agent_type in ['VEHICLE', 'PEDESTRIAN', 'BICYCLE']:
            frame_agents = []
            
            for agent in agents:
                # Only process agents matching the current agent_type
                agent_category = agent.category.name.upper()
                if agent_category != agent_type:
                    continue
                
                # Assign ID to track token if not already assigned
                track_token = agent.track_token
                if track_token not in token_to_id_mapping[agent_type]:
                    track_id = len(token_to_id_mapping[agent_type]) + 1  # Start from 1
                    token_to_id_mapping[agent_type][track_token] = track_id
                
                # Get assigned ID
                track_id = token_to_id_mapping[agent_type][track_token]
                
                # Keep agent coordinates in global frame, only subtract offset (like scenario approach)
                agent_x_relative = agent.x - reference_x
                agent_y_relative = agent.y - reference_y
                agent_yaw_global = agent.yaw  # Keep global heading like scenario approach
                
                agent_state = [
                    track_id,                       
                    agent_x_relative,           # x (relative to reference position only)
                    agent_y_relative,           # y (relative to reference position only) 
                    agent_yaw_global,           # yaw (keep global, like scenario approach)
                    agent.vx,                   # vx (global velocity)
                    agent.vy,                   # vy (global velocity)
                    agent.length,                    
                    agent.width,                     
                    agent.height,                   
                ]
                
                frame_agents.append(agent_state)
            
            agent_data[agent_type].append(frame_agents)
    
    # Create center object using relative coordinates (like scenario approach)
    ego_state_array = np.zeros(18)
    ego_state_array[0] = reference_ego_pose.timestamp / 1e6  # time in seconds
    ego_state_array[1] = reference_x  # x (global coordinates, rear axle position)
    ego_state_array[2] = reference_y  # y (global coordinates, rear axle position)
    ego_state_array[3] = reference_heading  # heading (global)
    ego_state_array[4] = reference_ego_pose.vx  # vel_lon (global)
    ego_state_array[5] = reference_ego_pose.vy  # vel_lat (global)
    ego_state_array[6] = reference_ego_pose.acceleration_x  # acc_lon (global)
    ego_state_array[7] = reference_ego_pose.acceleration_y  # acc_lat (global)
    ego_state_array[11] = 2.297  # width
    ego_state_array[12] = 4.049 + 1.127  # length 
    ego_state_array[13] = 4.049  # front_length
    ego_state_array[14] = 1.127  # rear_length
    ego_state_array[15] = 1.67  # cog_position_from_rear_axle
    ego_state_array[16] = 3.089  # wheel_base
    ego_state_array[17] = 1.777  # height
    
    # Create center object (using rear axle coordinates for WorldEngine compatibility)
    center = ego_state_array.view(NpEgoState)
    
    # CRITICAL FIX: Use identity transformation to match the simplified coordinate system
    # Since we're keeping data in "global" coordinates (only translated), 
    # we need identity transformation matrix and zero heading offset
    # Identity transformation matrix (no rotation)
    trans = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0, 0, 1]
    ])
    
    # Offset is the reference position
    offset = np.array([reference_x, reference_y])
    
    # Override center.heading to 0 to avoid double angle transformation
    center_array = center.view(np.ndarray)
    center_array[3] = 0.0  
    center = center_array.view(NpEgoState)
    
    # Extract map data
    map_api = get_maps_api(map_root, "nuplan-maps-v1.0", map_name)
    
    # Get map features within radius
    radius = builder._radius
    center_point = Point2D(center.x, center.y)
    
    # Get all desired map layers
    desired_layers = []
    if 'LANE' in builder._map_features:
        desired_layers.append(SemanticMapLayer.LANE)
    if 'LANE_CONNECTOR' in builder._map_features:
        desired_layers.append(SemanticMapLayer.LANE_CONNECTOR)
    if 'STOP_LINE' in builder._map_features:
        desired_layers.append(SemanticMapLayer.STOP_LINE)
    if 'CROSSWALK' in builder._map_features:
        desired_layers.append(SemanticMapLayer.CROSSWALK)
    
    # Get all proximal map objects at once
    proximal_objects = map_api.get_proximal_map_objects(center_point, radius, desired_layers)

    map_features = []
    
    # Collect all map objects and wrap them to provide coords attribute
    # Only subtract offset like scenario approach, no rotation
    
    # Extract lanes (only subtract offset, like scenario approach)
    if SemanticMapLayer.LANE in proximal_objects:
        for lane in proximal_objects[SemanticMapLayer.LANE]:
            map_features.append(MapObjectWrapper(lane, 'LANE', offset, None))
    
    # Extract lane connectors (only subtract offset, like scenario approach)
    if SemanticMapLayer.LANE_CONNECTOR in proximal_objects:
        for connector in proximal_objects[SemanticMapLayer.LANE_CONNECTOR]:
            map_features.append(MapObjectWrapper(connector, 'LANE_CONNECTOR', offset, None))
    
    # Extract stop lines (only subtract offset, like scenario approach)
    if SemanticMapLayer.STOP_LINE in proximal_objects:
        for stop_line in proximal_objects[SemanticMapLayer.STOP_LINE]:
            map_features.append(MapObjectWrapper(stop_line, 'STOP_LINE', offset, None))
    
    # Extract crosswalks (only subtract offset, like scenario approach)
    if SemanticMapLayer.CROSSWALK in proximal_objects:
        for crosswalk in proximal_objects[SemanticMapLayer.CROSSWALK]:
            map_features.append(MapObjectWrapper(crosswalk, 'CROSSWALK', offset, None))
            
    # Package data in the format expected by compute_features
    ego_array = np.array(ego_states)
    
    # Convert agent data to proper format that feature_processor expects
    # feature_processor expects: n_timesteps x n_agents x 9
    # Each unique agent should have a consistent position across all timesteps
    
    # First, collect all unique agent IDs for each type
    all_vehicle_ids = set()
    all_pedestrian_ids = set()
    all_bicycle_ids = set()
    
    for t in range(n_timesteps):
        for vehicle in agent_data['VEHICLE'][t]:
            all_vehicle_ids.add(vehicle[0]) 
        for pedestrian in agent_data['PEDESTRIAN'][t]:
            all_pedestrian_ids.add(pedestrian[0])
        for bicycle in agent_data['BICYCLE'][t]:
            all_bicycle_ids.add(bicycle[0])
    
    # Get max agent IDs to determine array dimensions
    max_vehicle_id = max(all_vehicle_ids) if all_vehicle_ids else 0
    max_pedestrian_id = max(all_pedestrian_ids) if all_pedestrian_ids else 0
    max_bicycle_id = max(all_bicycle_ids) if all_bicycle_ids else 0
    
    # Create arrays with proper dimensions (using max ID since agent_id starts from 1)
    if max_vehicle_id > 0:
        vehicles_array = np.zeros((n_timesteps, max_vehicle_id, 9))
        for t in range(n_timesteps):
            for vehicle in agent_data['VEHICLE'][t]:
                agent_id = vehicle[0]
                idx = agent_id - 1  # Convert 1-based ID to 0-based index
                vehicles_array[t, idx] = vehicle
    else:
        vehicles_array = np.zeros((n_timesteps, 0, 9))
    
    if max_pedestrian_id > 0 and not world_engine_compatible:
        pedestrians_array = np.zeros((n_timesteps, max_pedestrian_id, 9))
        for t in range(n_timesteps):
            for pedestrian in agent_data['PEDESTRIAN'][t]:
                agent_id = pedestrian[0]
                idx = agent_id - 1  # Convert 1-based ID to 0-based index
                pedestrians_array[t, idx] = pedestrian
    else:
        pedestrians_array = np.zeros((n_timesteps, 0, 9))
            
    if max_bicycle_id > 0 and not world_engine_compatible:
        bicycles_array = np.zeros((n_timesteps, max_bicycle_id, 9))
        for t in range(n_timesteps):
            for bicycle in agent_data['BICYCLE'][t]:
                agent_id = bicycle[0]
                idx = agent_id - 1  # Convert 1-based ID to 0-based index
                bicycles_array[t, idx] = bicycle
    else:
        bicycles_array = np.zeros((n_timesteps, 0, 9))

    # Process track_token_id_mapping to ensure compatibility with scenario format
    for agent_type in ['VEHICLE', 'PEDESTRIAN', 'BICYCLE']:
        for track_token, track_id in token_to_id_mapping[agent_type].items():
            track_token_id_mapping[agent_type][str(track_id)] = track_token  # String ID to token
            track_token_id_mapping[agent_type][track_id] = track_token       # Integer ID to token

    # Create vector data in the format expected by compute_features
    vector_data = HorizonVectorV2(
        data={
            'agents': {
                'VEHICLE': vehicles_array,
                'PEDESTRIAN': pedestrians_array,
                'BICYCLE': bicycles_array
            },
            'ego': ego_array,
            'track_token_id_mapping': track_token_id_mapping,
            'map_name': map_name,
            'log_name': log_name,
            'lidarpc': all_tokens,
            'scenario_token': lidarpc_token,
            'actual_past_timesteps': actual_past_timesteps,
            'offset': offset,
            'center': center,
            'trans': trans,
            'map': map_features
        }
    )
    
    return compute_features(builder, vector_data) 