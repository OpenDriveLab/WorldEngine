"""
Road block processing data loading functionality.
"""
import sys
import os
import numpy as np
from typing import List, Dict, Any
from tqdm import tqdm
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer

from utils.utils_core import NpEgoState
from nuplan_extent.planning.training.preprocessing.feature_builders.horizon_vector_feature_builder_v2 import HorizonVectorV2

from processors.feature_processor import compute_features
from processors.data_converter import SceneTensorWrapper


class MapObjectWrapper:
    """Simple wrapper to convert NuPlan map objects to expected format."""
    def __init__(self, map_object, object_type_name, offset=None):
        self.map_object = map_object
        
        # Extract coordinates from the polygon
        coords_list = []
        for coord in map_object.polygon.exterior.coords:
            x, y = coord[0], coord[1]
            # Convert to local coordinates if offset is provided
            if offset is not None:
                x = x - offset[0]
                y = y - offset[1]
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


def split_video_from_road_block(road_block, road_block_name, data_root, city, reconstruct_buffer=10, interval=1):
    """
    Split videos from nuPlan database based on a road block definition.
    
    Args:
        road_block: List or tuple of [min_x, min_y, max_x, max_y] defining the road block area
        road_block_name: Name of the road block
        data_root: Path to nuPlan data
        city: City name (e.g., 'us-ma-boston')
        reconstruct_buffer: Buffer distance (in meters) to expand trajectories
        interval: Sampling interval for frames
    
    Returns:
        log_dbs: List of NuPlanDB objects
        video_infos: List of video information dictionaries
    """
    # Get all DB files for the specified city
    db_filenames = []
    for root, dirs, files in os.walk(data_root):
        for file in files:
            if file.endswith('.db'):
                db_filenames.append(os.path.join(root, file))
    
    road_block = np.array(road_block)
    
    log_dbs = []
    video_infos = []
    
    # Process each DB file
    for db_filename in tqdm(db_filenames, desc='Splitting video from log_dbs'):
        try:
            log_db = NuPlanDB(data_root=data_root, load_path=db_filename)
            log = log_db.log
            
            # Skip if not in the target city
            if log.map_version != city:
                log_db.session.close()
                continue
            
            # Get lidar point clouds
            lidar_pcs = log.lidar_pcs
            lidar_pcs.sort(key=lambda x: x.timestamp)
            
            # Get ego trajectory
            trajectory = np.array([[lidar_pc.ego_pose.x, lidar_pc.ego_pose.y] for lidar_pc in lidar_pcs[::2*interval]])
            
            # Check if any part of trajectory is within the road block
            in_region = np.all(trajectory > road_block[:2], axis=1) & np.all(trajectory < road_block[2:], axis=1)
            
            if not in_region.any():
                log_db.session.close()
                continue
            
            # Group continuous in-region frames into separate video infos
            video_segments = []
            current_segment = []
            
            for idx, (is_in_region, lidar_pc) in enumerate(zip(in_region, lidar_pcs[::2*interval])):
                if is_in_region:
                    # Start new segment if previous frame was out of region
                    if idx > 0 and not in_region[idx - 1] and len(current_segment) > 1:
                        video_segments.append(current_segment)
                        current_segment = []
                    
                    current_segment.append(lidar_pc)
            
            # Add final segment if it contains frames
            if len(current_segment) > 1:
                video_segments.append(current_segment)
            
            # Create video info for each segment
            for segment_idx, segment in enumerate(video_segments):
                if len(segment) < 2:  # Skip segments with only one frame
                    continue
                
                video_info = {
                    'video_token': f"{road_block_name}-{len(video_infos)}",
                    'log_token': log.token,
                    'log_name': log.logfile,
                    'start_ts': segment[0].timestamp,
                    'lidar_pcs': segment,
                    'trajectory': np.array([[lidar_pc.ego_pose.x, lidar_pc.ego_pose.y] for lidar_pc in segment])
                }
                
                # Expand trajectory with buffer
                expanded_segment = expand_trajectory(
                    lidar_pcs[::2*interval], 
                    segment, 
                    reconstruct_buffer
                )
                video_info['lidar_pcs'] = expanded_segment
                
                video_infos.append(video_info)
            
            log_dbs.append(log_db)
            
        except Exception as e:
            print(f"Error processing {db_filename}: {e}")
            continue
    
    return log_dbs, video_infos


def expand_trajectory(all_lidar_pcs, segment_lidar_pcs, buffer_distance):
    """
    Expand a trajectory segment by adding frames before and after until reaching the buffer distance.
    
    Args:
        all_lidar_pcs: List of all lidar point clouds
        segment_lidar_pcs: List of lidar point clouds in the segment
        buffer_distance: Buffer distance in meters
    
    Returns:
        List of expanded lidar point clouds
    """
    if not segment_lidar_pcs:
        return []
    
    first_idx = all_lidar_pcs.index(segment_lidar_pcs[0])
    last_idx = all_lidar_pcs.index(segment_lidar_pcs[-1])
    
    # Calculate distance along trajectory
    def calc_distance(pose1, pose2):
        return np.linalg.norm(np.array([pose1.x, pose1.y]) - np.array([pose2.x, pose2.y]))
    
    # Expand backwards
    expanded_start_idx = first_idx
    cumulative_dist = 0
    for i in range(first_idx-1, -1, -1):
        dist = calc_distance(all_lidar_pcs[i].ego_pose, all_lidar_pcs[i+1].ego_pose)
        cumulative_dist += dist
        if cumulative_dist >= buffer_distance:
            expanded_start_idx = i
            break
    
    # Expand forwards
    expanded_end_idx = last_idx
    cumulative_dist = 0
    for i in range(last_idx, len(all_lidar_pcs)-1):
        dist = calc_distance(all_lidar_pcs[i].ego_pose, all_lidar_pcs[i+1].ego_pose)
        cumulative_dist += dist
        if cumulative_dist >= buffer_distance:
            expanded_end_idx = i
            break
    
    expanded_lidar_pcs = all_lidar_pcs[expanded_start_idx:expanded_end_idx+1]
    return expanded_lidar_pcs


def sort_road_block_video_infos(video_infos, road_block_name, selected_videos=None):
    """
    Sort video infos by timestamp and assign video indices.
    
    Args:
        video_infos: List of video information dictionaries
        road_block_name: Name of the road block
        selected_videos: List of indices to select specific videos
    
    Returns:
        Sorted and filtered list of video information dictionaries
    """
    # Sort video_infos by start timestamp
    video_infos = sorted(video_infos, key=lambda x: x['start_ts'])
    
    # Assign video indices
    for idx, video in enumerate(video_infos):
        video['video_idx'] = idx
        video['video_token'] = f'{road_block_name}-{idx}'
    
    # Filter by selected videos if specified
    if selected_videos:
        filtered_video_infos = []
        for idx in selected_videos:
            if isinstance(idx, int) and idx < len(video_infos):
                filtered_video_infos.append(video_infos[idx])
            elif isinstance(idx, dict) and idx.get('idx', -1) < len(video_infos):
                video_info = video_infos[idx['idx']]
                start_frame = idx.get('start_frame', 0)
                end_frame = idx.get('end_frame', -1)
                video_info['lidar_pcs'] = video_info['lidar_pcs'][start_frame:end_frame]
                filtered_video_infos.append(video_info)
        return filtered_video_infos
    
    return video_infos


def get_features_from_road_block(builder, video_info, log_db, road_block):
    """
    Extract features from a road block video info using consistent coordinate system.
    All coordinates are converted to local coordinate system relative to the first frame ego pose,
    matching the coordinate system expected by the downstream processing pipeline.
    
    Args:
        builder: Feature builder
        video_info: Video information dictionary
        log_db: NuPlanDB object
        road_block: Road block coordinates [min_x, min_y, max_x, max_y]
    
    Returns:
        SceneTensorWrapper containing the extracted features in local coordinates
    """
    # Get all lidar point clouds
    lidar_pcs = video_info['lidar_pcs']
    n_timesteps = len(lidar_pcs)
    
    # Extract agent data for each frame
    agent_data = {
        'VEHICLE': [],
        'PEDESTRIAN': [],
        'BICYCLE': []
    }
    
    # Store bidirectional mapping from track_token to ID
    token_to_id_mapping = {
        'VEHICLE': {},
        'PEDESTRIAN': {},
        'BICYCLE': {}
    }
    
    # Track token to ID mapping
    track_token_id_mapping = {
        'VEHICLE': {},
        'PEDESTRIAN': {},
        'BICYCLE': {}
    }
    
    # Get reference ego pose from first frame for consistent coordinate system
    reference_ego_pose = lidar_pcs[0].ego_pose
    reference_x = reference_ego_pose.x
    reference_y = reference_ego_pose.y
    reference_heading = reference_ego_pose.quaternion.yaw_pitch_roll[0]
    
    # Extract ego data converted to local coordinates
    ego_states = []
    for lidar_pc in lidar_pcs:
        ego_pose = lidar_pc.ego_pose
        
        # Convert ego coordinates to local frame relative to first frame
        # Transform global coordinates to local coordinates relative to reference frame
        dx = ego_pose.x - reference_x
        dy = ego_pose.y - reference_y
        
        # Rotate to align with reference heading
        cos_ref = np.cos(reference_heading)
        sin_ref = np.sin(reference_heading)
        
        ego_x_local = dx * cos_ref + dy * sin_ref
        ego_y_local = -dx * sin_ref + dy * cos_ref
        ego_heading_local = ego_pose.quaternion.yaw_pitch_roll[0] - reference_heading
        
        ego_state = [
            ego_x_local,                              # x (relative to reference frame)
            ego_y_local,                              # y (relative to reference frame)
            ego_heading_local,                        # heading (relative to reference frame)
            ego_pose.vx,                              # vx (global velocity)
            ego_pose.vy,                              # vy (global velocity)
            ego_pose.acceleration_x,                  # ax (global acceleration)
            ego_pose.acceleration_y                   # ay (global acceleration)
        ]
        ego_states.append(ego_state)
    
    # Create center object from first frame ego pose (keeping global coordinates)
    first_ego_pose = lidar_pcs[0].ego_pose
    
    ego_state_array = np.zeros(18)
    ego_state_array[0] = first_ego_pose.timestamp / 1e6  # time in seconds
    ego_state_array[1] = first_ego_pose.x  # x (global coordinates)
    ego_state_array[2] = first_ego_pose.y  # y (global coordinates)
    ego_state_array[3] = first_ego_pose.quaternion.yaw_pitch_roll[0]  # heading (global)
    ego_state_array[4] = first_ego_pose.vx  # vel_lon (global)
    ego_state_array[5] = first_ego_pose.vy  # vel_lat (global)
    ego_state_array[6] = first_ego_pose.acceleration_x  # acc_lon (global)
    ego_state_array[7] = first_ego_pose.acceleration_y  # acc_lat (global)
    ego_state_array[11] = 2.297  # width
    ego_state_array[12] = 4.049 + 1.127  # length (front + rear)
    ego_state_array[13] = 4.049  # front_length
    ego_state_array[14] = 1.127  # rear_length
    ego_state_array[15] = 4.049 - ((4.049 + 1.127) / 2)  # cog_position_from_rear_axle
    ego_state_array[16] = 3.089  # wheel_base
    ego_state_array[17] = 1.777  # height
    
    # Create center object (maintain global coordinates)
    center = ego_state_array.view(NpEgoState)
    
    # Calculate proper transformation matrices for local coordinate system
    # Following the same logic as scenario processing
    heading = center.heading
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    
    # Local to global transformation matrix
    trans = np.array([
        [cos_h, -sin_h, center.x],
        [sin_h, cos_h, center.y],
        [0, 0, 1]
    ])
    
    # Offset for converting global to local coordinates (reference point)
    offset = np.array([center.x, center.y])
    
    # Process each lidar point cloud
    for lidar_pc in lidar_pcs:
        # Add agents for this frame
        agents = lidar_pc.lidar_boxes
        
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
                
                # Convert agent coordinates from global to local coordinates
                # All coordinates relative to the reference frame (first frame ego position)
                dx = agent.x - reference_x
                dy = agent.y - reference_y
                
                # Rotate to align with reference heading
                agent_x_local = dx * cos_ref + dy * sin_ref
                agent_y_local = -dx * sin_ref + dy * cos_ref
                
                # Convert global heading to local heading
                agent_yaw_local = agent.yaw - reference_heading
                
                agent_state = [
                    track_id,                       
                    agent_x_local,              # x (local coordinates relative to reference frame)
                    agent_y_local,              # y (local coordinates relative to reference frame) 
                    agent_yaw_local,            # yaw (relative to reference heading)
                    agent.vx,                   # vx (global velocity)
                    agent.vy,                   # vy (global velocity)
                    agent.length,                    
                    agent.width,                     
                    agent.height,                   
                ]
                
                frame_agents.append(agent_state)
            
            agent_data[agent_type].append(frame_agents)
    
    # Extract map data
    map_api = get_maps_api(log_db.map_root, "nuplan-maps-v1.0", log_db.log.map_version)
    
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
    # The feature builder expects objects with coords attributes
    
    # Extract lanes (convert to local coordinates)
    if SemanticMapLayer.LANE in proximal_objects:
        for lane in proximal_objects[SemanticMapLayer.LANE]:
            map_features.append(MapObjectWrapper(lane, 'LANE', offset))
    
    # Extract lane connectors (convert to local coordinates)
    if SemanticMapLayer.LANE_CONNECTOR in proximal_objects:
        for connector in proximal_objects[SemanticMapLayer.LANE_CONNECTOR]:
            map_features.append(MapObjectWrapper(connector, 'LANE_CONNECTOR', offset))
    
    # Extract stop lines (convert to local coordinates)
    if SemanticMapLayer.STOP_LINE in proximal_objects:
        for stop_line in proximal_objects[SemanticMapLayer.STOP_LINE]:
            map_features.append(MapObjectWrapper(stop_line, 'STOP_LINE', offset))
    
    # Extract crosswalks (convert to local coordinates)
    if SemanticMapLayer.CROSSWALK in proximal_objects:
        for crosswalk in proximal_objects[SemanticMapLayer.CROSSWALK]:
            map_features.append(MapObjectWrapper(crosswalk, 'CROSSWALK', offset))
    
    # Create a list of lidar PC tokens
    lidar_pc_tokens = [pc.token for pc in lidar_pcs]
    
    # Package data in the format expected by compute_features
    ego_array = np.array(ego_states)
    
    # Convert agent data to proper format that feature_processor expects
    # feature_processor expects: n_timesteps x n_max_agents x 9
    # Each unique agent should have a consistent position across all timesteps
    
    n_timesteps = len(lidar_pcs)
    
    # First, collect all unique agent IDs for each type
    all_vehicle_ids = set()
    all_pedestrian_ids = set()
    all_bicycle_ids = set()
    
    for t in range(n_timesteps):
        for vehicle in agent_data['VEHICLE'][t]:
            all_vehicle_ids.add(vehicle[0])  # ID is first element
        for pedestrian in agent_data['PEDESTRIAN'][t]:
            all_pedestrian_ids.add(pedestrian[0])
        for bicycle in agent_data['BICYCLE'][t]:
            all_bicycle_ids.add(bicycle[0])
    
    # Convert to sorted lists for consistent ordering
    vehicle_ids = sorted(list(all_vehicle_ids))
    pedestrian_ids = sorted(list(all_pedestrian_ids))
    bicycle_ids = sorted(list(all_bicycle_ids))
    
    # Create ID to index mapping
    vehicle_id_to_idx = {agent_id: idx for idx, agent_id in enumerate(vehicle_ids)}
    pedestrian_id_to_idx = {agent_id: idx for idx, agent_id in enumerate(pedestrian_ids)}
    bicycle_id_to_idx = {agent_id: idx for idx, agent_id in enumerate(bicycle_ids)}
    
    # Create arrays with proper dimensions
    if len(vehicle_ids) > 0:
        vehicles_array = np.zeros((n_timesteps, len(vehicle_ids), 9))
        # Fill in agent data maintaining consistent positions
        for t in range(n_timesteps):
            for vehicle in agent_data['VEHICLE'][t]:
                agent_id = vehicle[0]
                idx = vehicle_id_to_idx[agent_id]
                vehicles_array[t, idx] = vehicle
    else:
        vehicles_array = np.zeros((n_timesteps, 0, 9))
    
    if len(pedestrian_ids) > 0:
        pedestrians_array = np.zeros((n_timesteps, len(pedestrian_ids), 9))
        for t in range(n_timesteps):
            for pedestrian in agent_data['PEDESTRIAN'][t]:
                agent_id = pedestrian[0]
                idx = pedestrian_id_to_idx[agent_id]
                pedestrians_array[t, idx] = pedestrian
    else:
        pedestrians_array = np.zeros((n_timesteps, 0, 9))
            
    if len(bicycle_ids) > 0:
        bicycles_array = np.zeros((n_timesteps, len(bicycle_ids), 9))
        for t in range(n_timesteps):
            for bicycle in agent_data['BICYCLE'][t]:
                agent_id = bicycle[0]
                idx = bicycle_id_to_idx[agent_id]
                bicycles_array[t, idx] = bicycle
    else:
        bicycles_array = np.zeros((n_timesteps, 0, 9))
    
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
            'map_name': log_db.log.map_version,
            'log_name': video_info['log_name'],
            'lidarpc': lidar_pc_tokens,
            'scenario_token': video_info['video_token'],
            'offset': offset,
            'center': center,
            'trans': trans,
            'map': map_features
        }
    )
    
    # Process track_token_id_mapping to ensure compatibility with scenario format
    for agent_type in ['VEHICLE', 'PEDESTRIAN', 'BICYCLE']:
        for track_token, track_id in token_to_id_mapping[agent_type].items():
            # Store both mapping forms for compatibility
            track_token_id_mapping[agent_type][str(track_id)] = track_token  # String ID to token
            track_token_id_mapping[agent_type][track_id] = track_token       # Integer ID to token
    
    return compute_features(builder, vector_data) 