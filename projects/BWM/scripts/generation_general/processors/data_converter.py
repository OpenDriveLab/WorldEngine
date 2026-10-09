"""
Data conversion functionality for scene tensor and scene template formats.
"""
import sys
import os
import numpy as np
import torch
import pickle
from typing import List, Dict
from dataclasses import dataclass
import os
from pyquaternion import Quaternion
from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan_extent.planning.training.preprocessing.features.scene_tensor import SceneTensor
from nuplan_extent.planning.training.preprocessing.features.scene_tensor import (
    decode_scene_tensor, 
    VEH_PARAMS, 
    EGO_WIDTH, 
    EGO_LENGTH
)
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.actor_state.state_representation import StateSE2
from utils.nuplan_utils import (
    EGO, extract_traffic, extract_traffic_light, extract_map_features, NUPLAN_REAL_LIDAR2EGO_ROTATION, NUPLAN_REAL_LIDAR2EGO_TRANSLATION,
    compute_angular_velocity, CanBus, is_vehicle_moving, extract_drivable_area
)


@dataclass
class SceneTensorWrapper:
    scene_tensor: SceneTensor
    trans: np.ndarray
    center: np.ndarray
    offset: np.ndarray
    idx2token: List[str]
    log_name: str
    scenario_token: str
    map_name: str
    lidar_pc: List[str]
    agent_type: List[str]
    actual_past_timesteps: int


def read_openscene_data_infos(openscene_dataroot, log_name, lidar_pc_tokens):
    """Read OpenScene data infos for given lidar pc tokens."""
    import pickle
    openscene_data_infos = os.path.join(openscene_dataroot, 'meta_datas', 'trainval', f"{log_name}.pkl")
    if not os.path.exists(openscene_data_infos):
        openscene_data_infos = os.path.join(openscene_dataroot, 'meta_datas', 'test', f"{log_name}.pkl")
    
    if not os.path.exists(openscene_data_infos):
        return {}  # Return empty dict if openscene data not found
    
    try:
        openscene_data_infos = pickle.load(open(openscene_data_infos, 'rb'))
        openscene_data_dict = {frame['token']: frame for frame in openscene_data_infos}
        openscene_data_dict = {token: openscene_data_dict[token] for token in lidar_pc_tokens if token in openscene_data_dict}
        return openscene_data_dict
    except Exception as e:
        print(f"Warning: Failed to load OpenScene data: {e}")
        return {}

def get_agent_default_height(agent_type):
    agent_type = agent_type.upper()
    
    if agent_type == "VEHICLE":
        return 1.5
    elif agent_type == "PEDESTRIAN":
        return 1.7
    elif agent_type == "BICYCLE":
        return 1.2
    else:
        return 1.5

def calculate_ego_in_agent_frames(info_dict):
    """Calculate ego states in each agent's coordinate frame for angle statistics
    
    Returns:
        dict: {
            agent_id: {
                'position': [[x,y], ...],     # relative position in agent frame
                'heading': [h, ...],          # relative heading
                'velocity': [[vx,vy], ...],   # relative velocity in agent frame
                'valid': [0/1, ...],         # validity flag
                'angle': [a, ...],           # angle between agent's heading and vector to ego [0, 2π]
                'angle_bin': [n0,n1,...,n11] # count of angles in each bin for valid frames
                                            # bin 0: [0, π/6), bin 1: [π/6, π/3), ..., bin 11: [11π/6, 2π)
            }
        }
    """
    ego_track = info_dict['object_track'][EGO]
    ego_in_agent_frames = {}
    
    for agent_id, agent_track in info_dict['object_track'].items():
        if agent_id == EGO:
            continue

        if agent_track['type'] != 'VEHICLE':
            continue
            
        ego_in_agent_frames[agent_id] = {
            'position': [],    # [x, y] in agent frame
            'heading': [],     # relative heading
            'velocity': [],    # relative velocity in agent frame
            'valid': [],       # validity flag
            'angle': [],       # continuous angle
            'angle_bin': [0] * 12  # initialize bin counts to zero
        }
        
        for frame_idx in range(len(ego_track['state']['position'])):
            if not (ego_track['state']['valid'][frame_idx] and agent_track['state']['valid'][frame_idx]):
                ego_in_agent_frames[agent_id]['valid'].append(0)
                ego_in_agent_frames[agent_id]['position'].append([0, 0])
                ego_in_agent_frames[agent_id]['heading'].append(0)
                ego_in_agent_frames[agent_id]['velocity'].append([0, 0])
                ego_in_agent_frames[agent_id]['angle'].append(0)
                continue
                
            # Get ego and agent states
            ego_pos = np.array(ego_track['state']['position'][frame_idx][:2])
            ego_heading = ego_track['state']['heading'][frame_idx]
            ego_vel = np.array(ego_track['state']['velocity'][frame_idx])
            
            agent_pos = np.array(agent_track['state']['position'][frame_idx][:2])
            agent_heading = agent_track['state']['heading'][frame_idx]
            agent_vel = np.array(agent_track['state']['velocity'][frame_idx])
            
            # Calculate relative position and transform to agent frame
            rel_pos = ego_pos - agent_pos
            cos_h = np.cos(-agent_heading)
            sin_h = np.sin(-agent_heading)
            rot_matrix = np.array([[cos_h, -sin_h], 
                                 [sin_h, cos_h]])
            pos_in_agent = rot_matrix @ rel_pos
            
            # Calculate angle in agent's frame
            angle = np.arctan2(pos_in_agent[1], pos_in_agent[0])
            angle = angle % (2 * np.pi)
            
            # Calculate angle bin and increment count
            angle_bin = int(angle / (np.pi / 6.))
            angle_bin = min(11, max(0, angle_bin))  # Ensure bin index is within [0, 11]
            ego_in_agent_frames[agent_id]['angle_bin'][angle_bin] += 1
            
            # Calculate other relative states
            rel_heading = ego_heading - agent_heading
            rel_vel = ego_vel - agent_vel
            vel_in_agent = rot_matrix @ rel_vel
            
            # Store results
            ego_in_agent_frames[agent_id]['valid'].append(1)
            ego_in_agent_frames[agent_id]['position'].append(pos_in_agent.tolist())
            ego_in_agent_frames[agent_id]['heading'].append(rel_heading)
            ego_in_agent_frames[agent_id]['velocity'].append(vel_in_agent.tolist())
            ego_in_agent_frames[agent_id]['angle'].append(angle)
    
    return ego_in_agent_frames

def convert_scene_tensor_wrapper_to_scene_template(scene_tensor_wrapper):
    """
    Convert scene_tensor from local coordinate system to global coordinate system,
    and construct a scene_template format dictionary with all position information in global coordinates.

    Notes:
      - Ego vehicle is the agent at idx==0 in scene_tensor, using transformed global information.
      - idx2token records all valid agents (including ego) tokens, in the same order as valid agents in scene_tensor.
      - annotations only include non-ego agents (i>=1) that have token mappings.

    Args:
        scene_tensor_wrapper: SceneTensorWrapper containing:
            - scene_tensor: SceneTensor object with:
                - tensor: np.ndarray, shape (NA, 21, 8), vehicle states across 21 frames,
                          dimensions: [x, y, cos(yaw), sin(yaw), vx, vy, length, width]
                - validity: np.ndarray, shape (NA, 21), indicates if each vehicle is valid at each frame
            - trans: 3x3 np.ndarray, homogeneous transformation matrix from local to global
            - center: Center object with heading attribute (in radians) for angle transformation
                     (Note: ego global info comes from idx==0 in scene_tensor, not from center.x,y,heading)
            - offset: np.ndarray, shape (2,), xy offset in global coordinate system
            - idx2token: List[str], tokens for all valid agents (including ego)
            - log_name: str
            - scenario_token: str  
            - map_name: str
            - lidar_pc: List[str], length 21, corresponding to 21 frame lidar_pc tokens

    Returns:
        scene_template dictionary with format:
        {
            scene_metadata: {
                log_name: ...,
                map_name: ...,
                initial_token: ...,
            },
            frames: [
                {
                    token: <lidar_pc token>,
                    ego_status: {
                        ego_pose: np.array([x, y, heading]),         # Global coordinates (ego is idx==0 agent)
                        ego_velocity: np.array([vx, vy]),              # Global coordinates
                        ego_acceleration: np.array([ax, ay]),          # Global coordinates (set to 0)
                    },
                    annotations: {
                        boxes: np.array([
                            [x, y, z, l, w, h, heading],  # Global coordinates, z, h set to 0
                            ...
                        ]),
                        velocity_3d: np.array([
                            [vx, vy, vz],  # Global coordinates, vz set to 0
                            ...
                        ]),
                        names: [ "vehicle", ... ],
                        track_tokens: [ token, ... ]
                    }
                },
                ...
            ]
        }
    """
    # Unpack fields from scene_tensor_wrapper
    st = scene_tensor_wrapper.scene_tensor  # SceneTensor object
    trans = scene_tensor_wrapper.trans        # 3x3 local -> global
    # Only use heading from center for angle transformation
    center = scene_tensor_wrapper.center      # Assumed to have center.heading
    offset = scene_tensor_wrapper.offset      # xy offset in global coordinates, shape (2,)
    idx2token = scene_tensor_wrapper.idx2token  # List[str], tokens for all valid agents (including ego)
    log_name = scene_tensor_wrapper.log_name
    scenario_token = scene_tensor_wrapper.scenario_token
    map_name = scene_tensor_wrapper.map_name
    lidar_pc = scene_tensor_wrapper.lidar_pc    # List[str], 21 frames
    agent_type = scene_tensor_wrapper.agent_type 

    # Get scene_tensor data: tensor and validity in local coordinates
    # The tensor here is normalized data, need to denormalize to get real local coordinates
    tensor = decode_scene_tensor(st.tensor)  # shape: (NA, 21, 8) - denormalized local coordinates
    validity = st.validity   # shape: (NA, 21)
    num_vehicles, num_timesteps, _ = tensor.shape
    
    # Construct valid agent token mapping
    # Record all agent indices that are valid in any frame, in same order as idx2token
    valid_indices = [i for i in range(num_vehicles) if np.any(validity[i, :] >= 0.5)]
    
    # Safety check: if valid_indices length exceeds idx2token length, create default tokens
    if len(valid_indices) > len(idx2token):
        print(f"Warning: Valid agent count ({len(valid_indices)}) exceeds token list length ({len(idx2token)})")
        print("Creating default values for missing tokens")
        # Create default tokens for each missing agent
        missing_count = len(valid_indices) - len(idx2token)
        for i in range(missing_count):
            idx2token.append(f"default_token_{i}")
        
        # Ensure agent_type list is also extended to match the number of valid_indices
        while len(agent_type) < len(valid_indices):
            agent_type.append("vehicle")  # Default type is vehicle
    
    # Build agent index to token mapping
    agent_token_mapping = {i: idx2token[k] for k, i in enumerate(valid_indices) if k < len(idx2token)}

    # Local to global coordinate transformation
    # Note: our tensor is now denormalized local coordinates
    
    # Position transformation: apply homogeneous coordinate transformation to (x, y) and add offset
    xy_local = tensor[:, :, 0:2]      # (NA, 21, 2) - local coordinates
    ones = np.ones((num_vehicles, num_timesteps, 1))
    xy_local_h = np.concatenate([xy_local, ones], axis=-1)  # (NA, 21, 3)
    xy_global_h = np.einsum('ij,ntj->nti', trans, xy_local_h)
    xy_global = xy_global_h[:, :, :2] + offset
    # Update global_tensor (x, y)
    global_tensor = tensor.copy()
    global_tensor[:, :, 0:2] = xy_global

    # Angle transformation: local yaw = arctan2(sin, cos) + center.heading
    local_yaw = np.arctan2(tensor[:, :, 3], tensor[:, :, 2])
    global_yaw = local_yaw + center.heading
    global_tensor[:, :, 2] = np.cos(global_yaw)
    global_tensor[:, :, 3] = np.sin(global_yaw)

    # Velocity transformation: rotate local velocity to global coordinates
    local_vel = tensor[:, :, 4:6]  # (NA, 21, 2)
    ch = center.heading
    rot = np.array([[np.cos(ch), -np.sin(ch)],
                    [np.sin(ch),  np.cos(ch)]])
    global_vel = np.einsum('ij,ntj->nti', rot, local_vel)
    global_tensor[:, :, 4:6] = global_vel

    # Construct scene_template
    frames_list = []
    for t in range(num_timesteps):
        # Ego information: directly use idx==0 data from scene_tensor (assume ego is always valid)
        ego_x = global_tensor[0, t, 0]
        ego_y = global_tensor[0, t, 1]
        ego_yaw = np.arctan2(global_tensor[0, t, 3], global_tensor[0, t, 2])
        ego_pose = np.array([ego_x, ego_y, ego_yaw])
        ego_velocity = global_tensor[0, t, 4:6]
        ego_acceleration = np.array([0.0, 0.0])  # Set to 0 for now

        boxes = []
        velocities = []
        names = []
        track_tokens = []
        # annotations only include non-ego agents (i>=1) that have token mappings
        for i in range(1, num_vehicles):
            if validity[i, t] < 0.5:
                continue
            if i not in agent_token_mapping:
                continue
            x = global_tensor[i, t, 0]
            y = global_tensor[i, t, 1]
            length = global_tensor[i, t, 6]
            width = global_tensor[i, t, 7]
            yaw = np.arctan2(global_tensor[i, t, 3], global_tensor[i, t, 2])
            # Construct box: [x, y, z, l, w, h, heading], z, h set to 0 for now
            box = [x, y, 0.0, length, width, 0.0, yaw]
            boxes.append(box)
            vx = global_tensor[i, t, 4]
            vy = global_tensor[i, t, 5]
            velocities.append([vx, vy, 0.0])
            names.append(agent_type[i])
            token = agent_token_mapping[i]
            track_tokens.append(token)
        
        frame_dict = dict(
            token=lidar_pc[t],
            ego_status=dict(
                ego_pose=ego_pose,         # From idx==0 global information
                ego_velocity=ego_velocity,
                ego_acceleration=ego_acceleration,
            ),
            annotations=dict(
                boxes = np.array(boxes) if boxes else np.empty((0, 7)),
                velocity_3d = np.array(velocities) if velocities else np.empty((0, 3)),
                names = names,
                track_tokens = track_tokens,
            )
        )
        frames_list.append(frame_dict)

    scene_template = dict(
        scene_metadata=dict(
            log_name=log_name,
            map_name=map_name,
            initial_token=scenario_token,
        ),
        frames=frames_list
    )

    return scene_template


def to_tensor(scene_tensor_wrapper, device=None):
    """
    将 SceneTensorWrapper 转换为 torch.Tensor 格式。
    """
    scene_tensor = scene_tensor_wrapper.scene_tensor
    tensor = scene_tensor.tensor
    validity = scene_tensor.validity
    road_graph = scene_tensor.road_graph
    road_graph_validity = scene_tensor.road_graph_validity

    # Convert to tensors and move to device if specified
    scene_tensor.tensor = torch.tensor(tensor, dtype=torch.float32)
    scene_tensor.validity = torch.tensor(validity, dtype=torch.float32)  # Changed from bool to float32
    scene_tensor.road_graph = torch.tensor(road_graph, dtype=torch.float32)
    scene_tensor.road_graph_validity = torch.tensor(road_graph_validity, dtype=torch.float32)  # Changed from bool to float32
    
    # Move to device if specified
    if device is not None:
        scene_tensor.tensor = scene_tensor.tensor.to(device)
        scene_tensor.validity = scene_tensor.validity.to(device)
        scene_tensor.road_graph = scene_tensor.road_graph.to(device)
        scene_tensor.road_graph_validity = scene_tensor.road_graph_validity.to(device)

    scene_tensor_wrapper.scene_tensor = scene_tensor
    return scene_tensor_wrapper


def to_numpy(scene_tensor_wrapper):
    """
    将 SceneTensorWrapper 转换为 numpy 格式。
    """
    scene_tensor = scene_tensor_wrapper.scene_tensor
    
    # Move tensors to CPU first if they are on GPU, then convert to numpy
    if isinstance(scene_tensor.tensor, torch.Tensor):
        tensor = scene_tensor.tensor.detach().cpu().numpy()
    else:
        tensor = scene_tensor.tensor
        
    if isinstance(scene_tensor.validity, torch.Tensor):
        validity = scene_tensor.validity.detach().cpu().numpy()
    else:
        validity = scene_tensor.validity
        
    if isinstance(scene_tensor.road_graph, torch.Tensor):
        road_graph = scene_tensor.road_graph.detach().cpu().numpy()
    else:
        road_graph = scene_tensor.road_graph
        
    if isinstance(scene_tensor.road_graph_validity, torch.Tensor):
        road_graph_validity = scene_tensor.road_graph_validity.detach().cpu().numpy()
    else:
        road_graph_validity = scene_tensor.road_graph_validity

    scene_tensor.tensor = tensor
    scene_tensor.validity = validity
    scene_tensor.road_graph = road_graph
    scene_tensor.road_graph_validity = road_graph_validity

    scene_tensor_wrapper.scene_tensor = scene_tensor
    return scene_tensor_wrapper


def dynamic_vehicle_filter(scene_tensor_wrapper: 'SceneTensorWrapper', movement_threshold: float = 3.0) -> 'SceneTensorWrapper':
    """
    Filter scene_tensor_wrapper to keep only dynamic vehicles (vehicles that move more than the threshold).
    
    Args:
        scene_tensor_wrapper: Input SceneTensorWrapper with all vehicles
        movement_threshold: Minimum cumulative displacement in meters to be considered dynamic
    
    Returns:
        SceneTensorWrapper: Filtered wrapper containing only dynamic vehicles
    """
    # Get scene tensor and validity data
    scene_tensor = scene_tensor_wrapper.scene_tensor
    validity = scene_tensor.validity
    tensor_data = scene_tensor.tensor
    
    # Index 0 is always ego vehicle - always keep it
    dynamic_indices = [0] 
    
    num_agents = tensor_data.shape[0]
    
    for i in range(1, len(scene_tensor_wrapper.agent_type)): 
        if i >= len(scene_tensor.tensor):
            break
        
        agent_type = scene_tensor_wrapper.agent_type[i].upper()
        if agent_type != 'VEHICLE':
            continue
            
        # Then check if this vehicle is dynamic
        if is_vehicle_moving(tensor_data, i, validity, movement_threshold):
            dynamic_indices.append(i)

    # If no filtering needed (all vehicles are dynamic), return original
    if len(dynamic_indices) == num_agents:
        return scene_tensor_wrapper
    
    # Directly modify the original SceneTensor
    filtered_tensor = tensor_data[dynamic_indices]
    filtered_validity = validity[dynamic_indices]
    
    # Update the original SceneTensor's data
    scene_tensor.tensor = filtered_tensor
    scene_tensor.validity = filtered_validity
    
    # Filter other arrays that correspond to agents
    filtered_idx2token = []
    filtered_agent_type = []
    
    for i, orig_idx in enumerate(dynamic_indices):
        # Handle idx2token array
        if orig_idx < len(scene_tensor_wrapper.idx2token):
            filtered_idx2token.append(scene_tensor_wrapper.idx2token[orig_idx])
        else:
            filtered_idx2token.append(f"dynamic_agent_{i}")
        
        # Handle agent_type array  
        if orig_idx < len(scene_tensor_wrapper.agent_type):
            filtered_agent_type.append(scene_tensor_wrapper.agent_type[orig_idx])
        else:
            filtered_agent_type.append("VEHICLE")
    
    scene_tensor_wrapper.idx2token = filtered_idx2token
    scene_tensor_wrapper.agent_type = filtered_agent_type
    
    return scene_tensor_wrapper
    
def convert_scene_tensor_wrapper_to_scenario_description(
    scene_tensor_wrapper, 
    map_api, 
    data_root,
    openscene_data_root,
    digitaltwin_data_root,
    keep_dynamic_vehicle_only=False
):
    """
    Convert a SceneTensorWrapper to scenario description.
    This generates ONE scenario that contains all frames, which is what WorldEngine expects.
    
    Args:
        scene_tensor_wrapper: The SceneTensorWrapper object containing original nuPlan data references
        map_api: NuPlan map API instance for extracting map features
        data_root: Path to nuPlan data root directory
        openscene_data_root: Path to OpenScene metadata
        digitaltwin_data_root: Path to WorldEngine DigitalTwin assets
        keep_dynamic_vehicle_only: Whether to keep only dynamic vehicles in the scenario
        
    Returns:
        Dictionary containing a single complete scenario description with all frames:
        {
            "{scenario_id}": {
                "id": str,                      # Scenario identifier
                "name": str,                    # Same as id
                "dataset": "bwm.nuplan",  # Dataset identifier
                "map": str,                     # Map name
                "token": str,                   # Scenario token
                "log_length": int,              # Total number of frames (13)
                "sample_rate": int,             # Sampling rate
                "base_timestamp": int,          # Base timestamp
                "sdc_id": "ego",               # Self-driving car identifier
                
                "metadata": {
                    "old_origin_in_current_coordinate": np.array([x, y]),
                    "nuplan_lidar_pc_tokens": [str, ...],  # ALL lidar tokens for all frames
                    "log_name": str,
                    "total_frames": int,
                    "openscene_data_infos_dict": dict,      # ALL frames' openscene data
                    "scenario_token": str,
                    "original_log_length": int,
                    "ego_agent_angle_stats": dict,
                    "digitaltwin_ego2globals": list,        # All ego2global matrices
                },
                
                "cameras": dict,                # Camera calibration info
                "lidar": dict,                  # LiDAR calibration info
                
                "object_track": {               # MULTI-FRAME object tracks
                    "ego": {
                        "type": "VEHICLE",
                        "state": {
                            "position": np.array([[x,y,z], ...]),     # Shape: (total_frames, 3)
                            "heading": np.array([h, ...]),            # Shape: (total_frames,)
                            "velocity": np.array([[vx,vy], ...]),     # Shape: (total_frames, 2)
                            "valid": np.array([1.0, ...]),            # Shape: (total_frames,)
                            "length": np.array([l, ...]),             # Shape: (total_frames,)
                            "width": np.array([w, ...]),              # Shape: (total_frames,)
                            "height": np.array([h, ...]),             # Shape: (total_frames,)
                        },
                        "metadata": {
                            "type": "VEHICLE",
                            "track_length": total_frames,
                            "object_id": "ego",
                            "nuplan_type": "ego"
                        }
                    },
                    # ... other agents with same multi-frame structure
                },
                
                "map_features": dict,           # Map features
                "dynamic_map_states": dict,     # Traffic light states
            }
        }
    """
    #########################################################
    # 1. Load necessary information
    #########################################################
    if keep_dynamic_vehicle_only:
        scene_tensor_wrapper = dynamic_vehicle_filter(scene_tensor_wrapper)

    scene_tensor = scene_tensor_wrapper.scene_tensor
    trans = scene_tensor_wrapper.trans 
    offset = scene_tensor_wrapper.offset
    agent_type = scene_tensor_wrapper.agent_type
    lidar_pc_tokens = scene_tensor_wrapper.lidar_pc
    map_name = scene_tensor_wrapper.map_name
    scenario_token = scene_tensor_wrapper.scenario_token
    idx2token = scene_tensor_wrapper.idx2token
    agent_type = scene_tensor_wrapper.agent_type 
    log_name = scene_tensor_wrapper.log_name
    center = scene_tensor_wrapper.center
    actual_past_timesteps = scene_tensor_wrapper.actual_past_timesteps
    original_center = [center.x, center.y]
    
    scenario_description = {}

    #########################################################
    # 2. Get basic information
    #########################################################
    scenario_id = f"{log_name}-{scenario_token}"
    scenario_description["id"] = scenario_id
    scenario_description["name"] = scenario_id
    scenario_description["dataset"] = "bwm.nuplan"
    scenario_description["map"] = map_name
    scenario_description["token"] = scenario_id
    scenario_description["log_length"] = len(lidar_pc_tokens)
    scenario_description["sample_rate"] = 2

    db = NuPlanDB(data_root=data_root, load_path=log_name)
    log_file_path = os.path.join(data_root, f"{log_name}.db")
    lidar_pc = db.lidar_pc.get(token=lidar_pc_tokens[0])
    scenario_description["base_timestamp"] = lidar_pc.timestamp
    scenario_description["sdc_id"] = EGO


    #########################################################
    # 3. Get metadata
    #########################################################
    metadata = {}

    metadata["old_origin_in_current_coordinate"] = -np.asarray(original_center)
    metadata["nuplan_lidar_pc_tokens"] = lidar_pc_tokens
    metadata["log_name"] = log_name
    metadata["total_frames"] = len(lidar_pc_tokens)
    metadata["openscene_data_infos_dict"] = read_openscene_data_infos(
        openscene_data_root,
        log_name,
        lidar_pc_tokens,
    )
    metadata["scenario_token"] = scenario_token
    metadata["original_log_length"] = len(lidar_pc_tokens)
    metadata["actual_past_timesteps"] = actual_past_timesteps
    metadata["ego_agent_angle_stats"] = {} # Will be calculated below

    if not digitaltwin_data_root:
        raise ValueError("digitaltwin_data_root is required")
    digitaltwin_data_folder = os.path.join(digitaltwin_data_root, f"{log_name}-{scenario_token}")

    with open(os.path.join(digitaltwin_data_folder, "video_scene_dict.pkl"), "rb") as f:
        digitaltwin_video_scene_dict = pickle.load(f)
    video_info = list(digitaltwin_video_scene_dict.values())[0]
    metadata["digitaltwin_ego2globals"] = [info['ego2global'] for info in video_info['frame_infos']]

    scenario_description["metadata"] = metadata

    #########################################################
    # 4. Get camera and lidar information
    #########################################################
    cams = {}
    log_cam_infos = {camera.token : camera for camera in db.log.cameras}
    for cam_info in log_cam_infos.values():
        cam_name = cam_info.channel

        # obtain calibrated camera info in digitaltwin
        digitaltwin_cam_info = video_info['frame_infos'][0]['cams'][cam_name]
        if 'colmap_param' in digitaltwin_cam_info:
            intrinsic = digitaltwin_cam_info['colmap_param']['cam_intrinsic']
            distortion = digitaltwin_cam_info['colmap_param']['distortion']
        else:
            intrinsic = digitaltwin_cam_info['cam_intrinsic']
            distortion = digitaltwin_cam_info['distortion']

        cams[cam_name] = {}
        cams[cam_name]['channel'] = cam_info.channel
        cams[cam_name]['sensor2ego_rotation'] = cam_info.quaternion.elements
        cams[cam_name]['sensor2ego_translation'] = cam_info.translation_np
        cams[cam_name]['intrinsic'] = intrinsic
        cams[cam_name]['distortion'] = distortion
        cams[cam_name]['height'] = 1080
        cams[cam_name]['width'] = 1920

    lidar_info = {
        "channel": "LIDAR_TOP",
        "sensor2ego_rotation": np.array(NUPLAN_REAL_LIDAR2EGO_ROTATION),
        "sensor2ego_translation": np.array(NUPLAN_REAL_LIDAR2EGO_TRANSLATION),
    }

    scenario_description["cameras"] = cams
    scenario_description["lidar"] = lidar_info

    #########################################################
    # 5. Get object tracks
    #########################################################
    object_tracks = {}

    # Transform object tensor to global coordinates
    object_tensor = decode_scene_tensor(scene_tensor.tensor) 
    object_validity = scene_tensor.validity 
    num_vehicles, num_timesteps, _ = object_tensor.shape
    valid_indices = [i for i in range(num_vehicles) if np.any(object_validity[i, :] >= 0.5)]
    if len(valid_indices) > len(idx2token):
        missing_count = len(valid_indices) - len(idx2token)
        for i in range(missing_count):
            idx2token.append(f"default_token_{i}")
        while len(agent_type) < len(valid_indices):
            agent_type.append("VEHICLE") 
    agent_token_mapping = {i: idx2token[k] for k, i in enumerate(valid_indices) if k < len(idx2token)}

    xy_local = object_tensor[:, :, 0:2]    
    ones = np.ones((num_vehicles, num_timesteps, 1))
    xy_local_h = np.concatenate([xy_local, ones], axis=-1)  
    xy_global_h = np.einsum('ij,ntj->nti', trans, xy_local_h)
    xy_global = xy_global_h[:, :, :2] + offset
    global_tensor = object_tensor.copy()
    global_tensor[:, :, 0:2] = xy_global
    local_yaw = np.arctan2(object_tensor[:, :, 3], object_tensor[:, :, 2])
    global_yaw = local_yaw + center.heading
    global_tensor[:, :, 2] = np.cos(global_yaw)
    global_tensor[:, :, 3] = np.sin(global_yaw)
    local_vel = object_tensor[:, :, 4:6] 
    ch = center.heading
    rot = np.array([[np.cos(ch), -np.sin(ch)],
                    [np.sin(ch),  np.cos(ch)]])
    global_vel = np.einsum('ij,ntj->nti', rot, local_vel)
    global_tensor[:, :, 4:6] = global_vel
    
    ego_vehicle_tensor = global_tensor[0]
    ego_vehicle_validity = object_validity[0]
    ego_position = ego_vehicle_tensor[:, 0:2]
    ego_heading = np.arctan2(ego_vehicle_tensor[:, 3], ego_vehicle_tensor[:, 2])
    
    # CRITICAL FIX: Convert ego position from center to rear axle for WorldEngine compatibility
    # WorldEngine expects ego position to be at rear axle center, not vehicle center
    rear_axle_to_center_dist = get_pacifica_parameters().rear_axle_to_center  # ~1.67m
    
    # Convert from center position to rear axle position
    rear_axle_offset_x = -rear_axle_to_center_dist * np.cos(ego_heading)
    rear_axle_offset_y = -rear_axle_to_center_dist * np.sin(ego_heading)
    
    ego_rear_axle_position = ego_position.copy()
    ego_rear_axle_position[:, 0] += rear_axle_offset_x
    ego_rear_axle_position[:, 1] += rear_axle_offset_y
    
    # Apply coordinate transformation (subtract original center and add z=0)
    ego_position = np.concatenate([ego_rear_axle_position - original_center, np.zeros((ego_rear_axle_position.shape[0], 1))], axis=1)
    
    ego_velocity = ego_vehicle_tensor[:, 4:6]
    ego_valid = ego_vehicle_validity
    ego_total_frames = np.sum(ego_valid > 0.5)
    assert ego_total_frames == len(lidar_pc_tokens), "Ego vehicle must valid in all frames"

    # Process ego track first (using rear axle position for WorldEngine compatibility)
    ego_track = {}
    ego_track["type"] = "VEHICLE"
    ego_track["state"] = {
        "position": ego_position,  # Now contains rear axle position
        "heading": ego_heading,
        "velocity": ego_velocity,
        "valid": ego_valid,
        "length": np.full((ego_total_frames, 1), get_pacifica_parameters().length),
        'width': np.full((ego_total_frames, 1), get_pacifica_parameters().width),
        'height': np.full((ego_total_frames, 1), get_pacifica_parameters().height)
    }
    ego_track["metadata"] = {
        "type": "VEHICLE",
        "track_length": ego_total_frames,
        "object_id": "ego",
        'nuplan_type': 'ego',
        'coordinate_system': 'rear_axle'  # Add metadata to indicate coordinate system
    }
    object_tracks["ego"] = ego_track

    for k in range(1, len(valid_indices)): 
        i = valid_indices[k] 
        agent_track = {}

        agent_track['type'] = agent_type[i].upper()

        agent_position = global_tensor[i, :, 0:2] - original_center
        agent_position = np.concatenate([agent_position, np.zeros((agent_position.shape[0], 1))], axis=1)

        agent_heading = np.arctan2(global_tensor[i, :, 3], global_tensor[i, :, 2])
        agent_velocity = global_tensor[i, :, 4:6]
        agent_valid = object_validity[i]
        agent_total_frames = np.sum(agent_valid > 0.5)
        agent_length = global_tensor[i, :, 6:7]  # Keep 2D shape (N, 1)
        agent_width = global_tensor[i, :, 7:8]   # Keep 2D shape (N, 1)
        agent_height = get_agent_default_height(agent_type[i]) * np.ones((num_timesteps, 1))


        agent_track['state'] = {
            'position': agent_position,
            'heading': agent_heading,
            'velocity': agent_velocity,
            'valid': agent_valid,
            'length': agent_length,
            'width': agent_width,
            'height': agent_height
        }
        agent_track['metadata'] = {
            'type': agent_type[i].upper(),
            'track_length': agent_total_frames,
            'object_id': idx2token[i],
            'nuplan_id': idx2token[i],
            'nuplan_type': agent_type[i]
        }

        object_tracks[idx2token[i]] = agent_track
    
    scenario_description["object_track"] = object_tracks
    #########################################################
    # 6. Get map features
    #########################################################
    map_features = extract_map_features(
        map_api=map_api,
        initial_ego_center=original_center
    )

    scenario_description["map_features"] = map_features
    # Persist complete DAC geometry separately from SimEngine's lane topology.
    metadata["drivable_area"] = extract_drivable_area(map_api, original_center)

    #########################################################
    # 7. Get dynamic map states
    #########################################################
    all_lidar_pcs = [db.lidar_pc.get(token=token) for token in lidar_pc_tokens if db.lidar_pc.get(token=token)]
    
    dynamic_map_states = extract_traffic_light(
        log_file=log_file_path,
        lidar_pcs=all_lidar_pcs,
        map_api=map_api,
        initial_ego_center=original_center,
    )
    scenario_description["dynamic_map_states"] = dynamic_map_states


    #########################################################
    # 8. fill some missing information and return scenario description
    #########################################################
    if len(object_tracks) > 1:
        ego_in_agent_frames = calculate_ego_in_agent_frames(scenario_description)
        scenario_description['metadata']['ego_agent_angle_stats'] = {
            agent_id: frames_info['angle_bin']
            for agent_id, frames_info in ego_in_agent_frames.items()
        }

    return {scenario_id: scenario_description}