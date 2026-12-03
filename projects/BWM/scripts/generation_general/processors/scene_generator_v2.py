"""
Scene generation functionality including task masks and model inference.
"""
import sys
import copy
import torch
from torch.cuda.amp import autocast
from typing import Dict
from collections import Counter
import numpy as np

from nuplan_extent.planning.training.preprocessing.features.scene_tensor import SceneTensor, decode_scene_tensor, encode_scene_tensor, unnormalize_roadgraph
from processors.data_converter import SceneTensorWrapper
from utils.nuplan_utils import is_vehicle_moving

def unsqueeze(features: Dict):
    """
    Add batch dimension to tensors in features dictionary.
    """
    scene_tensor = features['scene_tensor']
    task_mask = features['task_mask']
    
    # Extract relevant tensors from scene_tensor
    tensor = scene_tensor.tensor
    validity = scene_tensor.validity
    road_graph = scene_tensor.road_graph
    road_graph_validity = scene_tensor.road_graph_validity

    # Use unsqueeze to add an extra dimension at position 0
    tensor = tensor.unsqueeze(0)  # Correct method is unsqueeze
    validity = validity.unsqueeze(0)
    road_graph = road_graph.unsqueeze(0)
    road_graph_validity = road_graph_validity.unsqueeze(0)
    task_mask = task_mask.unsqueeze(0)

    return {
        'task_mask': task_mask,
        'scene_tensor': SceneTensor(tensor, validity, road_graph, road_graph_validity)
    }


def squeeze(features: Dict):
    """
    Remove batch dimension from tensors in features dictionary.
    """
    scene_tensor = features['scene_tensor']
    task_mask = features['task_mask']
    
    # Extract relevant tensors from scene_tensor
    tensor = scene_tensor.tensor
    validity = scene_tensor.validity
    road_graph = scene_tensor.road_graph
    road_graph_validity = scene_tensor.road_graph_validity

    # Use squeeze to remove dimensions of size 1
    tensor = tensor.squeeze(0)  # Removes the dimension at position 0 if it's size 1
    validity = validity.squeeze(0)
    road_graph = road_graph.squeeze(0)
    road_graph_validity = road_graph_validity.squeeze(0)
    task_mask = task_mask.squeeze(0)

    # Return the modified tensors in the same structure
    return {
        'task_mask': task_mask,
        'scene_tensor': SceneTensor(tensor, validity, road_graph, road_graph_validity)
    }


def filter_nearby_vehicles(scene_tensor_features, dynamic_vehicle_indices):
    """Filter moving vehicles by distance and heading constraints."""
    ego_pos_norm = scene_tensor_features.tensor[0, 4, :2]
    ego_heading_norm = scene_tensor_features.tensor[0, 4, 2:4]
    
    ego_pos = ego_pos_norm * 2.0 * 52.0 + 0.0  
    ego_heading = torch.atan2(ego_heading_norm[1], ego_heading_norm[0])
    
    nearby_vehicles = []
    lateral_threshold = 5.0  
    longitudinal_threshold = 15.0  
    
    for vehicle_idx in dynamic_vehicle_indices:
        if (vehicle_idx >= len(scene_tensor_features.tensor) or 
            scene_tensor_features.validity[vehicle_idx, 4] <= 0.5):
            continue
        
        # Get the vehicle position.
        vehicle_pos_norm = scene_tensor_features.tensor[vehicle_idx, 4, :2]
        vehicle_pos = vehicle_pos_norm * 2.0 * 52.0 + 0.0
        
        # Compute the relative position.
        relative_pos = vehicle_pos - ego_pos
        ego_forward = torch.stack([torch.cos(ego_heading), torch.sin(ego_heading)])
        ego_right = torch.stack([torch.sin(ego_heading), -torch.cos(ego_heading)])
        
        # Compute longitudinal and lateral distances.
        longitudinal_distance = torch.dot(relative_pos, ego_forward).item()
        lateral_distance = abs(torch.dot(relative_pos, ego_right).item())
        
        # Check distance and heading constraints.
        if (lateral_distance <= lateral_threshold and abs(longitudinal_distance) <= longitudinal_threshold):
            nearby_vehicles.append(vehicle_idx)
    
    return nearby_vehicles

def get_goal_point(example_traj, rg, validity):
    example_traj = decode_scene_tensor(example_traj)
    rg = unnormalize_roadgraph(rg)[:,::2,:2]
    valid_map_lines = abs(rg).sum(dim=(1, 2)) > 0
    rg = rg[valid_map_lines].double()

    if rg.size(0) == 0:
        ego_traj, attack_traj = example_traj[0], example_traj[1]
        attack_valid_mask = validity[1, :] 
        valid_timesteps = torch.nonzero(attack_valid_mask > 0.5).squeeze(-1)
        
        if len(valid_timesteps) == 0:
            last_valid_idx = 4
        else:
            last_valid_idx = valid_timesteps[-1].item()
        
        fallback_goal = torch.tensor([
            attack_traj[last_valid_idx, 0],  
            attack_traj[last_valid_idx, 1],  
            attack_traj[last_valid_idx, 2],  
            attack_traj[last_valid_idx, 3], 
            attack_traj[last_valid_idx, 4],  
            attack_traj[last_valid_idx, 5],  
            attack_traj[last_valid_idx, 6],  
            attack_traj[last_valid_idx, 7]  
        ], dtype=torch.float32).to(example_traj.device)
        return encode_scene_tensor(fallback_goal), 0
    
    ego_traj, attack_traj = example_traj[0], example_traj[1]

    trajectory_tensor = attack_traj
    positions_tensor = rg #[num_traj, num_points, 2]

    fifth_point = trajectory_tensor[4, :2]
    yaw_cos = trajectory_tensor[4, 2]
    yaw_sin = trajectory_tensor[4, 3]

    velocity = ((trajectory_tensor[4,0]-trajectory_tensor[0,0])**2 + (trajectory_tensor[4,1]-trajectory_tensor[0,1])**2)**0.5/2
    inner_radius = torch.abs(velocity) * 7
    outer_radius = torch.abs(velocity) * 9
    angle = np.deg2rad(30)
    start_angle = torch.atan2(yaw_sin, yaw_cos) - angle / 2
    end_angle = start_angle + angle

    dx = positions_tensor[:, :, 0] - fifth_point[0]
    dy = positions_tensor[:, :, 1] - fifth_point[1]
    distances = torch.sqrt(dx**2 + dy**2)
    angles = torch.atan2(dy, dx)

    inside_sector = (angles >= start_angle) & (angles <= end_angle) & (distances >= inner_radius) & (distances <= outer_radius)
    traj_idx = inside_sector.any(dim=1)
    random_true_index = traj_idx[torch.randint(0, len(traj_idx), (1,))]

    true_indices = torch.nonzero(inside_sector)
    if true_indices.size(0) == 0:
        valid = 0
        # Find the last valid timestep of the attacking vehicle.
        attack_valid_mask = validity[1, :] 
        valid_timesteps = torch.nonzero(attack_valid_mask > 0.5).squeeze(-1)
        
        if len(valid_timesteps) == 0:
            last_valid_idx = 4
        else:
            # Use the last valid timestep.
            last_valid_idx = valid_timesteps[-1].item()
        
        # Build the fallback goal from the trajectory at the last valid timestep.
        fallback_goal = torch.tensor([
            attack_traj[last_valid_idx, 0],  
            attack_traj[last_valid_idx, 1],  
            attack_traj[last_valid_idx, 2],  
            attack_traj[last_valid_idx, 3], 
            attack_traj[last_valid_idx, 4],  
            attack_traj[last_valid_idx, 5],  
            attack_traj[last_valid_idx, 6],  
            attack_traj[last_valid_idx, 7]  
        ], dtype=torch.float32).to(example_traj.device)
        return encode_scene_tensor(fallback_goal), valid

    random_index = true_indices[torch.randint(0, true_indices.size(0), (1,))].squeeze()

    route_idx, point_idx = random_index.tolist()
    polyline = positions_tensor[route_idx]
    goal_point = polyline[point_idx]
    # Keep the sampled goal position; use a neighboring segment only for heading.
    if len(polyline) > 1:
        segment_start = min(point_idx, len(polyline) - 2)
        tangent = polyline[segment_start + 1] - polyline[segment_start]
        goal_angle = torch.atan2(tangent[1], tangent[0])
    else:
        goal_angle = torch.atan2(yaw_sin, yaw_cos)
    angle_cos, angle_sin = torch.cos(goal_angle), torch.sin(goal_angle)
    vx, vy = velocity*angle_cos, velocity*angle_sin
    dim = attack_traj[0,-2:]

    # ego_last_point
    ego_last_point = ego_traj[-1]
    dx = ego_last_point[0] - fifth_point[0]
    dy = ego_last_point[1] - fifth_point[1]
    distances = torch.sqrt(dx**2 + dy**2)
    angles = torch.atan2(dy, dx)
    is_in_sector = (angles >= start_angle) & (angles <= end_angle) & (distances >= inner_radius) & (distances <= outer_radius)
    
    if is_in_sector and torch.rand(1) < 0.5:
        goal_point = ego_last_point[:2]
        angle_cos, angle_sin = ego_last_point[2], ego_last_point[3]
        vx, vy = velocity*angle_cos, velocity*angle_sin
        valid = 2
    else:
        valid = 1
        pass
    
    goal_tensor_data = torch.tensor([goal_point[0], goal_point[1], angle_cos, angle_sin, vx, vy, dim[0], dim[1]], dtype=torch.float32, device=example_traj.device)
    goal_tensor = encode_scene_tensor(goal_tensor_data)
    return goal_tensor, valid

def create_goal_conditional_copy_mask(scene_tensor_wrapper):
    """
    Filter vehicles by motion and distance, then perturb their ground-truth goals with 1 m Gaussian noise for generation.
    """
    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    task_mask = torch.zeros_like(scene_tensor_features.tensor)
    scenario_valid = True
    device = scene_tensor_features.tensor.device
    decoded_tensor = decode_scene_tensor(scene_tensor_features.tensor)

    # 1. Find all moving vehicles.
    dynamic_vehicle_indices = []
    for i in range(1, len(scene_tensor_wrapper.agent_type)): 
        if i >= len(scene_tensor_features.tensor):
            break
        
        agent_type = scene_tensor_wrapper.agent_type[i].upper()
        if agent_type != 'VEHICLE':
            continue
            
        # Check for motion using decoded positions.
        if is_vehicle_moving(scene_tensor_features.tensor, i, scene_tensor_features.validity):
            dynamic_vehicle_indices.append(i)

    if not dynamic_vehicle_indices:
        print("Warning: No dynamic vehicles in the scene; all agents remain in log replay")
        task_mask[:, :5, :] = 1
        scenario_valid = False
        infos = {
            "task_mask": task_mask,
            "attack_agent_token": None,
            "scenario_valid": scenario_valid
        }
        return infos
        
    # Step 2: Select vehicles with a real final-frame goal. Incomplete tracks
    # remain in log replay, preserving their original states and validity.
    controlled_vehicles = [
        idx for idx in filter_nearby_vehicles(scene_tensor_features, dynamic_vehicle_indices)
        if scene_tensor_features.validity[idx, -1] > 0.5
    ]
    if not controlled_vehicles:
        print("Warning: No controllable non-ego vehicles with a valid final frame; generation failed")
        task_mask[:, :5, :] = 1
        scenario_valid = False
        infos = {
            "task_mask": task_mask,
            "attack_agent_token": None,
            "scenario_valid": scenario_valid
        }
        return infos

    # Step 3: Set the ego vehicle's goal after confirming there is a candidate.
    ego_perturbation_real = torch.randn(2, device=device) * 1.0  # Gaussian perturbation with a 1 m standard deviation.
    ego_perturbation_normalized = ego_perturbation_real / (2.0 * 52.0)
    scene_tensor_features.tensor[0, -1, :2] += ego_perturbation_normalized

    # Step 4: Set goals for the controlled vehicles.
    for vehicle_idx in controlled_vehicles:
        if vehicle_idx >= task_mask.shape[0]:
            continue
        vehicle_perturbation_real = torch.randn(2, device=device) * 1.0  # Gaussian perturbation with a 1.0 m standard deviation.
        vehicle_perturbation_normalized = vehicle_perturbation_real / (2.0 * 52.0) 
        scene_tensor_features.tensor[vehicle_idx, -1, :2] += vehicle_perturbation_normalized

    # Step 5: Set the task mask.
    # Ego vehicle: condition on the first five history frames and final goal frame, and generate the frames in between.
    task_mask[0, :5, :] = 1  # Use the first five timesteps as history.
    task_mask[0, 5:-1, :] = 0  # Explicitly mark intermediate frames for generation.
    task_mask[0, -1] = 1  # Condition on the final goal frame.
    
    # Controlled vehicles: condition on the first five history frames and final goal frame, and generate the frames in between.
    for vehicle_idx in controlled_vehicles:
        if vehicle_idx < task_mask.shape[0]:
            task_mask[vehicle_idx, :5, :] = 1  # Use the first five timesteps as history.
            task_mask[vehicle_idx, 5:-1, :] = 0  # Explicitly mark intermediate frames for generation.
            task_mask[vehicle_idx, -1] = 1  # Condition on the final goal frame.
    
    # Replay all remaining vehicles from the log.
    for i in range(1, task_mask.shape[0]):
        if i not in controlled_vehicles:
            task_mask[i, :, :] = 1

    attack_agent_tokens = [scene_tensor_wrapper.idx2token[idx] for idx in controlled_vehicles 
                          if idx < len(scene_tensor_wrapper.idx2token)]
    if len(attack_agent_tokens) == 0:
        assert False, "No controllable vehicles in the scene"
    if len(attack_agent_tokens) == 1:
        attack_agent_token = attack_agent_tokens[0]
    else:
        attack_agent_token = attack_agent_tokens

    return {
        "task_mask": task_mask,
        "attack_agent_token": attack_agent_token,
        "scenario_valid": scenario_valid,
    }

def create_intent_attack_with_goal_selection_mask(scene_tensor_wrapper):
    """
    Filter vehicles by motion and distance, then randomly select an attacker from the top-K candidates closest to the ego vehicle.
    """
    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    task_mask = torch.zeros_like(scene_tensor_features.tensor)
    scenario_valid = True
    decoded_tensor = decode_scene_tensor(scene_tensor_features.tensor)
    
    # 1. Find all moving vehicles.
    dynamic_vehicle_indices = []
    for i in range(1, len(scene_tensor_wrapper.agent_type)): 
        if i >= len(scene_tensor_features.tensor):
            break
        
        agent_type = scene_tensor_wrapper.agent_type[i].upper()
        if agent_type != 'VEHICLE':
            continue
            
        # Check for motion using decoded positions.
        if is_vehicle_moving(scene_tensor_features.tensor, i, scene_tensor_features.validity):
            dynamic_vehicle_indices.append(i)

    if not dynamic_vehicle_indices:
        print("Warning: No dynamic vehicles in the scene; all agents remain in log replay")
        task_mask[:, :5, :] = 1
        scenario_valid = False
        infos = {
            "task_mask": task_mask,
            "attack_agent_token": None,
            "scenario_valid": scenario_valid
        }
        return infos
    
    controlled_vehicles = filter_nearby_vehicles(scene_tensor_features, dynamic_vehicle_indices)
    if not controlled_vehicles:
        controlled_vehicles = []

    if len(controlled_vehicles) == 0:
        print("Warning: No controllable non-ego vehicles in the scene; generation failed")
        task_mask[:, :5, :] = 1
        scenario_valid = False
        infos = {
            "task_mask": task_mask,
            "attack_agent_token": None,
            "scenario_valid": scenario_valid
        }
        return infos

    ego_pos = scene_tensor_features.tensor[0, 0, :2]
        
    dynamic_distances = []
    for idx in dynamic_vehicle_indices:
        if scene_tensor_features.validity[idx, 0] > 0.5:
            distance = torch.norm(scene_tensor_features.tensor[idx, 0, :2] - ego_pos).item()
            dynamic_distances.append((distance, idx))

    if not dynamic_distances:
        print("Warning: No dynamic vehicles are valid at the first timestep; using the first dynamic vehicle")
        closest_index = dynamic_vehicle_indices[0]
    else:
        dynamic_distances.sort(key=lambda x: x[0])
        k = min(4, len(dynamic_distances))
        closest_dynamic_vehicles = [item[1] for item in dynamic_distances[:k]]
        
        count = torch.randint(0, len(closest_dynamic_vehicles), (1,)).item()
        closest_index = closest_dynamic_vehicles[count]
    
    attack_agent_token = scene_tensor_wrapper.idx2token[closest_index] if len(scene_tensor_wrapper.idx2token) > closest_index else None
    if closest_index != 1:
        temp_tensor = scene_tensor_features.tensor[1].clone()
        scene_tensor_features.tensor[1] = scene_tensor_features.tensor[closest_index].clone()
        scene_tensor_features.tensor[closest_index] = temp_tensor
        
        temp_valid = scene_tensor_features.validity[1].clone()
        scene_tensor_features.validity[1] = scene_tensor_features.validity[closest_index]
        scene_tensor_features.validity[closest_index] = temp_valid

        if len(scene_tensor_wrapper.idx2token) > closest_index:
            scene_tensor_wrapper.idx2token[1], scene_tensor_wrapper.idx2token[closest_index] = (
                scene_tensor_wrapper.idx2token[closest_index],
                scene_tensor_wrapper.idx2token[1],
            )
        if len(scene_tensor_wrapper.agent_type) > closest_index:
            scene_tensor_wrapper.agent_type[1], scene_tensor_wrapper.agent_type[closest_index] = (
                scene_tensor_wrapper.agent_type[closest_index],
                scene_tensor_wrapper.agent_type[1],
            )

    goal_point, goal_point_valid = get_goal_point(
        scene_tensor_features.tensor[:2, ...].clone().float(), 
        scene_tensor_features.road_graph.clone().float(), 
        scene_tensor_features.validity[:2, ...].clone().float()
    )
    scene_tensor_features.tensor[1, -1, :] = goal_point
    scene_tensor_features.validity[1, :] = 1

    task_mask[:, :5, :] = 1  
    task_mask[:2, -1] = 1   

    for i in range(2, task_mask.shape[0]):
        task_mask[i, :, :] = 1

    infos = {
        "task_mask": task_mask,
        "attack_agent_token": attack_agent_token,
        "scenario_valid": scenario_valid,
    }

    return infos

def generate_new_scene_tensor_wrapper_from_wrapper_v2(scene_tensor_wrapper, model, task):
    """
    Take an existing scene_tensor_wrapper and use the task ("bp", "scene_gen", "intent_attack")
    to build the task_mask and generate a new scene_tensor_wrapper.
    
    Returns:
        tuple: (new_scene_tensor_wrapper, attack_agent_token) 
               For goal_conditional_inpainting, return the new wrapper and the attacking vehicle's token.
               For other tasks, attack_agent_token is None.
    """
    features = {"scene_tensor": scene_tensor_wrapper.scene_tensor}
    attack_agent_token = None
    
    if task == "goal_conditional_copy_with_noise":
        infos_dict = create_goal_conditional_copy_mask(scene_tensor_wrapper)
    elif task == "intent_attack_with_goal_selection":
        infos_dict = create_intent_attack_with_goal_selection_mask(scene_tensor_wrapper)
    else:
        raise ValueError(f"Unknown task: {task}")

    if not infos_dict['scenario_valid']:
        return scene_tensor_wrapper, {k: v for k, v in infos_dict.items() if k != "task_mask"}
    
    features["task_mask"] = infos_dict["task_mask"]

    with torch.no_grad(), autocast(enabled=False):
        model.eval()
        predictions = model.forward_inference(unsqueeze(features))
        model.train()
    
    # Follow the existing task logic.
    predictions['scene_tensor'] = features['scene_tensor']
    predictions['scene_tensor'].tensor = predictions['sampled_tensor']
    predictions = squeeze(predictions)
    
    # Update scene_tensor.tensor while preserving the other fields.
    new_scene_tensor_wrapper = scene_tensor_wrapper
    new_scene_tensor_wrapper.scene_tensor = predictions['scene_tensor']

    return_infos = {k: v for k, v in infos_dict.items() if k != "task_mask"}

    return new_scene_tensor_wrapper, return_infos
