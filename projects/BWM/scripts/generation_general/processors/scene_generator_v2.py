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
from utils.config_loader import resolve_motion_limits
from utils.motion_validation import validate_generated_motion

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

MAP_FEATURE_NAMES = ("LANE", "LANE_CONNECTOR", "STOP_LINE", "CROSSWALK")


def get_goal_point(example_traj, rg, validity, road_graph_validity,
                   map_feature_names=MAP_FEATURE_NAMES):
    """Sample a forward, direction-compatible lane goal for the 2 Hz horizon.

    This is a geometric feasibility screen. The downstream dynamics optimizer
    must still solve successfully; this screen does not prove route connectivity.
    No suitable goal returns (None, 0), so callers can skip inference.
    """
    trajectories = decode_scene_tensor(example_traj)
    attack = trajectories[1]
    if (attack.shape[0] <= 5 or not (validity[1, :5] > 0.5).all()
            or not torch.isfinite(attack[:5]).all()):
        return None, 0
    current = attack[4]
    speed = torch.linalg.vector_norm(current[4:6])
    if speed <= 0.1 or (current[6:8] <= 0).any():
        return None, 0
    horizon = (attack.shape[0] - 5) * 0.5
    current_heading = torch.atan2(current[3], current[2])

    def feasible(position, heading):
        displacement = position - current[:2]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        bearing = torch.atan2(displacement[..., 1], displacement[..., 0])

        def angle_difference(a, b):
            return torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs()

        return (
            torch.isfinite(position).all(dim=-1) & torch.isfinite(heading)
            & (distance >= speed * max(horizon - 1.0, 0.0))
            & (distance <= speed * (horizon + 1.0))
            & (angle_difference(bearing, current_heading) <= np.deg2rad(15))
            & (angle_difference(heading, current_heading) <= np.deg2rad(60))
            & (angle_difference(heading, bearing) <= np.deg2rad(60))
        )

    # Clone because unnormalize_roadgraph modifies coordinates in place.
    road = unnormalize_roadgraph(rg.clone())
    if road.shape[1] < 2:
        return None, 0
    point_valid = (road_graph_validity[..., :2] > 0.5).all(dim=-1)
    point_valid &= torch.isfinite(road[..., :2]).all(dim=-1)
    lane_point = torch.zeros_like(point_valid)
    for name in ("LANE", "LANE_CONNECTOR"):
        if name in map_feature_names:
            channel = 2 + list(map_feature_names).index(name)
            lane_point |= ((road[..., channel] > 0.5)
                           & (road_graph_validity[..., channel] > 0.5))
    point_valid &= lane_point
    xy = road[..., :2]
    segment = xy[:, 1:] - xy[:, :-1]
    segment_valid = point_valid[:, 1:] & point_valid[:, :-1]
    segment_valid &= torch.linalg.vector_norm(segment, dim=-1) > 1e-6
    # Use the next segment at each point and the previous one at the last point.
    tangent = torch.cat((segment, segment[:, -1:]), dim=1)
    tangent_valid = torch.cat((segment_valid, segment_valid[:, -1:]), dim=1)
    heading = torch.atan2(tangent[..., 1], tangent[..., 0])
    eligible = point_valid & tangent_valid & feasible(xy, heading)
    indices = torch.nonzero(eligible, as_tuple=False)
    if len(indices) == 0:
        return None, 0
    selected = indices[torch.randint(len(indices), (), device=indices.device)]
    line, point = selected.tolist()
    goal_position, goal_heading = xy[line, point], heading[line, point]
    goal_kind = 1

    # Preserve the optional ego-endpoint attack only when it passes the same
    # screen and lies near an eligible lane point with compatible direction.
    ego_goal = trajectories[0, -1]
    ego_heading = torch.atan2(ego_goal[3], ego_goal[2])
    if (validity[0, -1] > 0.5 and torch.isfinite(ego_goal).all()
            and feasible(ego_goal[:2], ego_heading)):
        lane_distance = torch.linalg.vector_norm(xy - ego_goal[:2], dim=-1)
        lane_angle = torch.atan2(torch.sin(heading - ego_heading),
                                torch.cos(heading - ego_heading)).abs()
        if ((eligible & (lane_distance <= 5.0) & (lane_angle <= np.deg2rad(60))).any()
                and torch.rand((), device=road.device) < 0.5):
            goal_position, goal_heading, goal_kind = ego_goal[:2], ego_heading, 2

    goal = current.clone()
    goal[:2] = goal_position
    goal[2:4] = torch.stack((torch.cos(goal_heading), torch.sin(goal_heading)))
    goal[4:6] = speed * goal[2:4]
    return encode_scene_tensor(goal), goal_kind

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

def create_intent_attack_with_goal_selection_mask(scene_tensor_wrapper, map_feature_names=MAP_FEATURE_NAMES):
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
    
    # Selection and ranking must use the same current frame and candidate set.
    controlled_vehicles = [
        idx for idx in filter_nearby_vehicles(scene_tensor_features, dynamic_vehicle_indices)
        if (scene_tensor_features.validity[idx, :5] > 0.5).all()
        and torch.isfinite(decoded_tensor[idx, :5]).all()
    ]
    if not controlled_vehicles:
        print("Warning: No nearby controllable vehicles with complete history")
        return {"task_mask": task_mask, "attack_agent_token": None, "scenario_valid": False}

    ego_pos = scene_tensor_features.tensor[0, 4, :2]
    controlled_vehicles.sort(key=lambda idx: torch.linalg.vector_norm(
        scene_tensor_features.tensor[idx, 4, :2] - ego_pos).item())
    candidates = controlled_vehicles[:4]
    closest_index = candidates[torch.randint(len(candidates), ()).item()]

    # Validate the goal before swapping or extending the chosen track.
    goal_point, goal_point_valid = get_goal_point(
        scene_tensor_features.tensor[[0, closest_index]].clone().float(),
        scene_tensor_features.road_graph,
        scene_tensor_features.validity[[0, closest_index]],
        scene_tensor_features.road_graph_validity,
        map_feature_names,
    )
    if goal_point_valid == 0:
        print("Warning: No direction-compatible lane goal for the selected attack vehicle")
        return {"task_mask": task_mask, "attack_agent_token": None, "scenario_valid": False}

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

    scene_tensor_features.tensor[1, -1, :] = goal_point
    scene_tensor_features.validity[1, 5:] = 1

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

def generate_new_scene_tensor_wrapper_from_wrapper_v2(scene_tensor_wrapper, model, task, motion_limits=None):
    """
    Take an existing scene_tensor_wrapper and use the task ("bp", "scene_gen", "intent_attack")
    to build the task_mask and generate a new scene_tensor_wrapper.
    
    Returns:
        tuple: (new_scene_tensor_wrapper, attack_agent_token) 
               For goal_conditional_inpainting, return the new wrapper and the attacking vehicle's token.
               For other tasks, attack_agent_token is None.
    """
    motion_limits = resolve_motion_limits(motion_limits)
    features = {"scene_tensor": scene_tensor_wrapper.scene_tensor}
    attack_agent_token = None
    
    if task == "goal_conditional_copy_with_noise":
        infos_dict = create_goal_conditional_copy_mask(scene_tensor_wrapper)
    elif task == "intent_attack_with_goal_selection":
        map_features = model.get_list_of_required_feature()[0]._map_features
        infos_dict = create_intent_attack_with_goal_selection_mask(scene_tensor_wrapper, map_features)
    else:
        raise ValueError(f"Unknown task: {task}")

    if not infos_dict['scenario_valid']:
        return scene_tensor_wrapper, {k: v for k, v in infos_dict.items() if k != "task_mask"}
    
    features["task_mask"] = infos_dict["task_mask"]

    batched_features = unsqueeze(features)
    was_training = model.training
    try:
        with torch.no_grad(), autocast(enabled=False):
            model.eval()
            predictions = model.forward_inference(batched_features)
    finally:
        model.train(was_training)

    # Check native rear-axle ego / center agent states, avoiding export offsets.
    reason = validate_generated_motion(
        decode_scene_tensor(predictions["sampled_tensor"][0]).detach().cpu().numpy(),
        features["scene_tensor"].validity.detach().cpu().numpy(),
        features["task_mask"].detach().cpu().numpy(),
        motion_limits,
    )
    if reason is not None:
        print(f"Rejected generated motion: {reason}")
        return scene_tensor_wrapper, {"scenario_valid": False,
                                     "attack_agent_token": infos_dict["attack_agent_token"],
                                     "rejection_reason": reason}

    predictions['scene_tensor'] = batched_features['scene_tensor']
    predictions['scene_tensor'].tensor = predictions['sampled_tensor']
    predictions = squeeze(predictions)
    
    # Update scene_tensor.tensor while preserving the other fields.
    new_scene_tensor_wrapper = scene_tensor_wrapper
    new_scene_tensor_wrapper.scene_tensor = predictions['scene_tensor']

    return_infos = {k: v for k, v in infos_dict.items() if k != "task_mask"}

    return new_scene_tensor_wrapper, return_infos
