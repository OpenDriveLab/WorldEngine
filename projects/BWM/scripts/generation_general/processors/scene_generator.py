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


def create_intent_attack_mask(scene_tensor_wrapper, n_chosen_prob=0.3):
    """
    针对意图攻击任务生成 task mask，同时对 scene_tensor_wrapper 的 tensor 进行修改：
      - 找到 ego (idx==0) 到其他 agent 第一个 timestep 距离最短的 agent，
        并交换 agent 1 与该 agent 的顺序。
      - 修改交换后的 agent 1 的最后一个 timestep 的前4个特征为 ego 的对应值，
        并确保其在最后 timestep 有效。
    
    Returns:
        tuple: (task_mask, attack_agent_token) - 任务掩码和攻击车的agent token
    """
    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    task_mask = torch.zeros_like(scene_tensor_features.tensor)

    # 获取 ego 车在第一个 timestep 的位置
    ego_pos = scene_tensor_features.tensor[0, 0, :2]
    valid_mask = scene_tensor_features.validity[1:, 0]  # 取除 ego 之外的 agent

    # 计算其他 agent 在第五个 timestep 与 ego 的距离 （前4个timestep为历史，第五个才是起始帧）
    distances = torch.norm(scene_tensor_features.tensor[1:, 4, :2] - ego_pos, dim=1)
    large_val = torch.tensor(1e6, dtype=torch.float32, device=scene_tensor_features.tensor.device)
    distances = torch.where(valid_mask.bool(), distances, large_val)

    # 调试信息：打印agent_type的内容和计数
    agent_type_counter = Counter(scene_tensor_wrapper.agent_type)

    # 检查场景中是否有车辆
    vehicle_count = 0
    if 'vehicle' in agent_type_counter:
        vehicle_count = agent_type_counter['vehicle']
    
    # 如果没有车辆或者只有一辆车（可能就是ego），直接使用第一个agent
    if vehicle_count <= 1 or len(distances) == 0:
        print("警告：场景中没有足够的车辆，使用默认索引")
        closest_index = 1 if len(scene_tensor_features.tensor) > 1 else 0
    else:
        # 找到最近的 agent
        closest_index = torch.argmin(distances[:vehicle_count-1]).item() + 1

    # 保存攻击车的agent token（在交换之前）
    attack_agent_token = scene_tensor_wrapper.idx2token[closest_index] if len(scene_tensor_wrapper.idx2token) > closest_index else None

    # 交换 agent 1 和 closest_index 对应的 agent 数据（包括 tensor 和 validity）
    temp_tensor = scene_tensor_features.tensor[1].clone()
    scene_tensor_features.tensor[1] = scene_tensor_features.tensor[closest_index]
    scene_tensor_features.tensor[closest_index] = temp_tensor

    temp_valid = scene_tensor_features.validity[1].clone()
    scene_tensor_features.validity[1] = scene_tensor_features.validity[closest_index]
    scene_tensor_features.validity[closest_index] = temp_valid

    # 更新 idx2token 和 agent_type：交换位置1与closest_index对应的条目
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

    # 应用 intent attack：将 agent 1 最后一个 timestep 的前4个特征置为 ego 对应值
    scene_tensor_features.tensor[1, -1, :4] = scene_tensor_features.tensor[0, -1, :4].clone()
    scene_tensor_features.validity[1, -1] = 1

    # 设置 task mask：前5个 timestep 全部置1，最后 timestep 的前2个 agent 置1
    task_mask[:, :5, :] = 1
    task_mask[:2, -1] = 1

    infos = {
        "task_mask": task_mask,
        "attack_agent_token": attack_agent_token,
    }
    return infos

def create_intent_attack_mask_for_we(scene_tensor_wrapper, n_chosen_prob=0.3):
    """
    针对意图攻击任务生成 task mask，同时对 scene_tensor_wrapper 的 tensor 进行修改：
    注意：只针对动态vehicle进行修改，剩下都是log-replay
    逻辑：1) 先找到所有动态车辆 2) 从动态车辆中选择与ego最近的进行intent attack
    
    Returns:
        tuple: (task_mask, attack_agent_token) - 任务掩码和攻击车的agent token
    """
    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    task_mask = torch.zeros_like(scene_tensor_features.tensor)
    valid = True
    dynamic_vehicle_indices = []
    for i in range(1, len(scene_tensor_wrapper.agent_type)): 
        if i >= len(scene_tensor_features.tensor):
            break
            
        # 检查是否为vehicle类型
        agent_type = scene_tensor_wrapper.agent_type[i].upper()
        if agent_type != 'VEHICLE':
            continue
            
        # 检查是否为动态车辆
        if is_vehicle_moving(scene_tensor_features.tensor, i, scene_tensor_features.validity):
            dynamic_vehicle_indices.append(i)

    if not dynamic_vehicle_indices:
        print("警告：场景中没有动态车辆，所有agent保持log-replay，退化为bp")
        # 只设置前5个 timestep 为1，用于历史数据
        task_mask[:, :5, :] = 1
        infos = {
            "task_mask": task_mask,
            "attack_agent_token": None,
            "dynamic_vehicle_valid": False
        }
        return infos

    ego_pos = scene_tensor_features.tensor[0, 4, :2]  # 使用第5个timestep
    
    best_dynamic_vehicle = None
    min_distance = float('inf')
    
    for idx in dynamic_vehicle_indices:
        if scene_tensor_features.validity[idx, 4] > 0.5:
            distance = torch.norm(scene_tensor_features.tensor[idx, 4, :2] - ego_pos).item()
            if distance < min_distance:
                min_distance = distance
                best_dynamic_vehicle = idx
    
    if best_dynamic_vehicle is None:
        print("警告：没有在第5个timestep有效的动态车辆，使用第一个动态车辆")
        best_dynamic_vehicle = dynamic_vehicle_indices[0]
        valid = False
    
    # 保存攻击车的agent token（在交换之前）
    attack_agent_token = scene_tensor_wrapper.idx2token[best_dynamic_vehicle] if len(scene_tensor_wrapper.idx2token) > best_dynamic_vehicle else None

    if best_dynamic_vehicle != 1:
        temp_tensor = scene_tensor_features.tensor[1].clone()
        scene_tensor_features.tensor[1] = scene_tensor_features.tensor[best_dynamic_vehicle]
        scene_tensor_features.tensor[best_dynamic_vehicle] = temp_tensor

        temp_valid = scene_tensor_features.validity[1].clone()
        scene_tensor_features.validity[1] = scene_tensor_features.validity[best_dynamic_vehicle]
        scene_tensor_features.validity[best_dynamic_vehicle] = temp_valid

        if len(scene_tensor_wrapper.idx2token) > best_dynamic_vehicle:
            scene_tensor_wrapper.idx2token[1], scene_tensor_wrapper.idx2token[best_dynamic_vehicle] = (
                scene_tensor_wrapper.idx2token[best_dynamic_vehicle],
                scene_tensor_wrapper.idx2token[1],
            )
        if len(scene_tensor_wrapper.agent_type) > best_dynamic_vehicle:
            scene_tensor_wrapper.agent_type[1], scene_tensor_wrapper.agent_type[best_dynamic_vehicle] = (
                scene_tensor_wrapper.agent_type[best_dynamic_vehicle],
                scene_tensor_wrapper.agent_type[1],
            )

    scene_tensor_features.tensor[1, -1, :4] = scene_tensor_features.tensor[0, -1, :4].clone()
    scene_tensor_features.validity[1, -1] = 1


    task_mask[:, :5, :] = 1
    task_mask[:2, -1] = 1

    for i in range(2, task_mask.shape[0]):
        task_mask[i, :, :] = 1

    infos = {
        "task_mask": task_mask,
        "attack_agent_token": attack_agent_token,
        "dynamic_vehicle_valid": valid
    }
    return infos


def create_intent_attack_mask_with_goal_selection(
    scene_tensor_wrapper, n_chosen_prob: int = 0.3
):  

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
            # 找到攻击车最后一个有效的时间步
            attack_valid_mask = validity[1, :] 
            valid_timesteps = torch.nonzero(attack_valid_mask > 0.5).squeeze(-1)
            
            if len(valid_timesteps) == 0:
                last_valid_idx = 4
            else:
                # 使用最后一个有效时间步
                last_valid_idx = valid_timesteps[-1].item()
            
            # 使用最后有效时刻的轨迹数据构建fallback目标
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

        goal_point = positions_tensor[random_index[0], min(random_index[1]-1, 0)]
        next_point = positions_tensor[random_index[0], min(random_index[1]-1, 0)+1]
        goal_angle = torch.atan2(next_point[1]-goal_point[1], next_point[0]-goal_point[0])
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

    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    task_mask = torch.zeros_like(scene_tensor_features.tensor)
    
    dynamic_vehicle_indices = []
    dynamic_vehicle_valid = True
    for i in range(1, len(scene_tensor_wrapper.agent_type)): 
        if i >= len(scene_tensor_features.tensor):
            break
            
        agent_type = scene_tensor_wrapper.agent_type[i].upper()
        if agent_type != 'VEHICLE':
            continue
            
        if is_vehicle_moving(scene_tensor_features.tensor, i, scene_tensor_features.validity):
            dynamic_vehicle_indices.append(i)

    if not dynamic_vehicle_indices:
        print("警告：场景中没有动态车辆，攻击失败")
        # 如果没有动态车辆，回退到原来的选择逻辑
        valid_mask = scene_tensor_features.validity
        ego_pos = scene_tensor_features.tensor[0, 0, :2]
        distances = torch.norm(scene_tensor_features.tensor[1:, 0, :2] - ego_pos, dim=1)
        large_val = torch.tensor(1e6, device=distances.device)
        distances = torch.where(valid_mask[1:, 0].bool(), distances, large_val)
        values, indices = torch.topk(distances, k=min(4, len(distances)), largest=False)
        
        count = min(torch.randint(0, len(indices), (1,)).item(), max(len(indices)-1, 0))
        closest_index = indices[count] + 1
        dynamic_vehicle_valid = False
    else:
        ego_pos = scene_tensor_features.tensor[0, 0, :2]
        
        dynamic_distances = []
        for idx in dynamic_vehicle_indices:
            if scene_tensor_features.validity[idx, 0] > 0.5:
                distance = torch.norm(scene_tensor_features.tensor[idx, 0, :2] - ego_pos).item()
                dynamic_distances.append((distance, idx))
        
        if not dynamic_distances:
            print("警告：没有在第1个timestep有效的动态车辆，使用第一个动态车辆")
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

    task_mask[:, :5, :] = 1  # set the first 5 timesteps to be conditioned on
    task_mask[:2, -1] = 1   # set the goal point of the ego car and attack car

    infos = {
        "task_mask": task_mask,
        "attack_agent_token": attack_agent_token,
        "dynamic_vehicle_valid": dynamic_vehicle_valid,
        "goal_point_valid": goal_point_valid
    }
    return infos

def create_goal_conditional_inpainting_mask_for_we(scene_tensor_wrapper, n_chosen_prob=0.3):
    """
    针对goal conditional inpainting任务生成 task mask，同时对 scene_tensor_wrapper 的 tensor 进行修改：
    选择一辆攻击车，并为自车和攻击车sample goal points，并设置task mask
    注意：只针对动态vehicle进行修改，剩下都是log-replay
    逻辑：1) 先找到所有动态车辆 2) 从动态车辆中选择与ego最近的进行攻击 3) 为ego和攻击车设定终点
    
    Returns:
        tuple: (task_mask, attack_agent_token) - 任务掩码和攻击车的agent token
    """
    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    task_mask = torch.zeros_like(scene_tensor_features.tensor)
    valid = True
    decoded_tensor = decode_scene_tensor(scene_tensor_features.tensor)

    # 1. 找到所有动态车辆
    dynamic_vehicle_indices = []
    for i in range(1, len(scene_tensor_wrapper.agent_type)): 
        if i >= len(scene_tensor_features.tensor):
            break
        
        agent_type = scene_tensor_wrapper.agent_type[i].upper()
        if agent_type != 'VEHICLE':
            continue
            
        # 在decode后的数据上判断是否运动
        if is_vehicle_moving(scene_tensor_features.tensor, i, scene_tensor_features.validity):
            dynamic_vehicle_indices.append(i)

    if not dynamic_vehicle_indices:
        print("警告：场景中没有动态车辆，所有agent保持log-replay")
        task_mask[:, :5, :] = 1
        valid = False
        infos = {
            "task_mask": task_mask,
            "attack_agent_token": None,
            "dynamic_vehicle_valid": valid
        }
        return infos
        
    # 2. 选择与ego最近的动态车辆作为攻击车（在真实坐标空间中计算距离）
    ego_pos = decoded_tensor[0, 4, :2] 
    
    best_dynamic_vehicle = None
    min_distance = float('inf')
    
    for idx in dynamic_vehicle_indices:
        if scene_tensor_features.validity[idx, 4] > 0.5:
            distance = torch.norm(decoded_tensor[idx, 4, :2] - ego_pos).item()
            if distance < min_distance:
                min_distance = distance
                best_dynamic_vehicle = idx
    
    if best_dynamic_vehicle is None:
        print("警告：没有在第5个timestep有效的动态车辆，使用第一个动态车辆")
        best_dynamic_vehicle = dynamic_vehicle_indices[0]

    # 保存攻击车的agent token（在交换之前）
    attack_agent_token = scene_tensor_wrapper.idx2token[best_dynamic_vehicle] if len(scene_tensor_wrapper.idx2token) > best_dynamic_vehicle else None

    # 3. 将选中的攻击车移动到index=1的位置（如果不在的话）
    if best_dynamic_vehicle != 1:
        # 交换decoded_tensor数据
        temp_tensor = decoded_tensor[1].clone()
        decoded_tensor[1] = decoded_tensor[best_dynamic_vehicle]
        decoded_tensor[best_dynamic_vehicle] = temp_tensor

        # 交换validity
        temp_valid = scene_tensor_features.validity[1].clone()
        scene_tensor_features.validity[1] = scene_tensor_features.validity[best_dynamic_vehicle]
        scene_tensor_features.validity[best_dynamic_vehicle] = temp_valid

        # 交换metadata
        if len(scene_tensor_wrapper.idx2token) > best_dynamic_vehicle:
            scene_tensor_wrapper.idx2token[1], scene_tensor_wrapper.idx2token[best_dynamic_vehicle] = (
                scene_tensor_wrapper.idx2token[best_dynamic_vehicle],
                scene_tensor_wrapper.idx2token[1],
            )
        if len(scene_tensor_wrapper.agent_type) > best_dynamic_vehicle:
            scene_tensor_wrapper.agent_type[1], scene_tensor_wrapper.agent_type[best_dynamic_vehicle] = (
                scene_tensor_wrapper.agent_type[best_dynamic_vehicle],
                scene_tensor_wrapper.agent_type[1],
            )

    # 4. 为ego设定终点：以最后一帧位置为中心，半径1m内随机采样（在真实坐标空间）
    ego_final_pos = decoded_tensor[0, -1, :2].clone()  # ego最后一帧位置（真实坐标）
    device = ego_final_pos.device  # 获取设备信息
    
    angle = torch.rand(1, device=device) * 2 * np.pi  # 随机角度
    radius = torch.rand(1, device=device) * 1.0  # 随机半径，最大1m（真实距离）
    
    ego_goal_offset = torch.stack([
        radius * torch.cos(angle),
        radius * torch.sin(angle)
    ]).squeeze()
    
    ego_goal = ego_final_pos + ego_goal_offset
    
    # 在decoded空间中设置ego的终点
    decoded_tensor[0, -1, :2] = ego_goal
    scene_tensor_features.validity[0, -1] = 1
    
    # 5. 为攻击车设定终点（在真实坐标空间）
    attack_car_final_pos = decoded_tensor[1, -1, :2].clone()  # 攻击车最后一帧位置（真实坐标）
    
    # 计算ego和攻击车的中点作为攻击车目标采样的圆心
    ego_attack_midpoint = (ego_final_pos + attack_car_final_pos) / 2
    
    attack_angle = torch.rand(1, device=device) * 2 * np.pi
    attack_radius = torch.rand(1, device=device) * 0.8  # 0.8m半径（真实距离）
    
    attack_goal_offset = torch.stack([
        attack_radius * torch.cos(attack_angle),
        attack_radius * torch.sin(attack_angle)
    ]).squeeze()
    
    attack_goal = ego_attack_midpoint + attack_goal_offset
    
    # 在decoded空间中设置攻击车的终点
    decoded_tensor[1, -1, :2] = attack_goal
    scene_tensor_features.validity[1, -1] = 1
    
    # 6. 将修改后的数据encode回归一化空间
    scene_tensor_features.tensor = encode_scene_tensor(decoded_tensor)

    # 7. 设置task mask
    # 前5个timestep为历史数据，设为1保持不变
    task_mask[:, :5, :] = 1
    
    # 最后一帧是目标条件，设为1保持不变  
    task_mask[0, -1] = 1  # ego最后一帧保持目标位置
    task_mask[1, -1] = 1  # 攻击车最后一帧保持目标位置
    
    # 其他车辆：完全log-replay
    for i in range(1, task_mask.shape[0]):
        if i not in controlled_vehicles:
            task_mask[i, :, :] = 1
            
    infos = {
        "task_mask": task_mask,
        "attack_agent_token": attack_agent_token,
        "dynamic_vehicle_valid": valid
    }
    return infos


def create_scenario_copy_mask_for_we(scene_tensor_wrapper, n_chosen_prob=0.3, choose_nearby_vehicle=False):
    """
    为自车和其余动态车sample goal points，并设置task mask
    注意：只针对动态vehicle进行修改，剩下都是log-replay
    逻辑：1) 先找到所有动态车辆 2) 可选是否只选择同向近距离车作为攻击车 3) 为ego和动态车辆设定终点
    """
    def _filter_nearby_vehicles(scene_tensor_features, dynamic_vehicle_indices):
        """筛选同向且距离满足条件的动态车辆"""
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
            
            # 获取车辆位置和航向
            vehicle_pos_norm = scene_tensor_features.tensor[vehicle_idx, 4, :2]
            vehicle_heading_norm = scene_tensor_features.tensor[vehicle_idx, 4, 2:4]
            
            vehicle_pos = vehicle_pos_norm * 2.0 * 52.0 + 0.0
            vehicle_heading = torch.atan2(vehicle_heading_norm[1], vehicle_heading_norm[0])
            
            # 计算相对位置
            relative_pos = vehicle_pos - ego_pos
            ego_forward = torch.stack([torch.cos(ego_heading), torch.sin(ego_heading)])
            ego_right = torch.stack([torch.sin(ego_heading), -torch.cos(ego_heading)])
            
            # 计算纵向和横向距离
            longitudinal_distance = torch.dot(relative_pos, ego_forward).item()
            lateral_distance = abs(torch.dot(relative_pos, ego_right).item())
            
            # 判断是否同向行驶（航向角差小于45度）
            heading_diff = abs(ego_heading - vehicle_heading).item()
            heading_diff = min(heading_diff, 2 * np.pi - heading_diff)
            is_same_direction = heading_diff < np.pi / 4
            
            # 检查距离和方向条件
            if (lateral_distance <= lateral_threshold and 
                abs(longitudinal_distance) <= longitudinal_threshold and 
                is_same_direction):
                nearby_vehicles.append(vehicle_idx)
        
        return nearby_vehicles
    
    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    task_mask = torch.zeros_like(scene_tensor_features.tensor)
    device = scene_tensor_features.tensor.device

    # Step 1: 找到所有动态车辆
    dynamic_vehicle_indices = []
    for i in range(1, len(scene_tensor_wrapper.agent_type)): 
        if i >= len(scene_tensor_features.tensor):
            break
        agent_type = scene_tensor_wrapper.agent_type[i].upper()
        if agent_type == 'VEHICLE' and is_vehicle_moving(scene_tensor_features.tensor, i, scene_tensor_features.validity):
            dynamic_vehicle_indices.append(i)

    # Step 2: 为ego车设定终点
    ego_perturbation_real = torch.randn(2, device=device) * 1.0  # 1m扰动范围
    ego_perturbation_normalized = ego_perturbation_real / (2.0 * 52.0) 
    scene_tensor_features.tensor[0, -1, :2] += ego_perturbation_normalized
    scene_tensor_features.validity[0, -1] = 1

    # Step 3: 确定要控制的车辆列表
    if not dynamic_vehicle_indices:
        controlled_vehicles = []
    elif choose_nearby_vehicle:
        controlled_vehicles = _filter_nearby_vehicles(scene_tensor_features, dynamic_vehicle_indices)
        if not controlled_vehicles:
            controlled_vehicles = []
    else:
        controlled_vehicles = dynamic_vehicle_indices

    # Step 4: 为控制的车辆设定终点
    for vehicle_idx in controlled_vehicles:
        if vehicle_idx >= scene_tensor_features.tensor.shape[0]:
            continue
        vehicle_perturbation_real = torch.randn(2, device=device) * 1.0  # 1.0m扰动范围
        vehicle_perturbation_normalized = vehicle_perturbation_real / (2.0 * 52.0) 
        scene_tensor_features.tensor[vehicle_idx, -1, :2] += vehicle_perturbation_normalized
        scene_tensor_features.validity[vehicle_idx, -1] = 1

    # Step 5: 设置task mask
    # Ego车：前5个timestep为历史 + 最后一帧为目标条件
    task_mask[0, :5, :] = 1
    task_mask[0, -1] = 1
    
    # 控制的车辆：前5个timestep为历史 + 最后一帧为目标条件，中间部分需要生成
    for vehicle_idx in controlled_vehicles:
        if vehicle_idx < task_mask.shape[0]:
            task_mask[vehicle_idx, :5, :] = 1
            task_mask[vehicle_idx, -1] = 1
    
    # 其他车辆：完全log-replay
    for i in range(1, task_mask.shape[0]):
        if i not in controlled_vehicles:
            task_mask[i, :, :] = 1

    attack_agent_tokens = [scene_tensor_wrapper.idx2token[idx] for idx in controlled_vehicles 
                          if idx < len(scene_tensor_wrapper.idx2token)]
    
    if len(attack_agent_tokens) == 1:
        attack_agent_token = attack_agent_tokens[0]
    elif len(attack_agent_tokens) == 0:
        attack_agent_token = None
    else:
        attack_agent_token = attack_agent_tokens

    return {
        "task_mask": task_mask,
        "attack_agent_token": attack_agent_token,
        "dynamic_vehicle_valid": True,
    }

def create_task_mask(scene_tensor_wrapper, n_chosen_prob=0.3):
    """
    针对 scene_gen 任务生成 task mask：
      根据 agent 的有效性（任意 timestep 有效），按概率 mask 有效的 agent。
    """
    scene_tensor_features = scene_tensor_wrapper.scene_tensor
    n_valid_agents = scene_tensor_features.validity.any(dim=-1).sum().item()
    task_mask = torch.zeros_like(scene_tensor_features.tensor)

    mask = torch.rand(n_valid_agents, device=scene_tensor_features.tensor.device) < n_chosen_prob
    task_mask[:n_valid_agents] = mask.unsqueeze(-1).unsqueeze(-1)
    
    infos = {
        "task_mask": task_mask,
    }
    return infos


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


def generate_new_scene_tensor_wrapper_from_wrapper(scene_tensor_wrapper, model, task):
    """
    输入已生成的 scene_tensor_wrapper，依据 task（"bp", "scene_gen", "intent_attack"）
    构造对应的 task_mask，并生成新的 scene_tensor_wrapper。
    
    Returns:
        tuple: (new_scene_tensor_wrapper, attack_agent_token) 
               对于goal_conditional_inpainting任务，返回新的wrapper和攻击车token
               对于其他任务，attack_agent_token为None
    """
    features = {"scene_tensor": scene_tensor_wrapper.scene_tensor}
    attack_agent_token = None
    
    if task == "bp":
        bp_mask = torch.zeros_like(scene_tensor_wrapper.scene_tensor.tensor)
        bp_mask[:, :5, :] = 1
        infos_dict = {"task_mask": bp_mask}
    elif task == "scene_gen":
        infos_dict = create_task_mask(scene_tensor_wrapper)
    elif task == "intent_attack":
        infos_dict = create_intent_attack_mask(scene_tensor_wrapper)
        features["task_mask"] = infos_dict["task_mask"]
    elif task == "intent_attack_we":
        infos_dict = create_intent_attack_mask_for_we(scene_tensor_wrapper)
    elif task == "intent_attack_with_goal_selection":
        infos_dict = create_intent_attack_mask_with_goal_selection(scene_tensor_wrapper)
    elif task == "goal_conditional_inpainting":
        infos_dict = create_goal_conditional_inpainting_mask_for_we(scene_tensor_wrapper)
    elif task == "scenario_copy":
        infos_dict = create_scenario_copy_mask_for_we(scene_tensor_wrapper)
    elif task == "scenario_copy_with_nearby_vehicle_filter":
        infos_dict = create_scenario_copy_mask_for_we(scene_tensor_wrapper, choose_nearby_vehicle=True)
    else:
        raise ValueError(f"Unknown task: {task}")

    features["task_mask"] = infos_dict["task_mask"]

    with torch.no_grad(), autocast(enabled=False):
        model.eval()
        predictions = model.forward_inference(unsqueeze(features))
        model.train()
    
    # 按照原始逻辑处理
    predictions['scene_tensor'] = features['scene_tensor']
    predictions['scene_tensor'].tensor = predictions['sampled_tensor']
    predictions = squeeze(predictions)
    
    # 更新 scene_tensor.tensor，同时保持其他字段不变
    new_scene_tensor_wrapper = scene_tensor_wrapper
    new_scene_tensor_wrapper.scene_tensor = predictions['scene_tensor']

    return_infos = {k: v for k, v in infos_dict.items() if k != "task_mask"}

    return new_scene_tensor_wrapper, return_infos