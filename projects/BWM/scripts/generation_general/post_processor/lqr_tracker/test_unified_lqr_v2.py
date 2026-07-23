#!/usr/bin/env python3
"""
测试 Unified LQR Tracker V2 功能
复用 multi_agent_lqr_tracker 的数据加载器，测试新的统一LQR跟踪器
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
from typing import Dict, List, Tuple, Any
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from .unified_lqr_tracker_v2 import UnifiedLQRTrackerV2, VehicleStateV2, ControlCommandV2

class MultiAgentTrajectoryLoader:
    """多agent轨迹加载器"""
    
    def __init__(self, pkl_path: str, scenario_description: dict, input_mode: str):
        self.pkl_path = pkl_path
        self.scenario_description = scenario_description
        self.input_mode = input_mode
        self.data = None
        self.scenario_data = None
        self._load_data(self.input_mode)
    
    def _load_data(self, input_mode: str):
        """加载数据"""
        if input_mode == 'pkl':
            with open(self.pkl_path, 'rb') as f:
                self.data = pickle.load(f)
            
            scenario_key = list(self.data.keys())[0]
            self.scenario_data = self.data[scenario_key]
        elif input_mode == 'scenario_description':
            scenario_key = list(self.scenario_description.keys())[0]
            self.scenario_data = self.scenario_description[scenario_key]
        else:
            raise ValueError(f"Invalid input mode: {input_mode}")
    
    def find_continuous_valid_segments(self, valid_mask: np.ndarray, min_length: int = 3):
        """
        找到连续的valid段，每段至少有min_length个点
        
        Args:
            valid_mask: (N,) boolean array indicating validity
            min_length: 最小连续段长度
            
        Returns:
            List[Tuple[int, int]]: 连续段的起止索引 [(start, end), ...]
        """
        segments = []
        start = None
        
        for i, is_valid in enumerate(valid_mask > 0.5):
            if is_valid and start is None:
                start = i
            elif not is_valid and start is not None:
                if i - start >= min_length:
                    segments.append((start, i))
                start = None
        
        # 处理最后一段
        if start is not None and len(valid_mask) - start >= min_length:
            segments.append((start, len(valid_mask)))
        
        return segments
    
    def get_agent_trajectory_v2(self, agent_key: str) -> Dict[str, Any]:
        """
        获取指定agent的完整轨迹数据（保持21个点格式）
        
        Returns:
            Dict containing:
            - full_trajectory: (21, 5) 完整轨迹 [x, y, heading, vx, vy]
            - valid_mask: (21,) validity mask
            - valid_segments: List[Tuple[int, int]] 连续valid段
            - coord_offset: coordinate offset
            - actual_past_timesteps: past timesteps count
        """

        agent_track = self.scenario_data['object_track'][agent_key]
        positions = agent_track['state']['position']  # (21, 3)
        headings = agent_track['state']['heading']    # (21,)
        velocities = agent_track['state']['velocity'] # (21, 2)
        valid = agent_track['state']['valid']         # (21,)
        if agent_key != 'ego':
            ego_rear_axle_to_center_dist = get_pacifica_parameters().rear_axle_to_center 
            ego_length = get_pacifica_parameters().length
            agent_length = np.mean(agent_track['state']['length'])
            agent_rear_axle_to_center_dist = (agent_length / ego_length) * ego_rear_axle_to_center_dist
            agent_rear_axle_offset_x = -agent_rear_axle_to_center_dist * np.cos(headings)
            agent_rear_axle_offset_y = -agent_rear_axle_to_center_dist * np.sin(headings)
            
            agent_rear_axle_position = positions.copy()
            agent_rear_axle_position[:, 0] += agent_rear_axle_offset_x
            agent_rear_axle_position[:, 1] += agent_rear_axle_offset_y
            positions = agent_rear_axle_position
        metadata = self.scenario_data.get('metadata', {})
        actual_past_timesteps = metadata.get('actual_past_timesteps', 0)
        coord_offset = metadata.get('old_origin_in_current_coordinate', np.array([0.0, 0.0]))
        if not isinstance(coord_offset, np.ndarray):
            coord_offset = np.array(coord_offset)
        
        # 构建完整的21个点轨迹
        num_timesteps = len(positions)
        full_trajectory = np.zeros((num_timesteps, 5))
        full_trajectory[:, 0] = positions[:, 0]  # x
        full_trajectory[:, 1] = positions[:, 1]  # y
        full_trajectory[:, 2] = headings         # heading
        full_trajectory[:, 3] = velocities[:, 0] # velocity_x
        full_trajectory[:, 4] = velocities[:, 1] # velocity_y
        
        # 将Global坐标转换为Local坐标 (LQR处理需要Local坐标)
        if coord_offset.size >= 2:
            full_trajectory[:, 0] += coord_offset[0]  # Global -> Local
            full_trajectory[:, 1] += coord_offset[1]  # Global -> Local
        
        # 找到连续的valid段
        valid_segments = self.find_continuous_valid_segments(valid, min_length=3)
        
        return {
            'full_trajectory': full_trajectory,
            'full_velocities': velocities,
            'valid_mask': valid,
            'valid_segments': valid_segments,
            'coord_offset': coord_offset,
            'actual_past_timesteps': actual_past_timesteps,
            'num_timesteps': num_timesteps
        }
    
    def get_agent_trajectory(self, agent_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        获取指定agent的轨迹数据（向后兼容的接口）
        
        Returns:
            (original_traj, planning_traj, trajectory_10hz, velocities_10hz, coord_offset)
        """
        agent_track = self.scenario_data['object_track'][agent_key]
        positions = agent_track['state']['position']
        headings = agent_track['state']['heading']
        velocities = agent_track['state']['velocity']
        valid = agent_track['state']['valid']

        metadata = self.scenario_data.get('metadata', {})
        actual_past_timesteps = metadata.get('actual_past_timesteps', 0)
        coord_offset = metadata.get('old_origin_in_current_coordinate', np.array([0.0, 0.0]))
        if not isinstance(coord_offset, np.ndarray):
            coord_offset = np.array(coord_offset)
        
        valid_indices = np.where(valid > 0.5)[0]
        
        original_trajectory = np.zeros((len(valid_indices), 5))
        original_trajectory[:, 0] = positions[valid_indices, 0]
        original_trajectory[:, 1] = positions[valid_indices, 1] 
        original_trajectory[:, 2] = headings[valid_indices]
        original_trajectory[:, 3] = velocities[valid_indices, 0]  # velocity_x
        original_trajectory[:, 4] = velocities[valid_indices, 1]  # velocity_y
        
        trajectory = original_trajectory.copy()
        if coord_offset.size >= 2:
            trajectory[:, 0] += coord_offset[0]
            trajectory[:, 1] += coord_offset[1]
        
        velocity_data = velocities[valid_indices]
        
        planning_traj = original_trajectory[actual_past_timesteps:]
        planning_velocities = velocity_data[actual_past_timesteps:]
        
        lqr_trajectory = trajectory[actual_past_timesteps:]
        
        # 插值到10Hz
        original_times = np.arange(len(lqr_trajectory)) * 0.5
        max_time = (len(lqr_trajectory) - 1) * 0.5 
        target_times = np.arange(0, max_time + 0.05, 0.1) 

        trajectory_10hz = np.zeros((len(target_times), 3))
        trajectory_10hz[:, 0] = np.interp(target_times, original_times, lqr_trajectory[:, 0])
        trajectory_10hz[:, 1] = np.interp(target_times, original_times, lqr_trajectory[:, 1])
        
        # 处理heading插值
        heading_complex = np.exp(1j * lqr_trajectory[:, 2])
        interp_real = np.interp(target_times, original_times, heading_complex.real)
        interp_imag = np.interp(target_times, original_times, heading_complex.imag)
        trajectory_10hz[:, 2] = np.angle(interp_real + 1j * interp_imag)
        
        # 插值velocity数据
        velocities_10hz = np.zeros((len(target_times), 2))
        velocities_10hz[:, 0] = np.interp(target_times, original_times, planning_velocities[:, 0])
        velocities_10hz[:, 1] = np.interp(target_times, original_times, planning_velocities[:, 1])
        
        return original_trajectory, planning_traj, trajectory_10hz, velocities_10hz, coord_offset, actual_past_timesteps
    
    def get_available_agents(self) -> List[Dict]:
        """获取所有可用的agent信息"""
        suitable_agents = []
        
        for agent_key in self.scenario_data['object_track'].keys():
            agent_data = self.scenario_data['object_track'][agent_key]
            valid = agent_data['state']['valid']
            valid_count = np.sum(valid > 0.5)
            
            if valid_count > 10:
                valid_indices = np.where(valid > 0.5)[0]
                positions = agent_data['state']['position']
                velocities = agent_data['state']['velocity']
                
                start_pos = positions[valid_indices[0]]
                end_pos = positions[valid_indices[-1]]
                distance = np.linalg.norm(end_pos[:2] - start_pos[:2])
                avg_speed = np.mean([np.linalg.norm(velocities[i]) for i in valid_indices])
                
                planning_indices = valid_indices[valid_indices >= 4]
                planning_count = len(planning_indices)
                
                if planning_count >= 10 and distance > 5.0 and avg_speed > 1.0:
                    suitable_agents.append({
                        'key': agent_key,
                        'valid_count': valid_count,
                        'planning_count': planning_count,
                        'distance': distance,
                        'avg_speed': avg_speed
                    })
        
        return suitable_agents

class UnifiedLQRV2Tester:

    def __init__(self, pkl_path: str, scenario_description: dict, input_mode: str):
        self.loader = MultiAgentTrajectoryLoader(pkl_path, scenario_description, input_mode)
        self.tracker_v2 = UnifiedLQRTrackerV2(dt=0.1, tracking_horizon=10)
    
    def process_segment_with_lqr(self, segment_trajectory: np.ndarray, segment_velocities: np.ndarray) -> Tuple[List[VehicleStateV2], bool]:
        """
        对单个连续段进行LQR处理
        
        Args:
            segment_trajectory: (N, 3) segment trajectory [x, y, heading]
            segment_velocities: (N, 2) segment velocities [vx, vy]
            
        Returns:
            (lqr_states, success): LQR处理后的状态列表和成功标志
        """
        try:
            # 插值到10Hz
            segment_length = len(segment_trajectory)
            original_times = np.arange(segment_length) * 0.5
            max_time = (segment_length - 1) * 0.5 
            target_times = np.arange(0, max_time + 0.05, 0.1)
            
            # 轨迹插值
            trajectory_10hz = np.zeros((len(target_times), 3))
            trajectory_10hz[:, 0] = np.interp(target_times, original_times, segment_trajectory[:, 0])
            trajectory_10hz[:, 1] = np.interp(target_times, original_times, segment_trajectory[:, 1])
            
            # heading插值
            heading_complex = np.exp(1j * segment_trajectory[:, 2])
            interp_real = np.interp(target_times, original_times, heading_complex.real)
            interp_imag = np.interp(target_times, original_times, heading_complex.imag)
            trajectory_10hz[:, 2] = np.angle(interp_real + 1j * interp_imag)
            
            # 速度插值
            velocities_10hz = np.zeros((len(target_times), 2))
            velocities_10hz[:, 0] = np.interp(target_times, original_times, segment_velocities[:, 0])
            velocities_10hz[:, 1] = np.interp(target_times, original_times, segment_velocities[:, 1])
            
            # 使用LQR处理
            actual_states, controls, result_info = self.tracker_v2.validate_and_track(
                trajectory_10hz, velocities_10hz, force_tracking=False
            )
            
            if result_info['tracking_performed']:
                # 需要降采样回2Hz
                lqr_states_2hz = self._downsample_lqr_states(actual_states, segment_length)
                return lqr_states_2hz, True
            else:
                # 轨迹符合动力学，使用原始状态
                original_states = []
                for i in range(segment_length):
                    state = VehicleStateV2(
                        x=segment_trajectory[i, 0],
                        y=segment_trajectory[i, 1],
                        heading=segment_trajectory[i, 2],
                        velocity_x=segment_velocities[i, 0],
                        velocity_y=segment_velocities[i, 1],
                        acceleration_x=0.0,
                        acceleration_y=0.0,
                        steering_angle=0.0,
                        steering_rate=0.0,
                        angular_velocity=0.0,
                        angular_acceleration=0.0
                    )
                    original_states.append(state)
                return original_states, True
                
        except Exception as e:
            print(f"LQR处理段失败: {e}")
            return [], False
    
    def _downsample_lqr_states(self, lqr_states_10hz: List[VehicleStateV2], target_length: int) -> List[VehicleStateV2]:
        """
        将10Hz的LQR状态降采样到2Hz
        
        Args:
            lqr_states_10hz: 10Hz LQR状态列表
            target_length: 目标长度（2Hz点数）
            
        Returns:
            降采样后的状态列表
        """
        n_steps_10hz = len(lqr_states_10hz)
        expected_10hz_points = (target_length - 1) * 5 + 1
        
        if n_steps_10hz >= expected_10hz_points:
            # 标准情况：每隔5个10Hz点采样一个2Hz点
            sample_indices = list(range(0, expected_10hz_points, 5))
            sample_indices = sample_indices[:target_length]
        else:
            # 非标准情况：线性采样
            sample_indices = np.linspace(0, n_steps_10hz-1, target_length, dtype=int)
        
        return [lqr_states_10hz[i] for i in sample_indices]
    
    def test_agent_v2(self, agent_key: str) -> Dict:
        """
        测试单个agent（使用分段处理方案A）
        
        Returns:
            Dict包含:
            - is_dynamics_valid: bool, 是否所有处理的段都符合动力学约束
            - lqr_trajectory: 完整的21个点轨迹（处理后）
            - processing_info: 处理信息
        """
        # 获取完整轨迹数据
        traj_data = self.loader.get_agent_trajectory_v2(agent_key)
        
        full_trajectory = traj_data['full_trajectory']  # (21, 5)
        full_velocities = traj_data['full_velocities']  # (21, 2)
        valid_mask = traj_data['valid_mask']            # (21,)
        valid_segments = traj_data['valid_segments']    # List[Tuple[int, int]]
        coord_offset = traj_data['coord_offset']
        num_timesteps = traj_data['num_timesteps']
        
        # 初始化结果轨迹（复制原始轨迹，保持Local坐标用于内部处理）
        result_trajectory = full_trajectory.copy()  # Local坐标
        result_velocities = full_velocities.copy()
        
        # 处理信息
        processing_info = {
            'total_segments': len(valid_segments),
            'processed_segments': 0,
            'failed_segments': 0,
            'segments_info': []
        }
        
        all_segments_valid = True
        
        # 对每个连续valid段进行LQR处理
        for segment_idx, (start_idx, end_idx) in enumerate(valid_segments):
            segment_length = end_idx - start_idx
            
            # 提取段数据
            segment_trajectory = full_trajectory[start_idx:end_idx, :3]  # [x, y, heading]
            segment_velocities = full_velocities[start_idx:end_idx]      # [vx, vy]
            
            # segment_trajectory已经是Local坐标，直接使用
            segment_trajectory_offset = segment_trajectory
            
            # 对段进行LQR处理
            lqr_states, success = self.process_segment_with_lqr(
                segment_trajectory_offset, segment_velocities
            )
            
            segment_info = {
                'segment_idx': segment_idx,
                'start_idx': start_idx,
                'end_idx': end_idx,
                'length': segment_length,
                'success': success
            }
            
            if success and lqr_states:
                # 将处理后的结果写回（LQR输出是Local坐标，result_trajectory最终需要Global坐标）
                for i, state in enumerate(lqr_states):
                    global_idx = start_idx + i
                    if global_idx < num_timesteps:
                        # LQR输出是Local坐标，但result_trajectory最终会被转换为Global坐标
                        # 所以这里直接存储Local坐标
                        result_trajectory[global_idx, 0] = state.x
                        result_trajectory[global_idx, 1] = state.y
                        
                        result_trajectory[global_idx, 2] = state.heading
                        result_velocities[global_idx, 0] = state.velocity_x
                        result_velocities[global_idx, 1] = state.velocity_y
                
                processing_info['processed_segments'] += 1
                segment_info['dynamics_valid'] = True
            else:
                processing_info['failed_segments'] += 1
                segment_info['dynamics_valid'] = False
                all_segments_valid = False
            
            processing_info['segments_info'].append(segment_info)
        
        # 组装最终结果 - 确保positions是Global坐标
        final_positions = result_trajectory[:, :2].copy()  # (21, 2) - 当前是Local坐标
        # 转换为Global坐标用于输出
        if coord_offset.size >= 2:
            final_positions[:, 0] -= coord_offset[0]  # Local -> Global
            final_positions[:, 1] -= coord_offset[1]  # Local -> Global
            
        lqr_trajectory_dict = {
            'positions': final_positions,               # (21, 2) - Global坐标
            'headings': result_trajectory[:, 2:3],      # (21, 1)
            'velocities': result_velocities,            # (21, 2)
            'valid': valid_mask,                        # (21,)
        }
        
        return {
            'agent_key': agent_key,
            'is_dynamics_valid': all_segments_valid,
            'tracking_performed': processing_info['processed_segments'] > 0,
            'lqr_trajectory': lqr_trajectory_dict,
            'processing_info': processing_info,
            'coord_offset': coord_offset,
            'valid_segments': valid_segments
        }
    
    def _organize_trajectory_data(self, lqr_states, original_num_points) -> Dict[str, np.ndarray]:
        """
        将LQR轨迹状态列表组织为字典格式，并降采样到2Hz
        
        Args:
            lqr_states: List[VehicleStateV2] - 来自LQR的10Hz输出 (81个点)
            
        Returns:
            Dict[str, np.ndarray]: 每个key对应[time_steps, dim]的numpy数组，降采样到2Hz (21个点)
        """
        if not lqr_states:
            return None
            
        n_steps_10hz = len(lqr_states)
        
        # 提取10Hz的各个状态分量
        positions_10hz = np.zeros((n_steps_10hz, 2))
        velocities_10hz = np.zeros((n_steps_10hz, 2))
        accelerations_10hz = np.zeros((n_steps_10hz, 2))
        headings_10hz = np.zeros((n_steps_10hz, 1))
        steering_angles_10hz = np.zeros((n_steps_10hz, 1))
        steering_rates_10hz = np.zeros((n_steps_10hz, 1))
        angular_velocities_10hz = np.zeros((n_steps_10hz, 1))
        angular_accelerations_10hz = np.zeros((n_steps_10hz, 1))
        
        for i, state in enumerate(lqr_states):
            positions_10hz[i] = [state.x, state.y]
            velocities_10hz[i] = [state.velocity_x, state.velocity_y]
            accelerations_10hz[i] = [state.acceleration_x, state.acceleration_y]
            headings_10hz[i] = [state.heading]
            steering_angles_10hz[i] = [state.steering_angle]
            steering_rates_10hz[i] = [state.steering_rate]
            angular_velocities_10hz[i] = [state.angular_velocity]
            angular_accelerations_10hz[i] = [state.angular_acceleration]
        
        # 降采样到2Hz
        n_steps_10hz = len(lqr_states)
        expected_10hz_points = (original_num_points - 1) * 5 + 1  # 例如：16个2Hz点 → 76个10Hz点

        if n_steps_10hz >= expected_10hz_points:
            # 标准情况：每隔5个10Hz点采样一个2Hz点
            sample_indices = list(range(0, expected_10hz_points, 5))
            sample_indices = sample_indices[:original_num_points] 
        else:
            # 非标准情况：线性采样到原始点数
            sample_indices = np.linspace(0, n_steps_10hz-1, original_num_points, dtype=int)

        positions_2hz = positions_10hz[sample_indices]
        velocities_2hz = velocities_10hz[sample_indices]
        accelerations_2hz = accelerations_10hz[sample_indices]
        headings_2hz = headings_10hz[sample_indices]
        steering_angles_2hz = steering_angles_10hz[sample_indices]
        steering_rates_2hz = steering_rates_10hz[sample_indices]
        angular_velocities_2hz = angular_velocities_10hz[sample_indices]
        angular_accelerations_2hz = angular_accelerations_10hz[sample_indices]
        
        return {
            'positions': positions_2hz,          # [~17, 2] - (x, y) at 2Hz (LQR future points)
            'velocities': velocities_2hz,        # [~17, 2] - (vx, vy) at 2Hz
            'accelerations': accelerations_2hz,  # [~17, 2] - (ax, ay) at 2Hz
            'headings': headings_2hz,           # [~17, 1] - heading angle at 2Hz
            'steering_angles': steering_angles_2hz,      # [~17, 1] - steering angle at 2Hz
            'steering_rates': steering_rates_2hz,        # [~17, 1] - steering rate at 2Hz
            'angular_velocities': angular_velocities_2hz,      # [~17, 1] - angular velocity at 2Hz
            'angular_accelerations': angular_accelerations_2hz  # [~17, 1] - angular acceleration at 2Hz
        }
    
    def _extract_historical_points(self, original_traj: np.ndarray, actual_past_timesteps: int) -> Dict[str, np.ndarray]:
        """
        提取前4个历史点的数据
        
        Args:
            original_traj: 原始轨迹数据 [N, 5] - (x, y, heading, velocity_x, velocity_y)
            
        Returns:
            Dict[str, np.ndarray]: 前4个历史点的数据
        """
        # 提取前4个点的位置、heading和velocity
        historical_positions = original_traj[:actual_past_timesteps, :2]  
        historical_headings = original_traj[:actual_past_timesteps, 2:3] 
        historical_velocities = original_traj[:actual_past_timesteps, 3:5]
        
        # 对于历史点，我们没有加速度、转向角等信息，用零填充
        historical_accelerations = np.zeros((actual_past_timesteps, 2))
        historical_steering_angles = np.zeros((actual_past_timesteps, 1))
        historical_steering_rates = np.zeros((actual_past_timesteps, 1))
        historical_angular_velocities = np.zeros((actual_past_timesteps, 1))
        historical_angular_accelerations = np.zeros((actual_past_timesteps, 1))
        
        return {
            'positions': historical_positions,
            'velocities': historical_velocities,
            'accelerations': historical_accelerations,
            'headings': historical_headings,
            'steering_angles': historical_steering_angles,
            'steering_rates': historical_steering_rates,
            'angular_velocities': historical_angular_velocities,
            'angular_accelerations': historical_angular_accelerations
        }
    
    def _combine_historical_and_lqr_data(self, historical_data: Dict[str, np.ndarray], 
                                        lqr_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        将历史数据（前4个点）和LQR数据（后17个点）拼接成完整的21个点
        
        Args:
            historical_data: 前4个历史点的数据
            lqr_data: LQR处理后的未来点数据
            
        Returns:
            Dict[str, np.ndarray]: 拼接后的完整21个点数据
        """
        combined_data = {}
        
        for key in historical_data.keys():
            # 拼接历史点和LQR点
            combined_data[key] = np.vstack([historical_data[key], lqr_data[key]])
        
        return combined_data
    
    def test_agent(self, agent_key: str) -> Dict:
        """
        测试单个agent（使用分段处理方案A）
        
        Returns:
            Dict包含:
            - is_dynamics_valid: bool, 原始轨迹是否符合动力学约束
            - lqr_trajectory: 如果需要，LQR生成的新轨迹
            - original_trajectory: 原始轨迹
        """
        # 使用新的分段处理方法
        result = self.test_agent_v2(agent_key)
        
        # 为了保持向后兼容，提取一些额外信息
        if result['lqr_trajectory'] is not None:
            # 提取valid点的planning部分作为original_trajectory（为了兼容）
            traj_data = self.loader.get_agent_trajectory_v2(agent_key)
            actual_past_timesteps = traj_data['actual_past_timesteps']
            valid_mask = traj_data['valid_mask']
            
            # 构建planning轨迹（从actual_past_timesteps开始的valid点）
            planning_indices = np.where(valid_mask[actual_past_timesteps:] > 0.5)[0] + actual_past_timesteps
            if len(planning_indices) > 0:
                planning_trajectory = result['lqr_trajectory']['positions'][planning_indices]
                planning_trajectory = np.concatenate([
                    planning_trajectory,
                    result['lqr_trajectory']['headings'][planning_indices],
                    result['lqr_trajectory']['velocities'][planning_indices]
                ], axis=1)
            else:
                planning_trajectory = np.zeros((0, 5))
        else:
            planning_trajectory = np.zeros((0, 5))
        
        return {
            'agent_key': result['agent_key'],
            'is_dynamics_valid': result['is_dynamics_valid'],
            'tracking_performed': result['tracking_performed'],
            'original_trajectory': planning_trajectory,
            'lqr_trajectory': result['lqr_trajectory'],
            'lqr_states_raw': None,  # 不再提供原始状态
            'coord_offset': result['coord_offset'],
            'processing_info': result.get('processing_info', {})
        }
    
    def visualize_trajectory_comparison(self, result: Dict, save_path: str = None):
        """可视化轨迹对比"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # 原始轨迹
        original_traj = result['original_trajectory']
        ax.plot(original_traj[:, 0], original_traj[:, 1], 
               'b--', linewidth=2, alpha=0.7, label='Original Trajectory')
        
        # LQR轨迹（如果存在）
        if result['lqr_trajectory'] is not None:
            lqr_positions = result['lqr_trajectory']['positions']
            ax.plot(lqr_positions[:, 0], lqr_positions[:, 1], 
                   'r-', linewidth=3, alpha=0.8, label='LQR Generated Trajectory')
        
        # 起终点标记
        ax.scatter(original_traj[0, 0], original_traj[0, 1], 
                  c='green', s=100, marker='o', zorder=5, label='Start')
        ax.scatter(original_traj[-1, 0], original_traj[-1, 1], 
                  c='red', s=100, marker='s', zorder=5, label='End')
        
        # 设置图形属性
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(f'Trajectory Comparison - Agent: {result["agent_key"]}\n'
                    f'Dynamics Valid: {result["is_dynamics_valid"]}, '
                    f'LQR Applied: {result["tracking_performed"]}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        plt.show()


def test_single_agent():
    """测试单个agent"""
    PKL_PATH = '/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/scripts/generation_general/output/2021.05.25.14.16.10_veh-35_01100_01664-4a919f7ea2f65200-intent_attack_we.pkl'
    
    tester = UnifiedLQRV2Tester(PKL_PATH)
    available_agents = tester.loader.get_available_agents()
    
    if not available_agents:
        print("没有找到可用的agent")
        return
    
    # 选择第一个agent进行测试
    test_agent = available_agents[0]['key']
    
    # 进行测试
    result = tester.test_agent(test_agent)
    
    # 输出核心结果
    print(f"Agent: {result['agent_key']}")
    print(f"原始轨迹符合动力学约束: {result['is_dynamics_valid']}")
    print(f"是否应用了LQR跟踪: {result['tracking_performed']}")
    
    if result['lqr_trajectory'] is not None:
        lqr_trajectory = result['lqr_trajectory']
        print(f"LQR轨迹数据结构:")
        for key, value in lqr_trajectory.items():
            print(f"  {key}: shape {value.shape}")
        print(f"  时间步数: {len(lqr_trajectory['positions'])}")
    else:
        print("LQR轨迹: None (原始轨迹符合动力学约束)")
    # 可视化
    tester.visualize_trajectory_comparison(result, f"agent_{test_agent}_comparison.png")
    
    return result


if __name__ == "__main__":
    print("🚀 Unified LQR Tracker V2 Simple Test")
    
    print("\n1. Testing single agent:")
    single_result = test_single_agent()
    
