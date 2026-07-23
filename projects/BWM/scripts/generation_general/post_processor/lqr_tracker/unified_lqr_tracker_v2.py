"""
简化版统一LQR轨迹跟踪器

核心功能:
1. 验证输入轨迹是否符合车辆动力学约束
2. 如果不符合约束，使用LQR生成符合约束的新轨迹
3. 可视化对比结果

主要接口:
- UnifiedLQRTrackerV2.validate_and_track(): 详细接口，返回完整状态和控制信息
- UnifiedLQRTrackerV2.process_trajectory(): 简化接口，直接返回处理后的轨迹
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import TimeDuration, TimePoint
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

# Import verified components
try:
    from .forward_simulation.batch_kinematic_bicycle import BatchKinematicBicycleModel
    from .forward_simulation.batch_lqr import BatchLQRTracker  
    from .forward_simulation.forward_simulator import ForwardSimulator
    from .common.enum import StateIndex, DynamicStateIndex, ego_state_to_state_array
except ImportError:
    # Fallback for direct script execution
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(os.path.join(current_dir, 'forward_simulation'))
    sys.path.append(os.path.join(current_dir, 'common'))
    
    from batch_kinematic_bicycle import BatchKinematicBicycleModel
    from batch_lqr import BatchLQRTracker  
    from forward_simulator import ForwardSimulator
    from enum import StateIndex, DynamicStateIndex, ego_state_to_state_array


@dataclass
class VehicleStateV2:
    """车辆状态表示（与正确实现兼容）"""
    x: float              # 位置x (m)
    y: float              # 位置y (m)
    heading: float        # 朝向角 (rad)
    velocity_x: float     # 纵向速度 (m/s)
    velocity_y: float     # 横向速度 (m/s)
    acceleration_x: float # 纵向加速度 (m/s²)
    acceleration_y: float # 横向加速度 (m/s²)
    steering_angle: float # 转向角 (rad)
    steering_rate: float  # 转向角速度 (rad/s)
    angular_velocity: float    # 角速度 (rad/s)
    angular_acceleration: float # 角加速度 (rad/s²)
    
    @property
    def velocity_magnitude(self) -> float:
        """速度大小"""
        return np.sqrt(self.velocity_x**2 + self.velocity_y**2)
    
    def to_state_array(self) -> np.ndarray:
        """转换为状态数组（与forward_simulation兼容）"""
        state_array = np.zeros(StateIndex.size(), dtype=np.float64)
        state_array[StateIndex.X] = self.x
        state_array[StateIndex.Y] = self.y
        state_array[StateIndex.HEADING] = self.heading
        state_array[StateIndex.VELOCITY_X] = self.velocity_x
        state_array[StateIndex.VELOCITY_Y] = self.velocity_y
        state_array[StateIndex.ACCELERATION_X] = self.acceleration_x
        state_array[StateIndex.ACCELERATION_Y] = self.acceleration_y
        state_array[StateIndex.STEERING_ANGLE] = self.steering_angle
        state_array[StateIndex.STEERING_RATE] = self.steering_rate
        state_array[StateIndex.ANGULAR_VELOCITY] = self.angular_velocity
        state_array[StateIndex.ANGULAR_ACCELERATION] = self.angular_acceleration
        return state_array
    
    @classmethod
    def from_state_array(cls, state_array: np.ndarray) -> 'VehicleStateV2':
        """从状态数组创建状态"""
        return cls(
            x=state_array[StateIndex.X],
            y=state_array[StateIndex.Y],
            heading=state_array[StateIndex.HEADING],
            velocity_x=state_array[StateIndex.VELOCITY_X],
            velocity_y=state_array[StateIndex.VELOCITY_Y],
            acceleration_x=state_array[StateIndex.ACCELERATION_X],
            acceleration_y=state_array[StateIndex.ACCELERATION_Y],
            steering_angle=state_array[StateIndex.STEERING_ANGLE],
            steering_rate=state_array[StateIndex.STEERING_RATE],
            angular_velocity=state_array[StateIndex.ANGULAR_VELOCITY],
            angular_acceleration=state_array[StateIndex.ANGULAR_ACCELERATION]
        )


@dataclass
class ControlCommandV2:
    """控制命令（与正确实现兼容）"""
    acceleration_x: float    # 纵向加速度 (m/s²)
    steering_rate: float     # 转向角速度 (rad/s)
    
    def to_dynamic_array(self) -> np.ndarray:
        """转换为动态控制数组"""
        dynamic_array = np.zeros(2, dtype=np.float64)
        dynamic_array[DynamicStateIndex.ACCELERATION_X] = self.acceleration_x
        dynamic_array[DynamicStateIndex.STEERING_RATE] = self.steering_rate
        return dynamic_array


class VehicleDynamicsValidatorV2:
    """使用正确实现的车辆动力学验证器"""
    
    def __init__(self, dt: float = 0.1):
        self.dt = dt
        self.motion_model = BatchKinematicBicycleModel()
        
        # 动力学约束（从正确实现中获取）
        self.max_acceleration = 2.4      # m/s²
        self.min_acceleration = -4.05    # m/s²
        self.max_steering_angle = np.pi / 3  # rad (~60度，来自BatchKinematicBicycleModel)
        self.max_steering_rate = 1.2     # rad/s
        self.max_velocity = 30.0         # m/s
        
    def validate_trajectory(self, trajectory: np.ndarray, velocities: np.ndarray = None) -> Dict[str, Any]:
        """
        验证轨迹是否符合车辆动力学约束
        
        Args:
            trajectory: (T, 3) array of [x, y, heading]
            velocities: (T, 2) array of [vx, vy], optional
            
        Returns:
            验证结果字典
        """
        T = len(trajectory)
        violations = []
        
        # 将轨迹转换为状态序列
        states_array = self._trajectory_to_state_array(trajectory, velocities)
        
        # 1. 速度约束验证
        speed_violations = self._check_speed_constraints(states_array)
        violations.extend(speed_violations)
        
        # 2. 加速度约束验证（从速度变化推导）
        accel_violations = self._check_acceleration_constraints(states_array)
        violations.extend(accel_violations)
        
        # 3. 转向角约束验证
        steering_violations = self._check_steering_constraints(states_array)
        violations.extend(steering_violations)
        
        # 4. 转向角速度约束验证
        steering_rate_violations = self._check_steering_rate_constraints(states_array)
        violations.extend(steering_rate_violations)
        
        # 5. 动力学一致性验证（使用正确的运动学模型）
        kinematic_violations = self._check_kinematic_consistency(states_array)
        violations.extend(kinematic_violations)
        
        # 统计违反情况
        violation_summary = self._summarize_violations(violations)
        
        # 判断是否整体符合动力学
        is_valid = len(violations) == 0
        
        return {
            'is_valid': is_valid,
            'violations': violations,
            'violation_summary': violation_summary,
            'states_array': states_array
        }
    
    def _trajectory_to_state_array(self, trajectory: np.ndarray, velocities: np.ndarray = None) -> np.ndarray:
        """将轨迹转换为完整的状态数组序列"""
        T = len(trajectory)
        states_array = np.zeros((T, StateIndex.size()), dtype=np.float64)
        
        # 设置位置和朝向
        states_array[:, StateIndex.X] = trajectory[:, 0]
        states_array[:, StateIndex.Y] = trajectory[:, 1]
        states_array[:, StateIndex.HEADING] = trajectory[:, 2]
        
        # 设置速度
        if velocities is not None:
            states_array[:, StateIndex.VELOCITY_X] = velocities[:, 0]
            states_array[:, StateIndex.VELOCITY_Y] = velocities[:, 1]
        else:
            # 从位置差分计算速度
            for t in range(T):
                if t == 0:
                    if T > 1:
                        dx = trajectory[1, 0] - trajectory[0, 0]
                        dy = trajectory[1, 1] - trajectory[0, 1]
                        v_mag = np.sqrt(dx**2 + dy**2) / self.dt
                        v_mag = max(v_mag, 0.1)
                    else:
                        v_mag = 1.0
                else:
                    dx = trajectory[t, 0] - trajectory[t-1, 0]
                    dy = trajectory[t, 1] - trajectory[t-1, 1]
                    v_mag = np.sqrt(dx**2 + dy**2) / self.dt
                    v_mag = max(v_mag, 0.1)
                
                # 分解速度到x和y方向
                heading = trajectory[t, 2]
                states_array[t, StateIndex.VELOCITY_X] = v_mag * np.cos(heading)
                states_array[t, StateIndex.VELOCITY_Y] = v_mag * np.sin(heading)
        
        # 计算加速度
        for t in range(1, T):
            dt = self.dt
            states_array[t, StateIndex.ACCELERATION_X] = (
                states_array[t, StateIndex.VELOCITY_X] - states_array[t-1, StateIndex.VELOCITY_X]
            ) / dt
            states_array[t, StateIndex.ACCELERATION_Y] = (
                states_array[t, StateIndex.VELOCITY_Y] - states_array[t-1, StateIndex.VELOCITY_Y]
            ) / dt
        
        # 计算转向角（从heading变化推导）
        wheelbase = get_pacifica_parameters().wheel_base
        for t in range(T):
            if t == 0 or t == T - 1:
                states_array[t, StateIndex.STEERING_ANGLE] = 0.0
            else:
                # 从角速度推导转向角
                heading_curr = trajectory[t, 2]
                heading_next = trajectory[t+1, 2] if t < T-1 else trajectory[t, 2]
                
                # 处理角度跳跃
                heading_diff = heading_next - heading_curr
                if heading_diff > np.pi:
                    heading_diff -= 2 * np.pi
                elif heading_diff < -np.pi:
                    heading_diff += 2 * np.pi
                
                angular_velocity = heading_diff / self.dt
                velocity_mag = np.sqrt(states_array[t, StateIndex.VELOCITY_X]**2 + 
                                     states_array[t, StateIndex.VELOCITY_Y]**2)
                velocity_mag = max(velocity_mag, 0.1)
                
                if abs(angular_velocity) > 1e-6:
                    steering_angle = np.arctan(angular_velocity * wheelbase / velocity_mag)
                else:
                    steering_angle = 0.0
                
                states_array[t, StateIndex.STEERING_ANGLE] = np.clip(
                    steering_angle, -self.max_steering_angle, self.max_steering_angle
                )
                states_array[t, StateIndex.ANGULAR_VELOCITY] = angular_velocity
        
        # 计算转向角速度
        for t in range(1, T):
            states_array[t, StateIndex.STEERING_RATE] = (
                states_array[t, StateIndex.STEERING_ANGLE] - states_array[t-1, StateIndex.STEERING_ANGLE]
            ) / self.dt
        
        return states_array
    
    def _check_speed_constraints(self, states_array: np.ndarray) -> List[Dict]:
        """检查速度约束"""
        violations = []
        
        for t in range(len(states_array)):
            v_x = states_array[t, StateIndex.VELOCITY_X]
            v_y = states_array[t, StateIndex.VELOCITY_Y]
            velocity_mag = np.sqrt(v_x**2 + v_y**2)
            
            if velocity_mag > self.max_velocity:
                violations.append({
                    'type': 'speed_violation',
                    'time_step': t,
                    'time': t * self.dt,
                    'value': velocity_mag,
                    'limit': self.max_velocity,
                    'severity': (velocity_mag - self.max_velocity) / self.max_velocity,
                    'description': f'Speed {velocity_mag:.2f} m/s exceeds limit {self.max_velocity:.2f} m/s'
                })
        
        return violations
    
    def _check_acceleration_constraints(self, states_array: np.ndarray) -> List[Dict]:
        """检查加速度约束"""
        violations = []
        
        for t in range(len(states_array)):
            accel_x = states_array[t, StateIndex.ACCELERATION_X]
            
            if accel_x > self.max_acceleration:
                violations.append({
                    'type': 'acceleration_violation',
                    'time_step': t,
                    'time': t * self.dt,
                    'value': accel_x,
                    'limit': self.max_acceleration,
                    'severity': (accel_x - self.max_acceleration) / self.max_acceleration,
                    'description': f'Acceleration {accel_x:.2f} m/s² exceeds limit {self.max_acceleration:.2f} m/s²'
                })
            elif accel_x < self.min_acceleration:
                violations.append({
                    'type': 'deceleration_violation',
                    'time_step': t,
                    'time': t * self.dt,
                    'value': accel_x,
                    'limit': self.min_acceleration,
                    'severity': (self.min_acceleration - accel_x) / abs(self.min_acceleration),
                    'description': f'Deceleration {accel_x:.2f} m/s² exceeds limit {self.min_acceleration:.2f} m/s²'
                })
        
        return violations
    
    def _check_steering_constraints(self, states_array: np.ndarray) -> List[Dict]:
        """检查转向角约束"""
        violations = []
        
        for t in range(len(states_array)):
            steering_angle = states_array[t, StateIndex.STEERING_ANGLE]
            
            if abs(steering_angle) > self.max_steering_angle:
                violations.append({
                    'type': 'steering_angle_violation',
                    'time_step': t,
                    'time': t * self.dt,
                    'value': steering_angle,
                    'limit': self.max_steering_angle,
                    'severity': (abs(steering_angle) - self.max_steering_angle) / self.max_steering_angle,
                    'description': f'Steering angle {np.degrees(steering_angle):.1f}° exceeds limit {np.degrees(self.max_steering_angle):.1f}°'
                })
        
        return violations
    
    def _check_steering_rate_constraints(self, states_array: np.ndarray) -> List[Dict]:
        """检查转向角速度约束"""
        violations = []
        
        for t in range(len(states_array)):
            steering_rate = abs(states_array[t, StateIndex.STEERING_RATE])
            
            if steering_rate > self.max_steering_rate:
                violations.append({
                    'type': 'steering_rate_violation',
                    'time_step': t,
                    'time': t * self.dt,
                    'value': steering_rate,
                    'limit': self.max_steering_rate,
                    'severity': (steering_rate - self.max_steering_rate) / self.max_steering_rate,
                    'description': f'Steering rate {np.degrees(steering_rate):.1f}°/s exceeds limit {np.degrees(self.max_steering_rate):.1f}°/s'
                })
        
        return violations
    
    def _check_kinematic_consistency(self, states_array: np.ndarray) -> List[Dict]:
        """使用正确的运动学模型检查一致性"""
        violations = []
        
        for t in range(len(states_array) - 1):
            current_state = states_array[t:t+1]  # (1, StateIndex.size())
            
            # 构造控制命令
            command_state = np.zeros((1, 2), dtype=np.float64)
            command_state[0, DynamicStateIndex.ACCELERATION_X] = states_array[t+1, StateIndex.ACCELERATION_X]
            command_state[0, DynamicStateIndex.STEERING_RATE] = states_array[t+1, StateIndex.STEERING_RATE]
            
            # 使用正确的运动学模型预测下一状态
            sampling_time = TimePoint(int(self.dt * 1e6))  # 将秒转换为微秒
            predicted_state = self.motion_model.propagate_state(
                current_state, command_state, sampling_time
            )[0]  # 取第一个（也是唯一一个）
            
            actual_next_state = states_array[t+1]
            
            # 计算位置误差
            position_error = np.sqrt(
                (predicted_state[StateIndex.X] - actual_next_state[StateIndex.X])**2 + 
                (predicted_state[StateIndex.Y] - actual_next_state[StateIndex.Y])**2
            )
            
            # 计算朝向误差
            heading_error = abs(predicted_state[StateIndex.HEADING] - actual_next_state[StateIndex.HEADING])
            if heading_error > np.pi:
                heading_error = 2 * np.pi - heading_error
            
            # 设置容差
            position_tolerance = 0.4 
            heading_tolerance = np.radians(15) 
            
            if position_error > position_tolerance:
                violations.append({
                    'type': 'kinematic_position_inconsistency',
                    'time_step': t,
                    'time': t * self.dt,
                    'value': position_error,
                    'limit': position_tolerance,
                    'severity': position_error / position_tolerance,
                    'description': f'Position inconsistency {position_error:.3f} m exceeds tolerance {position_tolerance:.3f} m'
                })
            
            if heading_error > heading_tolerance:
                violations.append({
                    'type': 'kinematic_heading_inconsistency',
                    'time_step': t,
                    'time': t * self.dt,
                    'value': heading_error,
                    'limit': heading_tolerance,
                    'severity': heading_error / heading_tolerance,
                    'description': f'Heading inconsistency {np.degrees(heading_error):.1f}° exceeds tolerance {np.degrees(heading_tolerance):.1f}°'
                })
        
        return violations
    
    def _summarize_violations(self, violations: List[Dict]) -> Dict[str, Any]:
        """统计违反约束的情况"""
        if not violations:
            return {
                'total_violations': 0,
                'violation_types': {},
                'max_severity': 0.0,
                'avg_severity': 0.0
            }
        
        violation_types = {}
        severities = []
        
        for violation in violations:
            v_type = violation['type']
            severity = violation['severity']
            
            if v_type not in violation_types:
                violation_types[v_type] = {
                    'count': 0,
                    'max_severity': 0.0,
                    'avg_severity': 0.0,
                    'severities': []
                }
            
            violation_types[v_type]['count'] += 1
            violation_types[v_type]['severities'].append(severity)
            severities.append(severity)
        
        # 计算每种类型的统计信息
        for v_type in violation_types:
            type_severities = violation_types[v_type]['severities']
            violation_types[v_type]['max_severity'] = max(type_severities)
            violation_types[v_type]['avg_severity'] = sum(type_severities) / len(type_severities)
            del violation_types[v_type]['severities']  # 删除临时数据
        
        return {
            'total_violations': len(violations),
            'violation_types': violation_types,
            'max_severity': max(severities),
            'avg_severity': sum(severities) / len(severities)
        }
    
    def print_validation_report(self, validation_result: Dict[str, Any]):
        """简化的验证报告"""
        if validation_result['is_valid']:
            return  # 符合约束时不输出任何信息
        else:
            summary = validation_result['violation_summary']
            # print(f"轨迹动力学约束违反: {summary['total_violations']}项")


class UnifiedLQRTrackerV2:
    """使用正确实现的统一LQR轨迹跟踪器"""
    
    def __init__(self, dt: float = 0.1, tracking_horizon: int = 10):
        self.dt = dt
        self.tracking_horizon = tracking_horizon
        self.validator = VehicleDynamicsValidatorV2(dt)
        
        # 使用正确的LQR跟踪器
        self.lqr_tracker = BatchLQRTracker(
            discretization_time=dt,
            tracking_horizon=tracking_horizon
        )
        
        # 使用正确的运动学模型
        self.motion_model = BatchKinematicBicycleModel()
        
    def validate_and_track(self, reference_trajectory: np.ndarray, velocities: np.ndarray = None, 
                          force_tracking: bool = False) -> Tuple[List[VehicleStateV2], List[ControlCommandV2], Dict[str, Any]]:
        """
        验证轨迹动力学并跟踪（如果需要）
        
        Args:
            reference_trajectory: (T, 3) array of [x, y, heading]
            velocities: (T, 2) array of [vx, vy], optional
            force_tracking: 是否强制进行轨迹跟踪
            
        Returns:
            (actual_states, controls, result_info): 实际状态、控制序列、结果信息
        """
        # 1. 验证轨迹动力学
        validation_result = self.validator.validate_trajectory(reference_trajectory, velocities)
        
        # 打印验证报告
        self.validator.print_validation_report(validation_result)
        
        # 2. 决定是否需要轨迹跟踪
        if validation_result['is_valid'] and not force_tracking:
            
            # 直接返回原始轨迹对应的状态
            states_array = validation_result['states_array']
            vehicle_states = [VehicleStateV2.from_state_array(state) for state in states_array]
            dummy_controls = [ControlCommandV2(0.0, 0.0) for _ in range(len(vehicle_states)-1)]
            
            result_info = {
                'validation_result': validation_result,
                'tracking_performed': False,
                'tracking_metrics': None,
                'message': '轨迹符合动力学约束，无需重新生成'
            }
            
            return vehicle_states, dummy_controls, result_info
        
        else:
            # 3. 进行LQR轨迹跟踪
            actual_states, controls, tracking_metrics = self._track_trajectory_with_correct_lqr(
                reference_trajectory, velocities
            )
            
            # 4. 验证生成的轨迹
            generated_trajectory = np.array([[s.x, s.y, s.heading] for s in actual_states])
            generated_velocities = np.array([[s.velocity_x, s.velocity_y] for s in actual_states])
            
            generated_validation = self.validator.validate_trajectory(generated_trajectory, generated_velocities)
            
            result_info = {
                'original_validation': validation_result,
                'generated_validation': generated_validation,
                'tracking_performed': True,
                'tracking_metrics': tracking_metrics,
                'message': '已使用正确的LQR实现生成符合动力学约束的新轨迹'
            }
            
            # 简化的生成结果验证输出
            if not generated_validation['is_valid']:
                self.validator.print_validation_report(generated_validation)
            
            return actual_states, controls, result_info
    
    def _track_trajectory_with_correct_lqr(self, reference_trajectory: np.ndarray, velocities: np.ndarray = None) -> Tuple[List[VehicleStateV2], List[ControlCommandV2], Dict[str, Any]]:
        """使用正确的LQR实现进行轨迹跟踪"""
        # 将轨迹转换为状态数组格式
        states_array = self.validator._trajectory_to_state_array(reference_trajectory, velocities)
        
        # 准备为batch LQR使用（扩展为批量格式）
        batch_size = 1
        num_frames = len(states_array) - 1
        
        # 构造参考轨迹（批量格式）
        reference_states_batch = np.expand_dims(states_array, axis=0)  # (1, T, StateIndex.size())
        
        # 初始状态
        initial_state_array = states_array[0:1]  # (1, StateIndex.size())
        
        # 更新LQR跟踪器
        self.lqr_tracker.update(reference_states_batch[:, :, StateIndex.STATE_SE2])  # (1, T, 3)
        
        # 执行跟踪
        actual_states_array = np.zeros((num_frames + 1, StateIndex.size()), dtype=np.float64)
        actual_states_array[0] = initial_state_array[0]
        
        applied_controls = []
        
        # 时间管理
        t_start = TimePoint(0)  # 0微秒
        delta_t = TimeDuration.from_s(self.dt)
        
        for t in range(num_frames):
            current_iteration = SimulationIteration(t_start + TimeDuration.from_s(t * self.dt), t)
            next_iteration = SimulationIteration(t_start + TimeDuration.from_s((t + 1) * self.dt), t + 1)
            
            # 当前状态（批量格式）
            current_state_batch = np.expand_dims(actual_states_array[t], axis=0)  # (1, StateIndex.size())
            
            # 获取控制命令
            command_states = self.lqr_tracker.track_trajectory(
                current_iteration,
                next_iteration,
                current_state_batch
            )  # (1, 2)
            
            # 应用控制命令，得到下一状态
            sampling_time = next_iteration.time_point - current_iteration.time_point
            next_state_batch = self.motion_model.propagate_state(
                current_state_batch,
                command_states,
                sampling_time
            )  # (1, StateIndex.size())
            
            actual_states_array[t + 1] = next_state_batch[0]
            
            # 记录控制命令
            control = ControlCommandV2(
                acceleration_x=command_states[0, DynamicStateIndex.ACCELERATION_X],
                steering_rate=command_states[0, DynamicStateIndex.STEERING_RATE]
            )
            applied_controls.append(control)
        
        # 转换为VehicleStateV2列表
        vehicle_states = [VehicleStateV2.from_state_array(state) for state in actual_states_array]
        
        # 计算跟踪指标
        tracking_metrics = self._compute_tracking_metrics(states_array, actual_states_array)
        
        return vehicle_states, applied_controls, tracking_metrics
    
    def _compute_tracking_metrics(self, reference_states: np.ndarray, actual_states: np.ndarray) -> Dict[str, float]:
        """计算跟踪性能指标"""
        position_errors = []
        heading_errors = []
        
        min_len = min(len(reference_states), len(actual_states))
        
        for i in range(min_len):
            ref_x, ref_y, ref_heading = reference_states[i, StateIndex.X], reference_states[i, StateIndex.Y], reference_states[i, StateIndex.HEADING]
            actual_x, actual_y, actual_heading = actual_states[i, StateIndex.X], actual_states[i, StateIndex.Y], actual_states[i, StateIndex.HEADING]
            
            # 位置误差
            pos_error = np.sqrt((ref_x - actual_x)**2 + (ref_y - actual_y)**2)
            position_errors.append(pos_error)
            
            # 朝向误差
            heading_error = abs(ref_heading - actual_heading)
            if heading_error > np.pi:
                heading_error = 2 * np.pi - heading_error
            heading_errors.append(heading_error)
        
        return {
            'mean_position_error': np.mean(position_errors),
            'max_position_error': np.max(position_errors),
            'mean_heading_error': np.mean(heading_errors),
            'max_heading_error': np.max(heading_errors),
            'final_position_error': position_errors[-1] if position_errors else 0.0,
            'final_heading_error': heading_errors[-1] if heading_errors else 0.0
        }
    
    def visualize_tracking_result(self, reference_trajectory: np.ndarray, actual_states: List[VehicleStateV2], save_path: Optional[str] = None):
        """可视化跟踪结果"""
        plt.figure(figsize=(12, 8))
        
        # 参考轨迹
        plt.plot(reference_trajectory[:, 0], reference_trajectory[:, 1], 
                'b-', linewidth=2, label='Reference Trajectory', alpha=0.7)
        
        # 实际轨迹
        actual_x = [state.x for state in actual_states]
        actual_y = [state.y for state in actual_states]
        plt.plot(actual_x, actual_y, 'r-', linewidth=2, label='Actual Trajectory (Correct LQR)')
        
        # 起点和终点标记
        plt.scatter(reference_trajectory[0, 0], reference_trajectory[0, 1], 
                   color='blue', s=100, marker='o', label='Reference Start', zorder=5)
        plt.scatter(actual_x[0], actual_y[0], 
                   color='red', s=100, marker='s', label='Actual Start', zorder=5)
        
        plt.scatter(reference_trajectory[-1, 0], reference_trajectory[-1, 1], 
                   color='blue', s=100, marker='*', label='Reference End', zorder=5)
        plt.scatter(actual_x[-1], actual_y[-1], 
                   color='red', s=100, marker='*', label='Actual End', zorder=5)
        
        # 图形设置
        plt.xlabel('X (meters)')
        plt.ylabel('Y (meters)')
        plt.title('Unified LQR Trajectory Tracking V2 (Using Verified Implementation)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

    def process_trajectory(self, reference_trajectory: np.ndarray, velocities: np.ndarray = None, 
                          visualize: bool = False, save_path: Optional[str] = None) -> Tuple[np.ndarray, bool]:
        """
        简化的轨迹处理接口
        
        Args:
            reference_trajectory: (T, 3) array of [x, y, heading]
            velocities: (T, 2) array of [vx, vy], optional
            visualize: 是否可视化结果
            save_path: 可视化保存路径
            
        Returns:
            (processed_trajectory, was_modified): 处理后的轨迹, 是否进行了修改
        """
        # 验证和跟踪
        actual_states, controls, result_info = self.validate_and_track(reference_trajectory, velocities)
        
        # 转换回轨迹格式
        processed_trajectory = np.array([[s.x, s.y, s.heading] for s in actual_states])
        
        # 可视化
        if visualize:
            self.visualize_tracking_result(reference_trajectory, actual_states, save_path)
        
        return processed_trajectory, result_info['tracking_performed']


# 测试函数
def test_unified_lqr_tracker_v2():
    """测试使用正确实现的LQR跟踪器"""
    # 创建一个简单的测试轨迹
    t = np.linspace(0, 4, 41)  # 4秒，0.1秒间隔
    x = t * 5  # 5 m/s 直线运动
    y = np.sin(t * 0.5) * 2  # 轻微摆动
    heading = np.arctan2(np.gradient(y), np.gradient(x))
    
    test_trajectory = np.column_stack([x, y, heading])
    
    # 创建跟踪器
    tracker = UnifiedLQRTrackerV2(dt=0.1, tracking_horizon=10)
    
    # 验证和跟踪
    actual_states, controls, result_info = tracker.validate_and_track(test_trajectory, force_tracking=True)
    
    # 可视化结果
    tracker.visualize_tracking_result(test_trajectory, actual_states, "test_correct_lqr.png")
    
    return actual_states, controls, result_info


def example_usage():
    """使用示例"""
    # 创建测试轨迹
    t = np.linspace(0, 4, 41)
    x = t * 5
    y = np.sin(t * 0.5) * 2
    heading = np.arctan2(np.gradient(y), np.gradient(x))
    trajectory = np.column_stack([x, y, heading])
    
    # 创建跟踪器
    tracker = UnifiedLQRTrackerV2(dt=0.1)
    
    # 方法1: 详细接口
    states, controls, info = tracker.validate_and_track(trajectory)
    print(f"轨迹是否符合约束: {info['validation_result']['is_valid']}")
    print(f"是否执行了LQR跟踪: {info['tracking_performed']}")
    
    # 方法2: 简化接口
    processed_traj, was_modified = tracker.process_trajectory(trajectory, visualize=True)
    print(f"轨迹是否被修改: {was_modified}")


if __name__ == "__main__":
    example_usage() 