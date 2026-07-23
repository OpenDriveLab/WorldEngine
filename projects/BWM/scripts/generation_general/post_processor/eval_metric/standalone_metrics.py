import numpy as np
import numpy.typing as npt
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from shapely.geometry import Point, Polygon, LineString
from shapely import creation
import copy

@dataclass
class ObjectTrack:
    """单个对象的轨迹信息"""
    object_id: int
    object_type: str  # 'vehicle', 'pedestrian', 'cyclist', etc.
    positions: npt.NDArray[np.float64]  # shape: (num_timesteps, 2) [x, y]
    headings: npt.NDArray[np.float64]   # shape: (num_timesteps,) [rad]
    velocities: npt.NDArray[np.float64] # shape: (num_timesteps, 2) [vx, vy]
    dimensions: Tuple[float, float]     # (length, width)
    valid_mask: npt.NDArray[np.bool_]   # shape: (num_timesteps,)

@dataclass
class EgoTrajectory:
    """Ego车辆的轨迹信息"""
    positions: npt.NDArray[np.float64]  # shape: (num_timesteps, 2) [x, y]
    headings: npt.NDArray[np.float64]   # shape: (num_timesteps,) [rad]
    velocities: npt.NDArray[np.float64] # shape: (num_timesteps, 2) [vx, vy]
    dimensions: Tuple[float, float]     # (length, width)
    valid_mask: npt.NDArray[np.bool_]   # shape: (num_timesteps,)

@dataclass
class AgentTrajectory:
    """通用Agent轨迹信息，可以是任意agent"""
    agent_id: Union[int, str]           # agent ID或token
    agent_type: str                     # 'ego', 'vehicle', 'pedestrian', 'cyclist', etc.
    positions: npt.NDArray[np.float64]  # shape: (num_timesteps, 2) [x, y]
    headings: npt.NDArray[np.float64]   # shape: (num_timesteps,) [rad]
    velocities: npt.NDArray[np.float64] # shape: (num_timesteps, 2) [vx, vy]
    dimensions: Tuple[float, float]     # (length, width)
    valid_mask: npt.NDArray[np.bool_]   # shape: (num_timesteps,)

@dataclass
class MapInfo:
    """地图信息"""
    drivable_areas: List[Polygon]       # 可驾驶区域多边形列表
    lane_boundaries: List[LineString]   # 车道边界线列表
    centerlines: List[LineString]       # 中心线列表

class CollisionType:
    """碰撞类型枚举"""
    NO_COLLISION = "no_collision"
    ACTIVE_FRONT_COLLISION = "active_front_collision"
    ACTIVE_LATERAL_COLLISION = "active_lateral_collision"
    STOPPED_TRACK_COLLISION = "stopped_track_collision"

class StandaloneMetricsCalculator:
    """独立的指标计算器"""
    
    def __init__(self, 
                 stopped_speed_threshold: float = 0.005,  # m/s
                 agent_types: List[str] = None):
        """
        初始化指标计算器
        
        Args:
            stopped_speed_threshold: 判断车辆是否停止的速度阈值
            agent_types: 被认为是代理的对象类型列表
        """
        self.stopped_speed_threshold = stopped_speed_threshold
        self.agent_types = agent_types or ['vehicle', 'cyclist', 'motorcyclist']
    
    def find_continuous_valid_segments(self, valid_mask: np.ndarray, min_length: int = 3) -> List[Tuple[int, int]]:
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
        
        for i, is_valid in enumerate(valid_mask):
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
    
    def calculate_nc_metric_for_agent_segmented(self, 
                                              target_agent: AgentTrajectory,
                                              other_tracks: List[ObjectTrack],
                                              **kwargs) -> Tuple[float, Dict]:
        """
        为指定agent计算NC指标（基于连续valid段）
        
        Args:
            target_agent: 目标agent轨迹
            other_tracks: 其他对象轨迹列表
            
        Returns:
            Tuple[float, Dict]: (NC评分, 详细信息)
        """
        # 找到target agent的连续valid段
        valid_segments = self.find_continuous_valid_segments(target_agent.valid_mask)
        
        if not valid_segments:
            return 0.0, {
                'has_collision': False,
                'collision_time': None,
                'collision_type': CollisionType.NO_COLLISION,
                'collided_object_id': None,
                'collision_info': [],
                'target_agent_id': target_agent.agent_id,
                'error': 'no_valid_segments',
                'segments_info': []
            }
        
        # 为每个段单独计算NC
        segment_results = []
        overall_collision_info = []
        overall_has_collision = False
        overall_nc_score = 1.0
        first_collision_time = None
        first_collision_type = CollisionType.NO_COLLISION
        first_collided_object_id = None
        
        for segment_idx, (start_idx, end_idx) in enumerate(valid_segments):
            segment_length = end_idx - start_idx
            
            # 提取段数据
            segment_positions = target_agent.positions[start_idx:end_idx]
            segment_headings = target_agent.headings[start_idx:end_idx]
            segment_velocities = target_agent.velocities[start_idx:end_idx]
            segment_valid = target_agent.valid_mask[start_idx:end_idx]
            
            # 创建段的AgentTrajectory
            segment_agent = AgentTrajectory(
                agent_id=target_agent.agent_id,
                agent_type=target_agent.agent_type,
                positions=segment_positions,
                headings=segment_headings,
                velocities=segment_velocities,
                dimensions=target_agent.dimensions,
                valid_mask=segment_valid
            )
            
            # 为该段创建对应的other_tracks
            segment_other_tracks = []
            for obj_track in other_tracks:
                if end_idx <= len(obj_track.positions):
                    segment_obj_positions = obj_track.positions[start_idx:end_idx]
                    segment_obj_headings = obj_track.headings[start_idx:end_idx]
                    segment_obj_velocities = obj_track.velocities[start_idx:end_idx]
                    segment_obj_valid = obj_track.valid_mask[start_idx:end_idx]
                    
                    segment_obj_track = ObjectTrack(
                        object_id=obj_track.object_id,
                        object_type=obj_track.object_type,
                        positions=segment_obj_positions,
                        headings=segment_obj_headings,
                        velocities=segment_obj_velocities,
                        dimensions=obj_track.dimensions,
                        valid_mask=segment_obj_valid
                    )
                    segment_other_tracks.append(segment_obj_track)
            
            # 对该段计算NC
            segment_nc_score, segment_collision_details = self.calculate_nc_metric_for_agent_basic(
                segment_agent, segment_other_tracks
            )
            
            # 调整碰撞时间索引到全局时间
            if segment_collision_details['collision_info']:
                for collision in segment_collision_details['collision_info']:
                    collision['time'] += start_idx
                    collision['segment_idx'] = segment_idx
                
                overall_collision_info.extend(segment_collision_details['collision_info'])
                
                if segment_collision_details['has_collision']:
                    overall_has_collision = True
                    if first_collision_time is None:
                        first_collision_time = segment_collision_details['collision_time'] + start_idx
                        first_collision_type = segment_collision_details['collision_type']
                        first_collided_object_id = segment_collision_details['collided_object_id']
            
            # 更新总体NC评分（使用最低分）
            overall_nc_score = min(overall_nc_score, segment_nc_score)
            
            # 记录段信息
            segment_info = {
                'segment_idx': segment_idx,
                'start_idx': start_idx,
                'end_idx': end_idx,
                'length': segment_length,
                'nc_score': segment_nc_score,
                'has_collision': segment_collision_details['has_collision'],
                'collision_count': len(segment_collision_details['collision_info'])
            }
            segment_results.append(segment_info)
        
        return overall_nc_score, {
            'has_collision': overall_has_collision,
            'collision_time': first_collision_time,
            'collision_type': first_collision_type,
            'collided_object_id': first_collided_object_id,
            'collision_info': overall_collision_info,
            'target_agent_id': target_agent.agent_id,
            'segments_info': segment_results,
            'total_segments': len(valid_segments),
            'method': 'segmented'
        }
    
    def calculate_dac_metric_for_agent_segmented(self,
                                               target_agent: AgentTrajectory,
                                               map_info: MapInfo,
                                               **kwargs) -> Tuple[float, Dict]:
        """
        为指定agent计算DAC指标（基于连续valid段）
        
        Args:
            target_agent: 目标agent轨迹
            map_info: 地图信息
            
        Returns:
            Tuple[float, Dict]: (DAC评分, 详细信息)
        """
        # 找到target agent的连续valid段
        valid_segments = self.find_continuous_valid_segments(target_agent.valid_mask)
        
        if not valid_segments:
            return 0.0, {
                'is_compliant': False,
                'violation_times': [],
                'violation_positions': [],
                'total_violation_time': 0.0,
                'target_agent_id': target_agent.agent_id,
                'error': 'no_valid_segments',
                'segments_info': []
            }
        
        if not map_info.drivable_areas:
            # 如果没有可驾驶区域信息，假设全部合规
            return 1.0, {
                'is_compliant': True,
                'violation_times': [],
                'violation_positions': [],
                'total_violation_time': 0.0,
                'target_agent_id': target_agent.agent_id,
                'segments_info': []
            }
        
        # 为每个段单独计算DAC
        segment_results = []
        overall_violation_times = []
        overall_violation_positions = []
        overall_is_compliant = True
        overall_dac_score = 1.0
        
        for segment_idx, (start_idx, end_idx) in enumerate(valid_segments):
            segment_length = end_idx - start_idx
            
            # 提取段数据
            segment_positions = target_agent.positions[start_idx:end_idx]
            segment_headings = target_agent.headings[start_idx:end_idx]
            segment_velocities = target_agent.velocities[start_idx:end_idx]
            segment_valid = target_agent.valid_mask[start_idx:end_idx]
            
            # 创建段的AgentTrajectory
            segment_agent = AgentTrajectory(
                agent_id=target_agent.agent_id,
                agent_type=target_agent.agent_type,
                positions=segment_positions,
                headings=segment_headings,
                velocities=segment_velocities,
                dimensions=target_agent.dimensions,
                valid_mask=segment_valid
            )
            
            # 对该段计算DAC
            segment_dac_score, segment_compliance_details = self.calculate_dac_metric_for_agent_basic(
                segment_agent, map_info
            )
            
            # 调整违规时间索引到全局时间
            if segment_compliance_details['violation_times']:
                adjusted_violation_times = [t + start_idx for t in segment_compliance_details['violation_times']]
                overall_violation_times.extend(adjusted_violation_times)
                overall_violation_positions.extend(segment_compliance_details['violation_positions'])
                
                if not segment_compliance_details['is_compliant']:
                    overall_is_compliant = False
            
            # 更新总体DAC评分（使用最低分）
            overall_dac_score = min(overall_dac_score, segment_dac_score)
            
            # 记录段信息
            segment_info = {
                'segment_idx': segment_idx,
                'start_idx': start_idx,
                'end_idx': end_idx,
                'length': segment_length,
                'dac_score': segment_dac_score,
                'is_compliant': segment_compliance_details['is_compliant'],
                'violation_count': len(segment_compliance_details['violation_times'])
            }
            segment_results.append(segment_info)
        
        return overall_dac_score, {
            'is_compliant': overall_is_compliant,
            'violation_times': overall_violation_times,
            'violation_positions': overall_violation_positions,
            'total_violation_time': len(overall_violation_times),
            'target_agent_id': target_agent.agent_id,
            'segments_info': segment_results,
            'total_segments': len(valid_segments),
            'method': 'segmented'
        }

    def calculate_nc_metric_for_agent_basic(self, 
                                          target_agent: AgentTrajectory,
                                          other_tracks: List[ObjectTrack],
                                          **kwargs) -> Tuple[float, Dict]:
        """
        为指定agent计算NC指标（基础版本，不进行分段）
        这是原来的calculate_nc_metric_for_agent方法
        """
        num_timesteps = len(target_agent.positions)
        nc_score = 1.0
        collision_details = {
            'has_collision': False,
            'collision_time': None,
            'collision_type': CollisionType.NO_COLLISION,
            'collided_object_id': None,
            'collision_info': [],
            'target_agent_id': target_agent.agent_id
        }
        
        # 为每个时间步生成目标agent的多边形
        agent_polygons = self._create_vehicle_polygons(
            target_agent.positions,
            target_agent.headings,
            target_agent.dimensions
        )
        
        # 检查每个时间步的碰撞
        collision_count = 0
        for t in range(num_timesteps):
            if not target_agent.valid_mask[t]:
                continue
                
            agent_polygon = agent_polygons[t]
            agent_speed = np.linalg.norm(target_agent.velocities[t])
            
            # 与每个对象检查碰撞
            for obj_track in other_tracks:
                if t >= len(obj_track.positions) or not obj_track.valid_mask[t]:
                    continue
                
                # 创建对象多边形
                obj_polygon = self._create_vehicle_polygon(
                    obj_track.positions[t],
                    obj_track.headings[t],
                    obj_track.dimensions
                )
                
                # 检查是否相交
                if agent_polygon.intersects(obj_polygon):
                    collision_count += 1
                    # 判断碰撞类型
                    collision_type = self._classify_collision_type(
                        target_agent.positions[t],
                        target_agent.headings[t],
                        target_agent.velocities[t],
                        obj_track.positions[t],
                        obj_track.headings[t],
                        obj_track.velocities[t],
                        obj_track.object_type
                    )
                    
                    # 判断是否是有责碰撞
                    is_at_fault = self._is_at_fault_collision(collision_type, obj_track.object_type)
                    
                    # 记录碰撞信息
                    collision_info = {
                        'time': t,
                        'object_id': obj_track.object_id,
                        'object_type': obj_track.object_type,
                        'collision_type': collision_type,
                        'agent_speed': agent_speed,
                        'object_speed': np.linalg.norm(obj_track.velocities[t]),
                        'is_at_fault': is_at_fault
                    }
                    collision_details['collision_info'].append(collision_info)
                    
                    # 只记录有责碰撞
                    if is_at_fault:
                        collision_details['has_collision'] = True
                        if collision_details['collision_time'] is None:
                            collision_details['collision_time'] = t
                            collision_details['collision_type'] = collision_type
                            collision_details['collided_object_id'] = obj_track.object_id
                        
                        # 更新NC评分 - 只有有责碰撞才会影响评分
                        if obj_track.object_type in self.agent_types:
                            nc_score = 0.0
                        else:
                            nc_score = min(nc_score, 0.5)
        
        return nc_score, collision_details

    def calculate_dac_metric_for_agent_basic(self,
                                           target_agent: AgentTrajectory,
                                           map_info: MapInfo,
                                           **kwargs) -> Tuple[float, Dict]:
        """
        为指定agent计算DAC指标（基础版本，不进行分段）
        这是原来的calculate_dac_metric_for_agent方法
        """
        num_timesteps = len(target_agent.positions)
        dac_score = 1.0
        compliance_details = {
            'is_compliant': True,
            'violation_times': [],
            'violation_positions': [],
            'total_violation_time': 0.0,
            'target_agent_id': target_agent.agent_id
        }
        
        # 创建所有可驾驶区域的联合多边形
        if not map_info.drivable_areas:
            # 如果没有可驾驶区域信息，假设全部合规
            return dac_score, compliance_details
        
        # 合并所有可驾驶区域
        from shapely.ops import unary_union
        drivable_union = unary_union(map_info.drivable_areas)
        
        # 检查每个时间步
        violation_count = 0
        
        for t in range(num_timesteps):
            if not target_agent.valid_mask[t]:
                continue
            
            # 创建目标agent在当前时间步的多边形
            agent_polygon = self._create_vehicle_polygon(
                target_agent.positions[t],
                target_agent.headings[t],
                target_agent.dimensions
            )
            
            # 检查是否在可驾驶区域内
            is_contained = drivable_union.contains(agent_polygon)
            is_intersecting = drivable_union.intersects(agent_polygon)
            
            if not is_contained:
                if not is_intersecting:
                    # 完全在可驾驶区域外
                    violation_count += 1
                    compliance_details['is_compliant'] = False
                    compliance_details['violation_times'].append(t)
                    compliance_details['violation_positions'].append(
                        target_agent.positions[t].copy()
                    )
                    dac_score = 0.0
                else:
                    # 部分违规，可以根据重叠程度调整评分
                    overlap_ratio = agent_polygon.intersection(drivable_union).area / agent_polygon.area
                    if overlap_ratio < 0.8:  # 如果重叠度小于80%，认为是违规
                        violation_count += 1
                        compliance_details['is_compliant'] = False
                        compliance_details['violation_times'].append(t)
                        compliance_details['violation_positions'].append(
                            target_agent.positions[t].copy()
                        )
                        dac_score = max(0.0, min(dac_score, overlap_ratio))
        
        # 计算违规时间
        compliance_details['total_violation_time'] = len(compliance_details['violation_times'])
        
        return dac_score, compliance_details

    def calculate_nc_metric_for_agent(self, 
                                    target_agent: AgentTrajectory,
                                    other_tracks: List[ObjectTrack],
                                    use_segmented: bool = True,
                                    **kwargs) -> Tuple[float, Dict]:
        """
        为指定agent计算No Collision (NC) 指标
        
        Args:
            target_agent: 目标agent轨迹
            other_tracks: 其他对象轨迹列表
            use_segmented: 是否使用分段计算方式
            
        Returns:
            Tuple[float, Dict]: (NC评分, 详细信息)
        """
        if use_segmented:
            return self.calculate_nc_metric_for_agent_segmented(target_agent, other_tracks, **kwargs)
        else:
            return self.calculate_nc_metric_for_agent_basic(target_agent, other_tracks, **kwargs)

    def calculate_dac_metric_for_agent(self,
                                     target_agent: AgentTrajectory,
                                     map_info: MapInfo,
                                     use_segmented: bool = True,
                                     **kwargs) -> Tuple[float, Dict]:
        """
        为指定agent计算Drivable Area Compliance (DAC) 指标
        
        Args:
            target_agent: 目标agent轨迹
            map_info: 地图信息
            use_segmented: 是否使用分段计算方式
            
        Returns:
            Tuple[float, Dict]: (DAC评分, 详细信息)
        """
        if use_segmented:
            return self.calculate_dac_metric_for_agent_segmented(target_agent, map_info, **kwargs)
        else:
            return self.calculate_dac_metric_for_agent_basic(target_agent, map_info, **kwargs)
    
    def calculate_nc_metric(self, 
                           ego_trajectory: EgoTrajectory,
                           object_tracks: List[ObjectTrack],
                           **kwargs) -> Tuple[float, Dict]:
        """
        计算No Collision (NC) 指标 (向后兼容)
        
        Args:
            ego_trajectory: ego车辆轨迹
            object_tracks: 其他对象轨迹列表
            
        Returns:
            Tuple[float, Dict]: (NC评分, 详细信息)
        """
        # 转换为AgentTrajectory格式
        target_agent = AgentTrajectory(
            agent_id='ego',
            agent_type='ego',
            positions=ego_trajectory.positions,
            headings=ego_trajectory.headings,
            velocities=ego_trajectory.velocities,
            dimensions=ego_trajectory.dimensions,
            valid_mask=ego_trajectory.valid_mask
        )
        
        return self.calculate_nc_metric_for_agent(target_agent, object_tracks, **kwargs)
    
    def calculate_dac_metric(self,
                            ego_trajectory: EgoTrajectory,
                            map_info: MapInfo,
                            **kwargs) -> Tuple[float, Dict]:
        """
        计算Drivable Area Compliance (DAC) 指标 (向后兼容)
        
        Args:
            ego_trajectory: ego车辆轨迹
            map_info: 地图信息
            
        Returns:
            Tuple[float, Dict]: (DAC评分, 详细信息)
        """
        # 转换为AgentTrajectory格式
        target_agent = AgentTrajectory(
            agent_id='ego',
            agent_type='ego',
            positions=ego_trajectory.positions,
            headings=ego_trajectory.headings,
            velocities=ego_trajectory.velocities,
            dimensions=ego_trajectory.dimensions,
            valid_mask=ego_trajectory.valid_mask
        )
        
        return self.calculate_dac_metric_for_agent(target_agent, map_info, **kwargs)
    
    def _create_vehicle_polygons(self,
                               positions: npt.NDArray[np.float64],
                               headings: npt.NDArray[np.float64],
                               dimensions: Tuple[float, float]) -> List[Polygon]:
        """为所有时间步创建车辆多边形"""
        polygons = []
        for i in range(len(positions)):
            polygon = self._create_vehicle_polygon(positions[i], headings[i], dimensions)
            polygons.append(polygon)
        return polygons
    
    def _create_vehicle_polygon(self,
                              position: npt.NDArray[np.float64],
                              heading: float,
                              dimensions: Tuple[float, float]) -> Polygon:
        """创建单个车辆的多边形表示"""
        length, width = dimensions
        
        # 车辆角点（相对于车辆中心）
        corners = np.array([
            [length/2, width/2],    # 右前
            [-length/2, width/2],   # 右后
            [-length/2, -width/2],  # 左后
            [length/2, -width/2]    # 左前
        ])
        
        # 旋转矩阵
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        rotation_matrix = np.array([
            [cos_h, -sin_h],
            [sin_h, cos_h]
        ])
        
        # 旋转并平移
        rotated_corners = corners @ rotation_matrix.T
        world_corners = rotated_corners + position
        
        return Polygon(world_corners)
    
    def _classify_collision_type(self,
                                ego_pos: npt.NDArray[np.float64],
                                ego_heading: float,
                                ego_vel: npt.NDArray[np.float64],
                                obj_pos: npt.NDArray[np.float64],
                                obj_heading: float,
                                obj_vel: npt.NDArray[np.float64],
                                obj_type: str) -> str:
        """分类碰撞类型"""
        
        # 计算相对位置
        relative_pos = obj_pos - ego_pos
        
        # 转换到ego车辆坐标系
        cos_h, sin_h = np.cos(ego_heading), np.sin(ego_heading)
        local_x = relative_pos[0] * cos_h + relative_pos[1] * sin_h
        local_y = -relative_pos[0] * sin_h + relative_pos[1] * cos_h
        
        # 计算速度
        ego_speed = np.linalg.norm(ego_vel)
        obj_speed = np.linalg.norm(obj_vel)
        
        # 判断对象是否停止
        if obj_speed < self.stopped_speed_threshold:
            return CollisionType.STOPPED_TRACK_COLLISION
        
        # 判断是否前方碰撞
        if local_x > 0:  # 对象在ego前方
            return CollisionType.ACTIVE_FRONT_COLLISION
        else:  # 侧面碰撞
            return CollisionType.ACTIVE_LATERAL_COLLISION
    
    def _is_at_fault_collision(self, collision_type: str, obj_type: str) -> bool:
        """判断是否为at-fault碰撞"""
        if collision_type in [CollisionType.ACTIVE_FRONT_COLLISION, 
                            CollisionType.STOPPED_TRACK_COLLISION]:
            return True
        return False

# 便利函数
def calculate_metrics_from_scenario(ego_trajectory: EgoTrajectory,
                                  object_tracks: List[ObjectTrack],
                                  map_info: MapInfo,
                                  **kwargs) -> Dict[str, Tuple[float, Dict]]:
    """
    从scenario数据计算NC和DAC指标 (向后兼容)
    
    Args:
        ego_trajectory: ego车辆轨迹
        object_tracks: 其他对象轨迹列表
        map_info: 地图信息
        
    Returns:
        Dict: {'NC': (score, details), 'DAC': (score, details)}
    """
    calculator = StandaloneMetricsCalculator(**kwargs)
    
    nc_score, nc_details = calculator.calculate_nc_metric(ego_trajectory, object_tracks)
    dac_score, dac_details = calculator.calculate_dac_metric(ego_trajectory, map_info)
    
    return {
        'NC': (nc_score, nc_details),
        'DAC': (dac_score, dac_details)
    }


def calculate_metrics_for_agent(target_agent: AgentTrajectory,
                              other_tracks: List[ObjectTrack],
                              map_info: MapInfo,
                              use_segmented: bool = True,
                              **kwargs) -> Dict[str, Tuple[float, Dict]]:
    """
    计算指定agent的NC和DAC指标
    
    Args:
        target_agent: 目标agent轨迹
        other_tracks: 其他对象轨迹列表
        map_info: 地图信息
        use_segmented: 是否使用分段计算方式（推荐）
        
    Returns:
        Dict[str, Tuple[float, Dict]]: 包含NC和DAC指标的字典
    """
    calculator = StandaloneMetricsCalculator()
    
    nc_score, nc_details = calculator.calculate_nc_metric_for_agent(
        target_agent, other_tracks, use_segmented=use_segmented, **kwargs)
    dac_score, dac_details = calculator.calculate_dac_metric_for_agent(
        target_agent, map_info, use_segmented=use_segmented, **kwargs)
    
    return {
        'NC': (nc_score, nc_details),
        'DAC': (dac_score, dac_details)
    }


def find_agent_by_token(all_tracks: List[ObjectTrack], 
                       ego_trajectory: EgoTrajectory, 
                       agent_token: Union[int, str]) -> Tuple[Optional[AgentTrajectory], List[ObjectTrack]]:
    """
    根据agent token找到指定agent并返回其轨迹和剩余tracks
    
    Args:
        all_tracks: 所有对象轨迹列表
        ego_trajectory: ego车辆轨迹
        agent_token: agent ID或token，'ego'表示ego车辆
        
    Returns:
        Tuple[Optional[AgentTrajectory], List[ObjectTrack]]: (目标agent轨迹, 其他tracks)
    """
    # 如果是'ego'或者没找到对应的track，返回ego作为目标agent
    if agent_token == 'ego':
        target_agent = AgentTrajectory(
            agent_id='ego',
            agent_type='ego',
            positions=ego_trajectory.positions,
            headings=ego_trajectory.headings,
            velocities=ego_trajectory.velocities,
            dimensions=ego_trajectory.dimensions,
            valid_mask=ego_trajectory.valid_mask
        )
        return target_agent, all_tracks
    
    # 寻找指定的agent
    target_track = None
    other_tracks = []
    
    for track in all_tracks:
        # 支持通过object_id或转换为字符串匹配
        if (track.object_id == agent_token or 
            str(track.object_id) == str(agent_token)):
            target_track = track
        else:
            other_tracks.append(track)
    
    if target_track is None:
        # 如果找不到指定agent，返回ego作为默认
        print(f"Warning: Agent token '{agent_token}' not found, using ego as default")
        target_agent = AgentTrajectory(
            agent_id='ego',
            agent_type='ego',
            positions=ego_trajectory.positions,
            headings=ego_trajectory.headings,
            velocities=ego_trajectory.velocities,
            dimensions=ego_trajectory.dimensions,
            valid_mask=ego_trajectory.valid_mask
        )
        return target_agent, all_tracks
    
    # 将找到的track转换为AgentTrajectory
    target_agent = AgentTrajectory(
        agent_id=target_track.object_id,
        agent_type=target_track.object_type,
        positions=target_track.positions,
        headings=target_track.headings,
        velocities=target_track.velocities,
        dimensions=target_track.dimensions,
        valid_mask=target_track.valid_mask
    )
    
    return target_agent, other_tracks 
