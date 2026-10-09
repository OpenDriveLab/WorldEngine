#!/usr/bin/env python3
"""
数据转换工具

将scenario description格式转换为NC/DAC指标计算所需的数据结构
专门处理自定义的scenario description格式
"""

import numpy as np
from typing import Dict, List, Any, Union, Optional
from shapely.geometry import Polygon, LineString, shape
from shapely.affinity import translate
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
try:
    from post_processor.eval_metric.standalone_metrics import EgoTrajectory, ObjectTrack, MapInfo, AgentTrajectory
except ImportError:
    from standalone_metrics import EgoTrajectory, ObjectTrack, MapInfo, AgentTrajectory

class ScenarioDataConverter:
    """Scenario数据转换器 - 专门处理scenario description格式"""
    
    @staticmethod
    def from_scenario_description(scenario_description: Dict[str, Any]) -> tuple:
        """
        从scenario description格式转换数据
        
        Args:
            scenario_description: scenario description格式的数据，包含:
                - object_track: 对象轨迹数据
                - map_features: 地图特征数据
                - metadata: 包含坐标变换信息
                
        Returns:
            tuple: (ego_trajectory, object_tracks, map_info)
        """
        # 提取数据
        object_tracks_data = scenario_description['object_track']
        map_features_data = scenario_description.get('map_features', {})
        metadata = scenario_description.get('metadata', {})

        # data_converter.py 中，轨迹坐标和地图坐标均已减去 original_center，
        # 统一为 ego-local 坐标系，无需额外变换。
        # (ego_position = global - original_center, map = normalize_to_ego_center = global - original_center)
        ego_trajectory = ScenarioDataConverter._convert_ego_trajectory(
            object_tracks_data['ego'], coord_offset=None)

        object_tracks = ScenarioDataConverter._convert_object_tracks(
            object_tracks_data, coord_offset=None)

        map_info = ScenarioDataConverter._convert_map_features(map_features_data, coord_offset=None)
        if "drivable_area" in metadata:
            # Native drivable geometry is authoritative. Unioning it with legacy
            # lane outlines could fill holes or reintroduce approximate road edges.
            map_info.drivable_areas = ScenarioDataConverter._convert_drivable_area(metadata)

        # 坐标系诊断日志
        if len(ego_trajectory.positions) > 0:
            pos = ego_trajectory.positions
            valid = ego_trajectory.valid_mask
            valid_pos = pos[valid] if valid.any() else pos
            ep0 = pos[0]
            print(f"[DEBUG] ego pos[0]: ({ep0[0]:.2f}, {ep0[1]:.2f})")
            print(f"[DEBUG] ego traj range: x=[{valid_pos[:,0].min():.1f}, {valid_pos[:,0].max():.1f}]  y=[{valid_pos[:,1].min():.1f}, {valid_pos[:,1].max():.1f}]")
            print(f"[DEBUG] ego valid frames: {valid.sum()}/{len(valid)}")
        if map_info.drivable_areas:
            from shapely.ops import unary_union
            all_bounds = [p.bounds for p in map_info.drivable_areas if not p.is_empty]
            if all_bounds:
                all_bounds = np.array(all_bounds)
                print(f"[DEBUG] drivable union bounds: x=[{all_bounds[:,0].min():.1f}, {all_bounds[:,2].max():.1f}]  y=[{all_bounds[:,1].min():.1f}, {all_bounds[:,3].max():.1f}]")
            print(f"[DEBUG] drivable areas count: {len(map_info.drivable_areas)}")
        
        return ego_trajectory, object_tracks, map_info
    
    @staticmethod
    def _convert_ego_trajectory(ego_data: Dict[str, Any], coord_offset: np.ndarray = None) -> EgoTrajectory:
        """
        转换ego轨迹数据
        
        Args:
            ego_data: ego车辆数据，包含state和metadata
            
        Returns:
            EgoTrajectory: NC/DAC所需的ego轨迹格式
        """
        state = ego_data['state']
        
        # 提取位置信息 (取前2维作为2D位置)
        positions = np.array(state['position'].copy())
        if positions.shape[1] == 3:
            positions = positions[:, :2]  # 只取x, y坐标
        
        # convert to center coordinates
        headings = np.array(state['heading'].copy())
        rear_axle_to_center_dist = get_pacifica_parameters().rear_axle_to_center 
        center_offset_x = rear_axle_to_center_dist * np.cos(headings.squeeze())
        center_offset_y = rear_axle_to_center_dist * np.sin(headings.squeeze())
        positions[:, 0] += center_offset_x
        positions[:, 1] += center_offset_y
        
        original_pos_sample = positions[0] if len(positions) > 0 else None
        
        # coord_offset是-original_center，所以要转换到地图坐标系需要加上offset
        if coord_offset is not None and coord_offset.size >= 2:
            positions[:, 0] += coord_offset[0]
            positions[:, 1] += coord_offset[1]
        
        # 提取其他状态信息
        headings = np.array(state['heading'])
        velocities = np.array(state['velocity'])
        valid_mask = np.array(state['valid'], dtype=bool)
        
        # 提取车辆尺寸 (使用第一个有效帧的尺寸)
        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) > 0:
            first_valid_idx = valid_indices[0]
            length = float(state['length'][first_valid_idx])
            width = float(state['width'][first_valid_idx])
            dimensions = (length, width)
        else:
            # 如果没有有效帧，使用默认尺寸
            dimensions = (4.5, 2.0)
        
        ego_trajectory = EgoTrajectory(
            positions=positions,
            headings=headings,
            velocities=velocities,
            dimensions=dimensions,
            valid_mask=valid_mask
        )
        
        return ego_trajectory
    
    @staticmethod
    def _convert_object_tracks(object_tracks_data: Dict[str, Dict[str, Any]], coord_offset: np.ndarray = None) -> List[ObjectTrack]:
        """
        转换对象轨迹数据
        
        Args:
            object_tracks_data: 包含所有对象轨迹的字典
            
        Returns:
            List[ObjectTrack]: NC/DAC所需的对象轨迹格式列表
        """
        object_tracks = []
        
        for track_id, track_data in object_tracks_data.items():
            # 跳过ego车辆
            if track_id == 'ego':
                continue
                
            state = track_data['state']
            metadata = track_data['metadata']
            
            # 提取位置信息 (取前2维作为2D位置)
            positions = np.array(state['position'])
            if positions.shape[1] == 3:
                positions = positions[:, :2]  # 只取x, y坐标
            
            # 应用坐标偏移，将全局坐标转换到地图坐标系 (与地图特征一致)
            if coord_offset is not None and coord_offset.size >= 2:
                positions[:, 0] += coord_offset[0]
                positions[:, 1] += coord_offset[1]
            
            # 提取其他状态信息
            headings = np.array(state['heading'])
            velocities = np.array(state['velocity'])
            valid_mask = np.array(state['valid'], dtype=bool)
            
            # 提取车辆尺寸 (使用第一个有效帧的尺寸)
            valid_indices = np.where(valid_mask)[0]
            if len(valid_indices) > 0:
                first_valid_idx = valid_indices[0]
                length = float(state['length'][first_valid_idx])
                width = float(state['width'][first_valid_idx])
                dimensions = (length, width)
            else:
                # 如果没有有效帧，使用默认尺寸
                object_type = track_data['type'].upper()
                dimensions = ScenarioDataConverter._get_default_dimensions(object_type)
            
            # 创建ObjectTrack
            object_track = ObjectTrack(
                object_id=metadata['object_id'],
                object_type=track_data['type'].lower(),
                positions=positions,
                headings=headings,
                velocities=velocities,
                dimensions=dimensions,
                valid_mask=valid_mask
            )
            object_tracks.append(object_track)
        
        return object_tracks
    
    @staticmethod
    def _convert_drivable_area(metadata: Dict[str, Any]) -> List[Polygon]:
        """Align serialized global nuPlan polygons with the scenario's local tracks."""
        payload = metadata["drivable_area"]
        if payload.get("coordinate_system") != "global":
            raise ValueError("Expected global coordinates for drivable-area geometry")
        geometry = shape(payload["geometry"])
        if geometry.is_empty or geometry.geom_type not in ("Polygon", "MultiPolygon") or not geometry.is_valid:
            raise ValueError("Expected non-empty valid drivable-area polygons")
        offset = np.asarray(metadata["old_origin_in_current_coordinate"])
        geometry = translate(geometry, xoff=offset[0], yoff=offset[1])
        return [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)

    @staticmethod
    def _convert_map_features(map_features: Dict[str, Any], coord_offset: np.ndarray = None) -> MapInfo:
        """
        转换地图特征数据 - 处理extract_map_features返回的扁平字典结构
        
        Args:
            map_features: 地图特征数据，格式为 {feature_id: feature_data}
            其中feature_data包含 'type' 和几何信息 ('polyline' 或 'polygon')
            
        Returns:
            MapInfo: NC/DAC所需的地图信息格式
        """
        drivable_areas = []
        lane_boundaries = []
        centerlines = []
        
        # 导入WorldEngineObjectType以便类型判断
        try:
            from ..utils.nuplan_utils import WorldEngineObjectType
        except ImportError:
            # 如果导入失败，定义基本的类型常量
            class WorldEngineObjectType:
                LANE_SURFACE_STREET = "LANE_SURFACE_STREET"
                LANE_SURFACE_UNSTRUCTURE = "LANE_SURFACE_UNSTRUCTURE"
                LINE_BROKEN_SINGLE_WHITE = "LINE_BROKEN_SINGLE_WHITE"
                LINE_SOLID_SINGLE_WHITE = "LINE_SOLID_SINGLE_WHITE"
                BOUNDARY_SIDEWALK = "BOUNDARY_SIDEWALK"
                CROSSWALK = "CROSSWALK"
                ROADBLOCK = "ROADBLOCK"
                ROADBLOCK_CONNECTOR = "ROADBLOCK_CONNECTOR"
                INTERSECTION = "INTERSECTION"
                CARPARK_AREA = "CARPARK_AREA"
                GENERIC_DRIVABLE_AREA = "GENERIC_DRIVABLE_AREA"
        
        # 遍历所有地图特征
        feature_type_counts = {}
        
        for feature_id, feature_data in map_features.items():
            if not isinstance(feature_data, dict) or 'type' not in feature_data:
                continue
                
            feature_type = feature_data['type']
            feature_type_counts[feature_type] = feature_type_counts.get(feature_type, 0) + 1
            
            # 处理车道 - 提取中心线和可驾驶区域
            if feature_type in [WorldEngineObjectType.LANE_SURFACE_STREET,
                               WorldEngineObjectType.LANE_SURFACE_UNSTRUCTURE]:
                # 中心线
                if 'polyline' in feature_data and len(feature_data['polyline']) >= 2:
                    try:
                        centerlines.append(LineString(feature_data['polyline']))
                    except Exception:
                        continue

                # 车道多边形作为可驾驶区域
                if 'polygon' in feature_data and len(feature_data['polygon']) >= 3:
                    try:
                        pts = np.array(feature_data['polygon'])
                        if coord_offset is not None:
                            pts = pts + coord_offset
                        drivable_areas.append(Polygon(pts))
                    except Exception:
                        continue

            # 处理各种边界线
            elif feature_type in [WorldEngineObjectType.LINE_BROKEN_SINGLE_WHITE,
                                 WorldEngineObjectType.LINE_SOLID_SINGLE_WHITE]:
                if 'polyline' in feature_data and len(feature_data['polyline']) >= 2:
                    try:
                        lane_boundaries.append(LineString(feature_data['polyline']))
                    except Exception:
                        continue

            # 处理交叉口、路段等可驾驶区域
            elif feature_type in [WorldEngineObjectType.INTERSECTION,
                                 WorldEngineObjectType.CARPARK_AREA,
                                 WorldEngineObjectType.GENERIC_DRIVABLE_AREA]:
                if 'polygon' in feature_data and len(feature_data['polygon']) >= 3:
                    try:
                        pts = np.array(feature_data['polygon'])
                        if coord_offset is not None:
                            pts = pts + coord_offset
                        drivable_areas.append(Polygon(pts))
                    except Exception:
                        continue

            # 处理人行道和人行横道 - 这些不是车辆可驾驶区域，跳过
            elif feature_type in [WorldEngineObjectType.BOUNDARY_SIDEWALK,
                                 WorldEngineObjectType.CROSSWALK]:
                # 人行道和人行横道不应该作为车辆可驾驶区域
                continue

            # 处理其他线性特征 - 作为边界线
            elif 'polyline' in feature_data and len(feature_data['polyline']) >= 2:
                try:
                    lane_boundaries.append(LineString(feature_data['polyline']))
                except Exception:
                    continue
        

        
        return MapInfo(
            drivable_areas=drivable_areas,
            lane_boundaries=lane_boundaries,
            centerlines=centerlines
        )
    
    @staticmethod
    def _get_default_dimensions(object_type: str) -> tuple:
        """
        根据对象类型获取默认尺寸
        
        Args:
            object_type: 对象类型
            
        Returns:
            tuple: (length, width)
        """
        default_dimensions = {
            'VEHICLE': (4.5, 2.0),
            'PEDESTRIAN': (0.5, 0.5),
            'BICYCLE': (1.8, 0.6),
            'CYCLIST': (1.8, 0.6),
            'MOTORCYCLE': (2.0, 0.8),
            'TRUCK': (8.0, 2.5),
            'BUS': (12.0, 2.5),
        }
        
        return default_dimensions.get(object_type.upper(), (4.0, 1.8))


def convert_scenario_data(scenario_description: Dict[str, Any]) -> tuple:
    """
    从scenario description转换数据为NC/DAC指标计算所需格式
    
    Args:
        scenario_description: scenario description格式的数据
        
    Returns:
        tuple: (ego_trajectory, object_tracks, map_info)
    """
    converter = ScenarioDataConverter()
    return converter.from_scenario_description(scenario_description)


def convert_multi_scenario_data(scenario_dict: Dict[str, Dict[str, Any]]) -> Dict[str, tuple]:
    """
    批量转换多个scenario数据
    
    Args:
        scenario_dict: 包含多个scenario的字典，key为scenario_id，value为scenario_description
        
    Returns:
        Dict[str, tuple]: 转换后的数据字典，key为scenario_id，value为(ego_trajectory, object_tracks, map_info)
    """
    converted_data = {}
    converter = ScenarioDataConverter()
    
    for scenario_id, scenario_description in scenario_dict.items():
        try:
            converted_data[scenario_id] = converter.from_scenario_description(scenario_description)
        except Exception as e:
            print(f"Warning: Failed to convert scenario {scenario_id}: {e}")
            continue
    
    return converted_data


def convert_scenario_data_with_agent_token(scenario_description: Dict[str, Any],
                                         agent_token: Union[int, str] = None) -> tuple:
    """
    从scenario description转换数据，并根据agent token指定目标agent

    Args:
        scenario_description: scenario description格式的数据
        agent_token: 目标agent的ID或token，None/'ego'表示ego车辆

    Returns:
        tuple: (target_agent, other_tracks, map_info)
        - target_agent: AgentTrajectory，目标agent轨迹
        - other_tracks: List[ObjectTrack]，其他对象轨迹 (不包含目标agent)
        - map_info: MapInfo，地图信息
    """
    # 首先进行标准转换
    ego_trajectory, object_tracks, map_info = convert_scenario_data(scenario_description)

    # 如果没有指定agent_token或指定为ego，返回ego作为目标agent
    if agent_token is None or agent_token == 'ego':
        target_agent = AgentTrajectory(
            agent_id='ego',
            agent_type='ego',
            positions=ego_trajectory.positions,
            headings=ego_trajectory.headings,
            velocities=ego_trajectory.velocities,
            dimensions=ego_trajectory.dimensions,
            valid_mask=ego_trajectory.valid_mask
        )
        return target_agent, object_tracks, map_info

    # 寻找指定的agent
    target_track = None
    other_tracks = []

    for track in object_tracks:
        # 支持通过object_id或转换为字符串匹配
        if (track.object_id == agent_token or
            str(track.object_id) == str(agent_token)):
            target_track = track
        else:
            other_tracks.append(track)

    # 如果找不到指定agent，返回ego作为默认，并打印警告
    if target_track is None:
        print(f"Warning: Agent token '{agent_token}' not found in scenario, using ego as default")
        available_ids = [track.object_id for track in object_tracks]
        print(f"Available agent IDs: {available_ids}")

        target_agent = AgentTrajectory(
            agent_id='ego',
            agent_type='ego',
            positions=ego_trajectory.positions,
            headings=ego_trajectory.headings,
            velocities=ego_trajectory.velocities,
            dimensions=ego_trajectory.dimensions,
            valid_mask=ego_trajectory.valid_mask
        )
        # 在这种回退情况下，other_tracks就是原始的object_tracks
        return target_agent, object_tracks, map_info

    # 如果找到了非ego agent作为目标，必须把ego自身也作为一个普通object加到other_tracks中
    ego_as_track = ObjectTrack(
        object_id='ego',
        object_type='vehicle',  # 假设ego是vehicle
        positions=ego_trajectory.positions,
        headings=ego_trajectory.headings,
        velocities=ego_trajectory.velocities,
        dimensions=ego_trajectory.dimensions,
        valid_mask=ego_trajectory.valid_mask
    )
    other_tracks.append(ego_as_track)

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

    return target_agent, other_tracks, map_info


def get_available_agents(scenario_description: Dict[str, Any]) -> Dict[str, str]:
    """
    获取scenario中所有可用的agent信息
    
    Args:
        scenario_description: scenario description格式的数据
        
    Returns:
        Dict[str, str]: agent_id -> agent_type的映射，包含ego
    """
    agents = {'ego': 'ego'}  # ego车辆
    
    try:
        object_tracks_data = scenario_description['object_track']
        
        for track_id, track_data in object_tracks_data.items():
            if track_id == 'ego':
                continue
            
            metadata = track_data.get('metadata', {})
            object_id = metadata.get('object_id', track_id)
            object_type = track_data.get('type', 'unknown').lower()
            
            agents[str(object_id)] = object_type
    
    except Exception as e:
        print(f"Warning: Failed to extract agent information: {e}")
    
    return agents 