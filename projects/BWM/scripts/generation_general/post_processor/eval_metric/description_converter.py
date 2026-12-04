#!/usr/bin/env python3
"""
Data conversion utilities.

Convert scenario descriptions to the data structures used by NC/DAC metrics.
Supports the custom scenario description format.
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
    """Converter for the custom scenario description format."""
    
    @staticmethod
    def from_scenario_description(scenario_description: Dict[str, Any]) -> tuple:
        """
        Convert data from a scenario description.
        
        Args:
            scenario_description: Scenario description containing:
                - object_track: Object trajectory data.
                - map_features: Map feature data.
                - metadata: Coordinate transformation information.
                
        Returns:
            tuple: (ego_trajectory, object_tracks, map_info)
        """
        # Extract the data.
        object_tracks_data = scenario_description['object_track']
        map_features_data = scenario_description.get('map_features', {})
        metadata = scenario_description.get('metadata', {})

        # data_converter.py subtracts original_center from both track and map coordinates.
        # Both already share the local origin, so no additional transformation is needed.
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

        # Log coordinate diagnostics.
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
        Convert the ego trajectory.
        
        Args:
            ego_data: Ego vehicle data containing state and metadata.
            
        Returns:
            EgoTrajectory: Ego trajectory in the format required by NC/DAC metrics.
        """
        state = ego_data['state']
        
        # Extract positions, retaining the first two dimensions for 2D coordinates.
        positions = np.array(state['position'].copy())
        if positions.shape[1] == 3:
            positions = positions[:, :2]  # Keep only x and y coordinates.
        
        # SimEngine tracks already contain vehicle centers. Only convert tracks
        # explicitly marked as rear-axle coordinates (the older BWM convention).
        if ego_data.get('metadata', {}).get('coordinate_system') == 'rear_axle':
            headings = np.asarray(state['heading']).reshape(-1)
            rear_axle_to_center_dist = get_pacifica_parameters().rear_axle_to_center
            positions[:, 0] += rear_axle_to_center_dist * np.cos(headings)
            positions[:, 1] += rear_axle_to_center_dist * np.sin(headings)
        
        original_pos_sample = positions[0] if len(positions) > 0 else None
        
        # Apply the optional offset to align positions with the map frame.
        if coord_offset is not None and coord_offset.size >= 2:
            positions[:, 0] += coord_offset[0]
            positions[:, 1] += coord_offset[1]
        
        # Extract the remaining state information.
        headings = np.array(state['heading'])
        velocities = np.array(state['velocity'])
        valid_mask = np.array(state['valid'], dtype=bool)
        
        # Extract vehicle dimensions from the first valid frame.
        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) > 0:
            first_valid_idx = valid_indices[0]
            length = float(state['length'][first_valid_idx])
            width = float(state['width'][first_valid_idx])
            dimensions = (length, width)
        else:
            # Use default dimensions when no valid frame is available.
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
        Convert object trajectories.
        
        Args:
            object_tracks_data: Dictionary containing all object trajectories.
            
        Returns:
            List[ObjectTrack]: Object trajectories in the format required by NC/DAC metrics.
        """
        object_tracks = []
        
        for track_id, track_data in object_tracks_data.items():
            # Skip the ego vehicle.
            if track_id == 'ego':
                continue
                
            state = track_data['state']
            metadata = track_data['metadata']
            
            # Extract positions, retaining the first two dimensions for 2D coordinates.
            positions = np.array(state['position'])
            if positions.shape[1] == 3:
                positions = positions[:, :2]  # Keep only x and y coordinates.
            
            # Apply the optional offset to align positions with the map features.
            if coord_offset is not None and coord_offset.size >= 2:
                positions[:, 0] += coord_offset[0]
                positions[:, 1] += coord_offset[1]
            
            # Extract the remaining state information.
            headings = np.array(state['heading'])
            velocities = np.array(state['velocity'])
            valid_mask = np.array(state['valid'], dtype=bool)
            
            # Extract vehicle dimensions from the first valid frame.
            valid_indices = np.where(valid_mask)[0]
            if len(valid_indices) > 0:
                first_valid_idx = valid_indices[0]
                length = float(state['length'][first_valid_idx])
                width = float(state['width'][first_valid_idx])
                dimensions = (length, width)
            else:
                # Use default dimensions when no valid frame is available.
                object_type = track_data['type'].upper()
                dimensions = ScenarioDataConverter._get_default_dimensions(object_type)
            
            # Create an ObjectTrack.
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
        Convert the flat map feature dictionary returned by extract_map_features.
        
        Args:
            map_features: Map features in the form {feature_id: feature_data},
            where feature_data contains 'type' and geometry ('polyline' or 'polygon').
            
        Returns:
            MapInfo: Map data in the format required by NC/DAC metrics.
        """
        drivable_areas = []
        lane_boundaries = []
        centerlines = []
        
        # Import WorldEngineObjectType for type checks.
        try:
            from ..utils.nuplan_utils import WorldEngineObjectType
        except ImportError:
            # Define basic type constants if the import fails.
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
        
        # Iterate over all map features.
        feature_type_counts = {}
        
        for feature_id, feature_data in map_features.items():
            if not isinstance(feature_data, dict) or 'type' not in feature_data:
                continue
                
            feature_type = feature_data['type']
            feature_type_counts[feature_type] = feature_type_counts.get(feature_type, 0) + 1
            
            # Extract lane centerlines and drivable areas.
            if feature_type in [WorldEngineObjectType.LANE_SURFACE_STREET,
                               WorldEngineObjectType.LANE_SURFACE_UNSTRUCTURE]:
                # Centerline.
                if 'polyline' in feature_data and len(feature_data['polyline']) >= 2:
                    try:
                        centerlines.append(LineString(feature_data['polyline']))
                    except Exception:
                        continue

                # Use lane polygons as drivable areas.
                if 'polygon' in feature_data and len(feature_data['polygon']) >= 3:
                    try:
                        pts = np.array(feature_data['polygon'])
                        if coord_offset is not None:
                            pts = pts + coord_offset
                        drivable_areas.append(Polygon(pts))
                    except Exception:
                        continue

            # Process boundary lines.
            elif feature_type in [WorldEngineObjectType.LINE_BROKEN_SINGLE_WHITE,
                                 WorldEngineObjectType.LINE_SOLID_SINGLE_WHITE]:
                if 'polyline' in feature_data and len(feature_data['polyline']) >= 2:
                    try:
                        lane_boundaries.append(LineString(feature_data['polyline']))
                    except Exception:
                        continue

            # Process drivable areas such as intersections and road segments.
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

            # Skip sidewalks and crosswalks, which are not drivable areas for vehicles.
            elif feature_type in [WorldEngineObjectType.BOUNDARY_SIDEWALK,
                                 WorldEngineObjectType.CROSSWALK]:
                # Exclude sidewalks and crosswalks from vehicle drivable areas.
                continue

            # Treat other linear features as boundaries.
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
        Get default dimensions for an object type.
        
        Args:
            object_type: Object type.
            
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
    Convert a scenario description to the format required by NC/DAC metrics.
    
    Args:
        scenario_description: Data in scenario description format.
        
    Returns:
        tuple: (ego_trajectory, object_tracks, map_info)
    """
    converter = ScenarioDataConverter()
    return converter.from_scenario_description(scenario_description)


def convert_multi_scenario_data(scenario_dict: Dict[str, Dict[str, Any]]) -> Dict[str, tuple]:
    """
    Convert multiple scenarios in a batch.
    
    Args:
        scenario_dict: Dictionary mapping scenario_id to scenario_description.
        
    Returns:
        Dict[str, tuple]: Dictionary mapping scenario_id to (ego_trajectory, object_tracks, map_info).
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
    Convert a scenario description and select the target agent by token.

    Args:
        scenario_description: Data in scenario description format.
        agent_token: Target agent ID or token. None or 'ego' selects the ego vehicle.

    Returns:
        tuple: (target_agent, other_tracks, map_info)
        - target_agent: AgentTrajectory for the target agent.
        - other_tracks: List[ObjectTrack] excluding the target agent.
        - map_info: MapInfo containing map data.
    """
    # Start with the standard conversion.
    ego_trajectory, object_tracks, map_info = convert_scenario_data(scenario_description)

    # Return the ego vehicle as the target when agent_token is missing or 'ego'.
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

    # Find the requested agent.
    target_track = None
    other_tracks = []

    for track in object_tracks:
        # Match object_id directly or by its string representation.
        if (track.object_id == agent_token or
            str(track.object_id) == str(agent_token)):
            target_track = track
        else:
            other_tracks.append(track)

    # Fall back to the ego vehicle and print a warning if the requested agent is missing.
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
        # In this fallback, other_tracks is the original object_tracks list.
        return target_agent, object_tracks, map_info

    # When a non-ego agent is the target, include the ego vehicle in other_tracks.
    ego_as_track = ObjectTrack(
        object_id='ego',
        object_type='vehicle',  # Treat the ego agent as a vehicle.
        positions=ego_trajectory.positions,
        headings=ego_trajectory.headings,
        velocities=ego_trajectory.velocities,
        dimensions=ego_trajectory.dimensions,
        valid_mask=ego_trajectory.valid_mask
    )
    other_tracks.append(ego_as_track)

    # Convert the matching track to an AgentTrajectory.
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
    Get information about all available agents in the scenario.
    
    Args:
        scenario_description: Data in scenario description format.
        
    Returns:
        Dict[str, str]: Mapping from agent_id to agent_type, including the ego vehicle.
    """
    agents = {'ego': 'ego'}  # Ego vehicle.
    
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
