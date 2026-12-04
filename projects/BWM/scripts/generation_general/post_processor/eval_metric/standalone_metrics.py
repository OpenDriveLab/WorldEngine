import numpy as np
import numpy.typing as npt
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from shapely.geometry import Point, Polygon, LineString
from shapely import creation
import copy

@dataclass
class ObjectTrack:
    """Trajectory data for a single object."""
    object_id: int
    object_type: str  # 'vehicle', 'pedestrian', 'cyclist', etc.
    positions: npt.NDArray[np.float64]  # shape: (num_timesteps, 2) [x, y]
    headings: npt.NDArray[np.float64]   # shape: (num_timesteps,) [rad]
    velocities: npt.NDArray[np.float64] # shape: (num_timesteps, 2) [vx, vy]
    dimensions: Tuple[float, float]     # (length, width)
    valid_mask: npt.NDArray[np.bool_]   # shape: (num_timesteps,)

@dataclass
class EgoTrajectory:
    """Trajectory data for the ego vehicle."""
    positions: npt.NDArray[np.float64]  # shape: (num_timesteps, 2) [x, y]
    headings: npt.NDArray[np.float64]   # shape: (num_timesteps,) [rad]
    velocities: npt.NDArray[np.float64] # shape: (num_timesteps, 2) [vx, vy]
    dimensions: Tuple[float, float]     # (length, width)
    valid_mask: npt.NDArray[np.bool_]   # shape: (num_timesteps,)

@dataclass
class AgentTrajectory:
    """Generic trajectory data for any agent."""
    agent_id: Union[int, str]           # Agent ID or token.
    agent_type: str                     # 'ego', 'vehicle', 'pedestrian', 'cyclist', etc.
    positions: npt.NDArray[np.float64]  # shape: (num_timesteps, 2) [x, y]
    headings: npt.NDArray[np.float64]   # shape: (num_timesteps,) [rad]
    velocities: npt.NDArray[np.float64] # shape: (num_timesteps, 2) [vx, vy]
    dimensions: Tuple[float, float]     # (length, width)
    valid_mask: npt.NDArray[np.bool_]   # shape: (num_timesteps,)

@dataclass
class MapInfo:
    """Map information."""
    drivable_areas: List[Polygon]       # List of drivable area polygons.
    lane_boundaries: List[LineString]   # List of lane boundary lines.
    centerlines: List[LineString]       # List of centerlines.

class CollisionType:
    """Collision type enumeration."""
    NO_COLLISION = "no_collision"
    ACTIVE_FRONT_COLLISION = "active_front_collision"
    ACTIVE_LATERAL_COLLISION = "active_lateral_collision"
    STOPPED_TRACK_COLLISION = "stopped_track_collision"

class StandaloneMetricsCalculator:
    """Standalone metric calculator."""
    
    def __init__(self, 
                 stopped_speed_threshold: float = 0.005,  # m/s
                 agent_types: List[str] = None):
        """
        Initialize the metric calculator.
        
        Args:
            stopped_speed_threshold: Speed threshold for classifying a vehicle as stopped.
            agent_types: Object types treated as agents.
        """
        self.stopped_speed_threshold = stopped_speed_threshold
        self.agent_types = agent_types or ['vehicle', 'cyclist', 'motorcyclist']
    
    def find_continuous_valid_segments(self, valid_mask: np.ndarray, min_length: int = 3) -> List[Tuple[int, int]]:
        """
        Find contiguous valid segments with at least min_length points each.
        
        Args:
            valid_mask: (N,) boolean array indicating validity
            min_length: Minimum number of points in a contiguous segment.
            
        Returns:
            List[Tuple[int, int]]: Start and end indices of contiguous segments, [(start, end), ...].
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
        
        # Handle the final segment.
        if start is not None and len(valid_mask) - start >= min_length:
            segments.append((start, len(valid_mask)))
        
        return segments
    
    def calculate_nc_metric_for_agent_segmented(self, 
                                              target_agent: AgentTrajectory,
                                              other_tracks: List[ObjectTrack],
                                              **kwargs) -> Tuple[float, Dict]:
        """
        Compute NC for the target agent over contiguous valid segments.
        
        Args:
            target_agent: Trajectory of the target agent.
            other_tracks: Trajectories of other objects.
            
        Returns:
            Tuple[float, Dict]: (NC score, details).
        """
        # Find contiguous valid segments of the target agent.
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
        
        # Compute NC separately for each segment.
        segment_results = []
        overall_collision_info = []
        overall_has_collision = False
        overall_nc_score = 1.0
        first_collision_time = None
        first_collision_type = CollisionType.NO_COLLISION
        first_collided_object_id = None
        
        for segment_idx, (start_idx, end_idx) in enumerate(valid_segments):
            segment_length = end_idx - start_idx
            
            # Extract segment data.
            segment_positions = target_agent.positions[start_idx:end_idx]
            segment_headings = target_agent.headings[start_idx:end_idx]
            segment_velocities = target_agent.velocities[start_idx:end_idx]
            segment_valid = target_agent.valid_mask[start_idx:end_idx]
            
            # Create an AgentTrajectory for the segment.
            segment_agent = AgentTrajectory(
                agent_id=target_agent.agent_id,
                agent_type=target_agent.agent_type,
                positions=segment_positions,
                headings=segment_headings,
                velocities=segment_velocities,
                dimensions=target_agent.dimensions,
                valid_mask=segment_valid
            )
            
            # Create the corresponding other_tracks for this segment.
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
            
            # Compute NC for this segment.
            segment_nc_score, segment_collision_details = self.calculate_nc_metric_for_agent_basic(
                segment_agent, segment_other_tracks
            )
            
            # Convert collision timestep indices to full-trajectory indices.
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
            
            # Update the overall NC score using the lowest segment score.
            overall_nc_score = min(overall_nc_score, segment_nc_score)
            
            # Record segment details.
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
        Compute DAC for the target agent over contiguous valid segments.
        
        Args:
            target_agent: Trajectory of the target agent.
            map_info: Map information.
            
        Returns:
            Tuple[float, Dict]: (DAC score, details).
        """
        # Find contiguous valid segments of the target agent.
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
            # Assume full compliance when drivable area information is unavailable.
            return 1.0, {
                'is_compliant': True,
                'violation_times': [],
                'violation_positions': [],
                'total_violation_time': 0.0,
                'target_agent_id': target_agent.agent_id,
                'segments_info': []
            }
        
        # Compute DAC separately for each segment.
        segment_results = []
        overall_violation_times = []
        overall_violation_positions = []
        overall_is_compliant = True
        overall_dac_score = 1.0
        
        for segment_idx, (start_idx, end_idx) in enumerate(valid_segments):
            segment_length = end_idx - start_idx
            
            # Extract segment data.
            segment_positions = target_agent.positions[start_idx:end_idx]
            segment_headings = target_agent.headings[start_idx:end_idx]
            segment_velocities = target_agent.velocities[start_idx:end_idx]
            segment_valid = target_agent.valid_mask[start_idx:end_idx]
            
            # Create an AgentTrajectory for the segment.
            segment_agent = AgentTrajectory(
                agent_id=target_agent.agent_id,
                agent_type=target_agent.agent_type,
                positions=segment_positions,
                headings=segment_headings,
                velocities=segment_velocities,
                dimensions=target_agent.dimensions,
                valid_mask=segment_valid
            )
            
            # Compute DAC for this segment.
            segment_dac_score, segment_compliance_details = self.calculate_dac_metric_for_agent_basic(
                segment_agent, map_info
            )
            
            # Convert violation timestep indices to full-trajectory indices.
            if segment_compliance_details['violation_times']:
                adjusted_violation_times = [t + start_idx for t in segment_compliance_details['violation_times']]
                overall_violation_times.extend(adjusted_violation_times)
                overall_violation_positions.extend(segment_compliance_details['violation_positions'])
                
                if not segment_compliance_details['is_compliant']:
                    overall_is_compliant = False
            
            # Update the overall DAC score using the lowest segment score.
            overall_dac_score = min(overall_dac_score, segment_dac_score)
            
            # Record segment details.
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
        Compute NC for the target agent without segmentation.
        Original implementation of calculate_nc_metric_for_agent.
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
        
        # Create the target agent's polygon at each timestep.
        agent_polygons = self._create_vehicle_polygons(
            target_agent.positions,
            target_agent.headings,
            target_agent.dimensions
        )
        
        # Check for collisions at each timestep.
        collision_count = 0
        for t in range(num_timesteps):
            if not target_agent.valid_mask[t]:
                continue
                
            agent_polygon = agent_polygons[t]
            agent_speed = np.linalg.norm(target_agent.velocities[t])
            
            # Check for collisions with each object.
            for obj_track in other_tracks:
                if t >= len(obj_track.positions) or not obj_track.valid_mask[t]:
                    continue
                
                # Create the object's polygon.
                obj_polygon = self._create_vehicle_polygon(
                    obj_track.positions[t],
                    obj_track.headings[t],
                    obj_track.dimensions
                )
                
                # Check for intersection.
                if agent_polygon.intersects(obj_polygon):
                    collision_count += 1
                    # Classify the collision type.
                    collision_type = self._classify_collision_type(
                        target_agent.positions[t],
                        target_agent.headings[t],
                        target_agent.velocities[t],
                        obj_track.positions[t],
                        obj_track.headings[t],
                        obj_track.velocities[t],
                        obj_track.object_type
                    )
                    
                    # Determine whether the collision is at fault.
                    is_at_fault = self._is_at_fault_collision(collision_type, obj_track.object_type)
                    
                    # Record collision details.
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
                    
                    # Record only at-fault collisions.
                    if is_at_fault:
                        collision_details['has_collision'] = True
                        if collision_details['collision_time'] is None:
                            collision_details['collision_time'] = t
                            collision_details['collision_type'] = collision_type
                            collision_details['collided_object_id'] = obj_track.object_id
                        
                        # Update the NC score; only at-fault collisions affect it.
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
        Compute DAC for the target agent without segmentation.
        Original implementation of calculate_dac_metric_for_agent.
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
        
        # Create the union of all drivable area polygons.
        if not map_info.drivable_areas:
            # Assume full compliance when drivable area information is unavailable.
            return dac_score, compliance_details
        
        # Merge all drivable areas.
        from shapely.ops import unary_union
        drivable_union = unary_union(map_info.drivable_areas)
        
        # Check each timestep.
        violation_count = 0
        
        for t in range(num_timesteps):
            if not target_agent.valid_mask[t]:
                continue
            
            # Create the target agent's polygon at the current timestep.
            agent_polygon = self._create_vehicle_polygon(
                target_agent.positions[t],
                target_agent.headings[t],
                target_agent.dimensions
            )
            
            # Check whether the polygon is within the drivable area.
            is_contained = drivable_union.contains(agent_polygon)
            is_intersecting = drivable_union.intersects(agent_polygon)
            
            if not is_contained:
                if not is_intersecting:
                    # Completely outside the drivable area.
                    violation_count += 1
                    compliance_details['is_compliant'] = False
                    compliance_details['violation_times'].append(t)
                    compliance_details['violation_positions'].append(
                        target_agent.positions[t].copy()
                    )
                    dac_score = 0.0
                else:
                    # For partial overlap, evaluate compliance using the overlap ratio.
                    overlap_ratio = agent_polygon.intersection(drivable_union).area / agent_polygon.area
                    if overlap_ratio < 0.8:  # Treat overlap below 80% as a violation.
                        violation_count += 1
                        compliance_details['is_compliant'] = False
                        compliance_details['violation_times'].append(t)
                        compliance_details['violation_positions'].append(
                            target_agent.positions[t].copy()
                        )
                        dac_score = max(0.0, min(dac_score, overlap_ratio))
        
        # Count timesteps with violations.
        compliance_details['total_violation_time'] = len(compliance_details['violation_times'])
        
        return dac_score, compliance_details

    def calculate_nc_metric_for_agent(self, 
                                    target_agent: AgentTrajectory,
                                    other_tracks: List[ObjectTrack],
                                    use_segmented: bool = True,
                                    **kwargs) -> Tuple[float, Dict]:
        """
        Compute the No Collision (NC) metric for the target agent.
        
        Args:
            target_agent: Trajectory of the target agent.
            other_tracks: Trajectories of other objects.
            use_segmented: Whether to compute metrics by segment.
            
        Returns:
            Tuple[float, Dict]: (NC score, details).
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
        Compute the Drivable Area Compliance (DAC) metric for the target agent.
        
        Args:
            target_agent: Trajectory of the target agent.
            map_info: Map information.
            use_segmented: Whether to compute metrics by segment.
            
        Returns:
            Tuple[float, Dict]: (DAC score, details).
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
        Compute the No Collision (NC) metric (backward-compatible interface).
        
        Args:
            ego_trajectory: Ego vehicle trajectory.
            object_tracks: Trajectories of other objects.
            
        Returns:
            Tuple[float, Dict]: (NC score, details).
        """
        # Convert to AgentTrajectory format.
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
        Compute the Drivable Area Compliance (DAC) metric (backward-compatible interface).
        
        Args:
            ego_trajectory: Ego vehicle trajectory.
            map_info: Map information.
            
        Returns:
            Tuple[float, Dict]: (DAC score, details).
        """
        # Convert to AgentTrajectory format.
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
        """Create vehicle polygons for all timesteps."""
        polygons = []
        for i in range(len(positions)):
            polygon = self._create_vehicle_polygon(positions[i], headings[i], dimensions)
            polygons.append(polygon)
        return polygons
    
    def _create_vehicle_polygon(self,
                              position: npt.NDArray[np.float64],
                              heading: float,
                              dimensions: Tuple[float, float]) -> Polygon:
        """Create a polygon representation of a single vehicle."""
        length, width = dimensions
        
        # Vehicle corners relative to the vehicle center.
        corners = np.array([
            [length/2, width/2],    # Front corner (+x, +y).
            [-length/2, width/2],   # Rear corner (-x, +y).
            [-length/2, -width/2],  # Rear corner (-x, -y).
            [length/2, -width/2]    # Front corner (+x, -y).
        ])
        
        # Rotation matrix.
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        rotation_matrix = np.array([
            [cos_h, -sin_h],
            [sin_h, cos_h]
        ])
        
        # Rotate and translate.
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
        """Classify the collision type."""
        
        # Compute the relative position.
        relative_pos = obj_pos - ego_pos
        
        # Transform into the ego vehicle's coordinate frame.
        cos_h, sin_h = np.cos(ego_heading), np.sin(ego_heading)
        local_x = relative_pos[0] * cos_h + relative_pos[1] * sin_h
        local_y = -relative_pos[0] * sin_h + relative_pos[1] * cos_h
        
        # Compute speeds.
        ego_speed = np.linalg.norm(ego_vel)
        obj_speed = np.linalg.norm(obj_vel)
        
        # Check whether the object is stopped.
        if obj_speed < self.stopped_speed_threshold:
            return CollisionType.STOPPED_TRACK_COLLISION
        
        # Check whether the collision is frontal.
        if local_x > 0:  # The object is in front of the ego vehicle.
            return CollisionType.ACTIVE_FRONT_COLLISION
        else:  # Side collision.
            return CollisionType.ACTIVE_LATERAL_COLLISION
    
    def _is_at_fault_collision(self, collision_type: str, obj_type: str) -> bool:
        """Determine whether the collision is at fault."""
        if collision_type in [CollisionType.ACTIVE_FRONT_COLLISION, 
                            CollisionType.STOPPED_TRACK_COLLISION]:
            return True
        return False

# Convenience functions.
def calculate_metrics_from_scenario(ego_trajectory: EgoTrajectory,
                                  object_tracks: List[ObjectTrack],
                                  map_info: MapInfo,
                                  **kwargs) -> Dict[str, Tuple[float, Dict]]:
    """
    Compute NC and DAC from scenario data (backward-compatible interface).
    
    Args:
        ego_trajectory: Ego vehicle trajectory.
        object_tracks: Trajectories of other objects.
        map_info: Map information.
        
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
    Compute NC and DAC for the target agent.
    
    Args:
        target_agent: Trajectory of the target agent.
        other_tracks: Trajectories of other objects.
        map_info: Map information.
        use_segmented: Whether to compute metrics by segment (recommended).
        
    Returns:
        Dict[str, Tuple[float, Dict]]: Dictionary containing NC and DAC metric results.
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
    Find the agent by token and return its trajectory and the remaining tracks.
    
    Args:
        all_tracks: Trajectories of all objects.
        ego_trajectory: Ego vehicle trajectory.
        agent_token: Agent ID or token. 'ego' selects the ego vehicle.
        
    Returns:
        Tuple[Optional[AgentTrajectory], List[ObjectTrack]]: (Target agent trajectory, other tracks).
    """
    # Return the ego vehicle as the target for 'ego' or when no matching track is found.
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
    
    # Find the requested agent.
    target_track = None
    other_tracks = []
    
    for track in all_tracks:
        # Match object_id directly or by its string representation.
        if (track.object_id == agent_token or 
            str(track.object_id) == str(agent_token)):
            target_track = track
        else:
            other_tracks.append(track)
    
    if target_track is None:
        # Fall back to the ego vehicle if the requested agent is missing.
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
    
    return target_agent, other_tracks 
