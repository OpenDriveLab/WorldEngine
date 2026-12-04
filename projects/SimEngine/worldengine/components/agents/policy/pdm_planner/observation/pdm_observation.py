from typing import Dict, List, Optional, Tuple
import warnings
import numpy as np
import shapely.creation
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.tracked_objects import TrackedObject
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.common.maps.maps_datatypes import (
    TrafficLightStatusData,
    TrafficLightStatusType,
)
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from shapely.geometry import Polygon

from worldengine.components.agents.policy.pdm_planner.observation.pdm_object_manager import (
    PDMObjectManager,
)
from worldengine.components.agents.policy.pdm_planner.observation.pdm_occupancy_map import (
    PDMOccupancyMap,
)
from worldengine.components.agents.policy.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex,
)


class PDMObservation:
    """PDM's observation class for forecasted occupancy maps."""

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        proposal_sampling: TrajectorySampling,
        map_radius: float,
        observation_sample_res: int = 1,
    ):
        """
        Constructor of PDMObservation
        :param trajectory_sampling: Sampling parameters for final trajectory
        :param proposal_sampling: Sampling parameters for proposals
        :param map_radius: radius around ego to consider, defaults to 50
        :param observation_sample_res: sample resolution of forecast, defaults to 1
        """
        assert (
            trajectory_sampling.interval_length == proposal_sampling.interval_length
        ), "PDMObservation: Proposals and Trajectory must have equal interval length!"

        # observation needs length of trajectory horizon or proposal horizon +1s (for TTC metric)
        self._sample_interval: float = trajectory_sampling.interval_length  # [s]

        self._observation_samples: int = (
            proposal_sampling.num_poses
            if proposal_sampling.num_poses
            > trajectory_sampling.num_poses - 1
            else trajectory_sampling.num_poses - 1
        )
        
        self._map_radius: float = map_radius
        self._observation_sample_res: int = observation_sample_res

        # useful things
        self._global_to_local_idcs = [
            idx // observation_sample_res
            for idx in range(self._observation_samples + observation_sample_res)
        ]
        self._collided_track_ids: List[str] = []
        self._red_light_token = "red_light"

        # lazy loaded (during update)
        self._occupancy_maps: Optional[List[PDMOccupancyMap]] = None
        self._object_manager: Optional[PDMObjectManager] = None
        # Replay objects share the sampling grid of the occupancy maps. None
        # denotes constant-velocity prediction from a single observation.
        self._tracked_objects_by_sample: Optional[List[Dict[str, TrackedObject]]] = None

        self._initialized: bool = False

    def __getitem__(self, time_idx) -> PDMOccupancyMap:
        """
        Retrieves occupancy map for time_idx and adapt temporal resolution.
        :param time_idx: index for future simulation iterations [10Hz]
        :return: occupancy map
        """
        return self._occupancy_maps[self._get_local_idx(time_idx)]

    def _get_local_idx(self, time_idx: int) -> int:
        """Resolve the common sampling index for geometry and object state."""
        assert self._initialized, "PDMObservation: Has not been updated yet!"
        assert (
            0 <= time_idx < len(self._global_to_local_idcs)
        ), f"PDMObservation: index {time_idx} out of range!"

        return self._global_to_local_idcs[time_idx]

    def get_tracked_object(self, time_idx: int, token: str) -> TrackedObject:
        """Return the object used to classify contact at the requested sample.

        Replay returns the object from the same frame as ``self[time_idx]``.
        Prediction keeps the initial velocity and heading under its constant-
        velocity model; callers must use ``self[time_idx][token]`` for position.
        Missing replay objects raise KeyError instead of using another frame.
        """
        local_idx = self._get_local_idx(time_idx)
        if self._tracked_objects_by_sample is not None:
            return self._tracked_objects_by_sample[local_idx][token]
        return self._unique_objects[token]

    @property
    def collided_track_ids(self) -> List[str]:
        """
        Getter for past collided track tokens.
        :return: list of tokens
        """
        assert self._initialized, "PDMObservation: Has not been updated yet!"
        return self._collided_track_ids

    @property
    def red_light_token(self) -> str:
        """
        Getter for red light token indicator
        :return: string
        """
        return self._red_light_token

    @property
    def unique_objects(self) -> Dict[str, TrackedObject]:
        """
        Getter for initial/first-seen tracked objects, not time-aligned state.
        Use get_tracked_object() to classify contact in a replay sequence.
        :return: dictionary of tokens, tracked objects
        """
        assert self._initialized, "PDMObservation: Has not been updated yet!"
        return self._unique_objects

    @property
    def detections_tracks(self) -> List[DetectionsTracks]:
        """
        Getter for detections tracks
        :return: list of detections tracks
        """
        assert self._initialized, "PDMObservation: Has not been updated yet!"
        return self._detections_tracks

    def update(
        self,
        ego_state: EgoState,
        observation: Observation,
        traffic_light_data: List[TrafficLightStatusData],
        route_lane_dict: Dict[str, LaneGraphEdgeMapObject],
    ) -> None:
        """
        Update & lazy loads information  of PDMObservation.
        :param ego_state: state of ego vehicle
        :param observation: input observation of nuPlan
        :param traffic_light_data: list of traffic light states
        :param route_lane_dict: dictionary of on-route lanes
        :param map_api: map object of nuPlan
        """

        self._initialized = False
        self._tracked_objects_by_sample = None
        self._global_to_local_idcs = [
            idx // self._observation_sample_res
            for idx in range(self._observation_samples + self._observation_sample_res)
        ]
        self._occupancy_maps: List[PDMOccupancyMap] = []
        self._object_manager = self._get_object_manager(ego_state, observation)

        (
            traffic_light_tokens,
            traffic_light_polygons,
        ) = self._get_traffic_light_geometries(traffic_light_data, route_lane_dict)

        (
            static_object_tokens,
            static_object_coords,
            dynamic_object_tokens,
            dynamic_object_coords,
            dynamic_object_dxy,
        ) = self._object_manager.get_nearest_objects(ego_state.center.point) 

        has_static_object, has_dynamic_object = (
            len(static_object_tokens) > 0,
            len(dynamic_object_tokens) > 0,
        )

        if has_static_object and static_object_coords.ndim == 1:
            static_object_coords = static_object_coords[None, ...]

        if has_dynamic_object and dynamic_object_coords.ndim == 1:
            dynamic_object_coords = dynamic_object_coords[None, ...]
            dynamic_object_dxy = dynamic_object_dxy[None, ...]

        if has_static_object:
            static_object_coords[..., BBCoordsIndex.CENTER, :] = static_object_coords[
                ..., BBCoordsIndex.FRONT_LEFT, :
            ]
            static_object_polygons = shapely.creation.polygons(static_object_coords)

        else:
            static_object_polygons = np.array([], dtype=np.object_)

        if has_dynamic_object:
            dynamic_object_coords[..., BBCoordsIndex.CENTER, :] = dynamic_object_coords[
                ..., BBCoordsIndex.FRONT_LEFT, :
            ]
        else:
            dynamic_object_polygons = np.array([], dtype=np.object_)
            dynamic_object_tokens = []

        traffic_light_polygons = np.array(traffic_light_polygons, dtype=np.object_)

        for sample in np.arange(
            0,
            self._observation_samples + self._observation_sample_res,
            self._observation_sample_res,
        ):
            if has_dynamic_object:
                delta_t = float(sample) * self._sample_interval
                dynamic_object_coords_t = (
                    dynamic_object_coords + delta_t * dynamic_object_dxy[:, None]
                )
                dynamic_object_polygons = shapely.creation.polygons(
                    dynamic_object_coords_t
                )

            all_polygons = np.concatenate(
                [
                    static_object_polygons,
                    dynamic_object_polygons,
                    traffic_light_polygons,
                ],
                axis=0,
            )

            occupancy_map = PDMOccupancyMap(
                static_object_tokens + dynamic_object_tokens + traffic_light_tokens,
                all_polygons,
            )
            self._occupancy_maps.append(occupancy_map)

        # save collided objects to ignore in the future
        ego_polygon: Polygon = ego_state.car_footprint.geometry
        intersecting_obstacles = self._occupancy_maps[0].intersects(ego_polygon)
        new_collided_track_ids = []

        for intersecting_obstacle in intersecting_obstacles:
            if intersecting_obstacle is None:
                raise ValueError("PDMObservation: Intersecting obstacle is None!")
            if self._red_light_token in intersecting_obstacle:
                within = ego_polygon.within(
                    self._occupancy_maps[0][intersecting_obstacle]
                )
                if not within:
                    continue
            if intersecting_obstacle in self._collided_track_ids:
                continue
            new_collided_track_ids.append(intersecting_obstacle)

        self._collided_track_ids = self._collided_track_ids + new_collided_track_ids
        self._detections_tracks = [DetectionsTracks(observation.tracked_objects)]
        self._initialized = True
        self._unique_objects = self._object_manager.unique_objects

    def _get_object_manager(
        self, ego_state: EgoState, observation: Observation
    ) -> PDMObjectManager:
        """
        Creates object manager class, but adding valid tracked objects.
        :param ego_state: state of ego-vehicle
        :param observation: input observation of nuPlan
        :return: PDMObjectManager class
        """
        object_manager = PDMObjectManager()

        for object in observation.tracked_objects:
            if (
                (object.tracked_object_type == TrackedObjectType.EGO)
                or (
                    self._map_radius
                    and ego_state.center.distance_to(object.center) > self._map_radius
                )
                or (object.track_token in self._collided_track_ids)
            ):
                continue

            object_manager.add_object(object)

        return object_manager

    def _get_traffic_light_geometries(
        self,
        traffic_light_data: List[TrafficLightStatusData],
        route_lane_dict: Dict[str, LaneGraphEdgeMapObject],
    ) -> Tuple[List[str], List[Polygon]]:
        """
        Collects red traffic lights along ego's route.
        :param traffic_light_data: list of traffic light states
        :param route_lane_dict: dictionary of on-route lanes
        :return: tuple of tokens and polygons of red traffic lights
        """
        traffic_light_tokens, traffic_light_polygons = [], []

        for data in traffic_light_data:
            lane_connector_id = str(data.lane_connector_id)

            if (data.status == TrafficLightStatusType.RED) and (
                lane_connector_id in route_lane_dict.keys()
            ):
                lane_connector = route_lane_dict[lane_connector_id]
                traffic_light_tokens.append(
                    f"{self._red_light_token}_{lane_connector_id}"
                )
                traffic_light_polygons.append(lane_connector.polygon)

        return traffic_light_tokens, traffic_light_polygons

    def update_detections_tracks(
        self,
        detection_tracks: List[DetectionsTracks],
        traffic_light_data: Optional[List[List[TrafficLightStatusData]]] = None,
        route_lane_dict: Optional[Dict[str, LaneGraphEdgeMapObject]] = None,
        compute_traffic_light_data: bool = False,
    ) -> None:
        """
        Updates detection tracks and update traffic light from `traffic_light_data` or existing `_occupancy_maps_tl`.
        By default, it uses the existing `_occupancy_maps_tl` if `_occupancy_maps_tl` is not `None`.

        Args:
            detection_tracks: Consecutive frames at the trajectory sampling interval,
                starting at time index zero. Unlike predicted occupancy maps, these
                frames are not subsampled by observation_sample_res.
            traffic_light_data: Optional traffic light data corresponding to detection tracks.
            route_lane_dict: Optional mapping of route lanes to lane graph edge objects.
            compute_traffic_light_data: If 'True', the traffic light data provided in parameter 'traffic_light_data'
                is used to compute the traffic light data occupancy map and overwrite the existing traffic light occupancy maps.
                If 'False', the existing traffic light occupancy maps are kept. (default: False)

        Logic of processing traffic light data:
            1. If `compute_traffic_light_data` is True:
                - Validate that both `traffic_light_data` and `route_lane_dict` are provided.
                - Extract traffic light tokens and polygons from `traffic_light_data` for the current detection track.
                - Append the extracted traffic light tokens and polygons to `occupancy_maps_tl`.
            2. Otherwise (if `compute_traffic_light_data` is False):
                - Check if `_occupancy_maps_tl` is not `None`:
                    - If `_occupancy_maps_tl` is available, extract traffic light tokens and polygons from it for the current detection track.
            3. Append the extracted tokens and polygons (from either source) to the current track's occupancy map.
        """
        self._initialized = False
        occupancy_maps = []
        tracked_objects_by_sample = []
        occupancy_maps_tl = (
            [] if compute_traffic_light_data else self._occupancy_maps_tl
        )
        unique_objects = {}

        for idx, detection_track in enumerate(detection_tracks):
            tokens, polygons = [], []
            frame_objects = {}
            for tracked_object in detection_track.tracked_objects:
                token, polygon = tracked_object.track_token, tracked_object.box.geometry
                tokens.append(token)
                polygons.append(polygon)
                frame_objects[token] = tracked_object

                if token not in unique_objects.keys():
                    unique_objects[token] = tracked_object

            if compute_traffic_light_data:
                if traffic_light_data is not None and route_lane_dict is not None:
                    assert idx < len(
                        traffic_light_data
                    ), f"Length of traffic_light_data ({len(traffic_light_data)}) does not match detection_tracks ({len(detection_tracks)})."

                    (
                        traffic_light_tokens,
                        traffic_light_polygons,
                    ) = self._get_traffic_light_geometries(
                        traffic_light_data[idx], route_lane_dict
                    )
                    traffic_light_polygons = np.array(
                        traffic_light_polygons, dtype=np.object_
                    )

                    tokens += traffic_light_tokens
                    polygons = np.concatenate(
                        [polygons, traffic_light_polygons], axis=0
                    )

                    occupancy_map_tl = (traffic_light_tokens, traffic_light_polygons)
                    occupancy_maps_tl.append(occupancy_map_tl)
                else:
                    warnings.warn(
                        "compute_traffic_light_data is True, but traffic_light_data or route_lane_dict is not provided. Skipping traffic light processing."
                    )
            else:
                if self._occupancy_maps_tl is not None:
                    assert idx < len(
                        self._occupancy_maps_tl
                    ), f"Index {idx} exceeds the length of _occupancy_maps_tl ({len(self._occupancy_maps_tl)})."
                    (
                        traffic_light_tokens,
                        traffic_light_polygons,
                    ) = self._occupancy_maps_tl[idx]
                    tokens += traffic_light_tokens
                    polygons = np.concatenate(
                        [polygons, traffic_light_polygons], axis=0
                    )
                else:
                    warnings.warn(
                        "compute_traffic_light_data is False, and _occupancy_maps_tl is None. Keeping it as None."
                    )

            occupancy_map = PDMOccupancyMap(tokens, polygons)
            occupancy_maps.append(occupancy_map)
            tracked_objects_by_sample.append(frame_objects)

        # Validate occupancy_maps length
        if len(occupancy_maps) != self._observation_samples + 1:
            warnings.warn(
                f"Expected length of detections_tracks {self._observation_samples + 1}, but got {len(occupancy_maps)}.\
                Observation will be shorter than expected. This can happen if your metric cache is longer than the future horizon of the traffic agents policy.\
                The observation will be truncated to the length of the length of the detections tracks"
            )

        # Update class state
        self._detections_tracks = detection_tracks
        self._occupancy_maps: List[PDMOccupancyMap] = occupancy_maps
        self._tracked_objects_by_sample = tracked_objects_by_sample
        self._global_to_local_idcs = list(range(len(occupancy_maps)))
        self._occupancy_maps_tl = (
            occupancy_maps_tl  # Retain or update _occupancy_maps_tl
        )
        self._collided_track_ids = []
        self._unique_objects = unique_objects
        self._initialized = True
