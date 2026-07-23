from abc import ABC, abstractmethod
import copy
import math
import numpy as np
import torch
from typing import Any, Dict, List, Tuple

from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.planning.training.preprocessing.features.abstract_model_feature import AbstractModelFeature
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.training.preprocessing.utils.agents_preprocessing import (
    AgentInternalIndex,
    EgoInternalIndex,
)
from nuplan.common.actor_state.state_representation import Point2D, StateSE2

import torch
import math
from copy import deepcopy
import numpy as np

FEATURE_MEANS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.5, 2.0]
FEATURE_STD = [52.0, 52.0, 0.5, 0.5, 2.0, 2.0, 2.5, 0.8]


class MissingFeatureAtCenterException(Exception):
    pass


class MissingFeatureAtIterationException(Exception):
    pass


class MissingFeatureException(Exception):
    pass


NONEXISTENT_FEATURE = object()

class NpAgentState(np.ndarray):
    """A numpy array wrapper for other agent state."""
    dim = 8
    track_token_index = 0
    vx_index = 1
    vy_index = 2
    heading_index = 3
    width_index = 4
    length_index = 5
    x_index = 6
    y_index = 7

    @property
    def data(self):
        return self
    
    @property
    def track_token(self):
        return self[..., 0]
    
    @property
    def vx(self):
        return self[..., 1]
    
    @property
    def vy(self):
        return self[..., 2]
    
    @property
    def heading(self):
        return self[..., 3]
    
    @property
    def width(self):
        return self[..., 4]
    
    @property
    def length(self):
        return self[..., 5]
    
    @property
    def x(self):
        return self[..., 6]
    
    @property
    def y(self):
        return self[..., 7]


    def bounding_box(self):
        """Get the bounding box of the ego vehicle.

        :return The bounding box of the ego vehicle, represented by 5 numbers:
            center_x, center_y, heading, half_length, half_width
        """
        x = self.x
        y = self.y
        heading = self.heading
        half_length = self.length / 2
        half_width = self.width / 2
        return np.stack([x, y, heading, half_length, half_width], axis=-1)
    
    def transform(self, trans, heading):
        xy = np.stack([self.x, self.y], axis=-1) @ trans[:2, :2].T + trans[:2, 2]
        vxy = np.stack([self.vx, self.vy], axis=-1) @ trans[:2, :2].T
        self[..., self.x_index] = xy[..., 0]
        self[..., self.y_index] = xy[..., 1]
        self[..., self.vx_index] = vxy[..., 0]
        self[..., self.vy_index] = vxy[..., 1]
        self[..., self.heading_index] = self.heading - heading
    
    def inverse_transform(self, trans, heading):
        xy = (np.stack([self.x, self.y], axis=-1) - trans[:2, 2]) @ np.linalg.inv(trans[:2, :2].T)
        vxy = np.stack([self.vx, self.vy], axis=-1) @ np.linalg.inv(trans[:2, :2].T)
        self[..., self.x_index] = xy[..., 0]
        self[..., self.y_index] = xy[..., 1]
        self[..., self.vx_index] = vxy[..., 0]
        self[..., self.vy_index] = vxy[..., 1]
        self[..., self.heading_index] = self.heading + heading
    

class NpEgoState(np.ndarray):
    """A numpy array wrapper for ego state."""

    dim = 17
    time_index = 0
    x_index = 1
    y_index = 2
    heading_index = 3
    vel_lon_index = 4
    vel_lat_index = 5
    acc_lon_index = 6
    acc_lat_index = 7
    tire_steering_angle_index = 8
    yaw_rate_index = 9
    yaw_acc_index = 10
    wheel_base_index = 15

    @property
    def data(self):
        return self

    @property
    def time(self):
        # in seconds
        return self[..., 0]

    @property
    def x(self):
        """Real axle x coordinate."""
        return self[..., 1]

    @property
    def y(self):
        """Real axle y coordinate."""
        return self[..., 2]

    @property
    def heading(self):
        return self[..., 3]

    @property
    def vel_lon(self):
        return self[..., 4]

    @property
    def vel_lat(self):
        return self[..., 5]

    @property
    def acc_lon(self):
        return self[..., 6]

    @property
    def acc_lat(self):
        return self[..., 7]

    @property
    def tire_steering_angle(self):
        return self[..., 8]

    @property
    def yaw_rate(self):
        return self[..., 9]

    @property
    def yaw_acc(self):
        return self[..., 10]

    @property
    def width(self):
        return self[..., 11]

    @property
    def length(self):
        return self[..., 12]

    @property
    def front_length(self):
        return self[..., 13]

    @property
    def rear_length(self):
        return self[..., 14]

    @property
    def cog_position_from_rear_axle(self):
        return self[..., 15]

    @property
    def wheel_base(self):
        return self[..., 16]

    @property
    def height(self):
        return self[..., 17]

    @property
    def rear_axle_pose(self):
        return StateSE2(self.x, self.y, self.heading)

    @property
    def rear_axle_velocity_2d(self):
        return StateVector2D(self.vel_lon, self.vel_lat)

    @property
    def rear_axle_acceleration_2d(self):
        return StateVector2D(self.acc_lon, self.acc_lat)

    def bounding_box(self):
        """Get the bounding box of the ego vehicle.

        :return The bounding box of the ego vehicle, represented by 5 numbers:
            center_x, center_y, heading, half_length, half_width
        """
        # convert to center position
        center_x = self.x + self.rear_length * np.cos(self.heading)
        center_y = self.y + self.rear_length * np.sin(self.heading)
        half_length = self.length / 2
        half_width = self.width / 2
        heading = self.heading
        return np.stack([center_x, center_y, heading, half_length, half_width], axis=-1)

    def to_nuplan_ego_state(self) -> EgoState:
        rear_axle_pose = self.rear_axle_pose
        rear_axle_velocity_2d = self.rear_axle_velocity_2d
        rear_axle_acceleration_2d = self.rear_axle_acceleration_2d
        tire_steering_angle = self.tire_steering_angle
        time_point = TimePoint(int(self.time * 1e6))

        vehicle_parameters = VehicleParameters(
            width=self.width,
            front_length=self.front_length,
            rear_length=self.rear_length,
            wheel_base=self.wheel_base,
            height=self.height,
            cog_position_from_rear_axle=self.cog_position_from_rear_axle,
        )

        return EgoState.build_from_rear_axle(
            rear_axle_pose=rear_axle_pose,
            rear_axle_velocity_2d=rear_axle_velocity_2d,
            rear_axle_acceleration_2d=rear_axle_acceleration_2d,
            tire_steering_angle=tire_steering_angle,
            time_point=time_point,
            vehicle_parameters=vehicle_parameters,
            angular_vel=self.yaw_rate,
            angular_accel=self.yaw_acc,
        )

    def transform(self, trans, heading):
        xy = np.stack([self.x, self.y], axis=-1) @ trans[:2, :2].T + trans[:2, 2]
        vxy = np.stack([self.vel_lon, self.vel_lat], axis=-1) @ trans[:2, :2].T
        self[..., self.x_index] = xy[..., 0]
        self[..., self.y_index] = xy[..., 1]
        self[..., self.vel_lon_index] = vxy[..., 0]
        self[..., self.vel_lat_index] = vxy[..., 1]
        self[..., self.heading_index] = self.heading - heading

    def inverse_transform(self, trans, heading):
        xy = (np.stack([self.x, self.y], axis=-1) - trans[:2, 2]) @ np.linalg.inv(trans[:2, :2].T)
        vxy = np.stack([self.vel_lon, self.vel_lat], axis=-1) @ np.linalg.inv(trans[:2, :2].T)
        self[..., self.x_index] = xy[..., 0]
        self[..., self.y_index] = xy[..., 1]
        self[..., self.vel_lon_index] = vxy[..., 0]
        self[..., self.vel_lat_index] = vxy[..., 1]
        self[..., self.heading_index] = self.heading + heading

    def with_range(self, map_range, delta):
        assert delta > 0
        return np.where(np.abs(self.x) <= map_range, self, delta).view(NpEgoState)


def get_global_to_local_transform(pose: StateSE2):
    """
    Transforms from global to agent coordinate system. Used to convert coordinates of nearby agents
    relative to ego vehicle.
    :param pose: agents position and orientation in global coordinate system
    :return: global to local transformation matrix
    """
    x, y, heading = pose.x, pose.y, pose.heading
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)

    # transformation matrix from global to local ego vehicle coordinate system
    return np.array(
        [[cos_h, sin_h, -cos_h * x - sin_h * y], [-sin_h, cos_h, sin_h * x - cos_h * y], [0, 0, 1]],
        dtype=np.float32,
    )


def invert_dict(input_dict):
    return {v: k for k, v in input_dict.items()}


def decode_scene_tensor(
    scene_tensor,
) :
    return (scene_tensor * (2.0 * np.array(FEATURE_STD)) + np.array(FEATURE_MEANS))


def scene_tensor_to_dict(scene_tensor, idx2token):
    if isinstance(scene_tensor, torch.Tensor):
        scene_tensor = scene_tensor.detach().cpu().numpy()
    decoded_scene_tensor = decode_scene_tensor(scene_tensor)
    return {idx2token[i]: decoded_scene_tensor[i] for i in range(len(idx2token))}


def encode_scene_tensor(
    scene_tensor,
):
    """Encode scene tensor for model input."""
    return (scene_tensor - np.array(FEATURE_MEANS)) / (2.0 * np.array(FEATURE_STD))


def encode_agent(
    cls: str,
    agent_state,
) -> np.ndarray:
    """Encode agent state to a fixed feature vector."""
    if cls == "VEHICLE":
        return np.concatenate(
            [
                agent_state[:, 1:3],
                np.cos(agent_state[:, 3:4]),
                np.sin(agent_state[:, 3:4]),
                agent_state[:, 4:6],
                agent_state[:, 6:8],
            ],
            axis=-1,
        )
    elif cls == "PEDESTRIAN":
        return np.concatenate(
            [
                agent_state[:, 1:3],
                np.cos(agent_state[:, 3:4]),
                np.sin(agent_state[:, 3:4]),
                agent_state[:, 4:6],
                np.full_like(agent_state[:, 6:8], [1.0, 1.0]),
            ],
            axis=-1,
        )
    elif cls == "BICYCLE":
        return np.concatenate(
            [
                agent_state[:, 1:3],
                np.cos(agent_state[:, 3:4]),
                np.sin(agent_state[:, 3:4]),
                agent_state[:, 4:6],
                agent_state[:, 6:8],
            ],
            axis=-1,
        )


def _radian(d):
    """Convert degrees to radians."""
    return d * math.pi / 180


def _get_ego_state(scenario: AbstractScenario, iter: int):
    """Get ego state at a given iteration of a scenario.

    Returns:
        ego_state: EgoState.
    """
    ego_state = scenario.get_ego_state_at_iteration(iter)
    return ego_state


class PreparedScenario(AbstractModelFeature):
    """
    A scenario that has been preprocessed/prepared for multi-feature extraction.
    """

    def __init__(self):
        super().__init__()
        self._features = {}
        self._features_at_center = {}
        self._features_at_iteration = {}
        self._backup_features = {}

    def serialize(self) -> Dict[str, Any]:
        return {}

    def _populate_yaw_rate_and_acc(self):
        yaw_rate = np.zeros(self._ego_state.shape)
        yaw_acc = np.zeros(self._ego_state.shape)
        for i in range(1, len(self._ego_state)):
            dt = max(
                (self._time_stamps[i] - self._time_stamps[i - 1]) / 1e6, 1e-2
            )  # in seconds
            yaw_rate[i] = (self._ego_state[i].heading - self._ego_state[i - 1].heading) / dt
        for i in range(1, len(yaw_rate)):
            dt = max(
                (self._time_stamps[i] - self._time_stamps[i - 1]) / 1e6, 1e-2
            )  # in seconds
            yaw_acc[i] = (yaw_rate[i] - yaw_rate[i - 1]) / dt

        # fill the yaw_rate and acc in the ego state
        for i in range(len(self._ego_state)):
            self._ego_state[i][self._ego_state[i].yaw_rate_index] = yaw_rate[i]
            self._ego_state[i][self._ego_state[i].yaw_acc_index] = yaw_acc[i]

    @classmethod
    def deserialize(cls, data: Dict[str, Any]) -> AbstractModelFeature:
        return cls()

    @property
    def map_name(self) -> str:
        return self._map_name

    @property
    def mission_goal(self) -> StateSE2:
        return self._mission_goal

    def _populate_tire_steering_angle(self):
        # Populate tire steering angle for ego states.
        for ego_state in self._ego_state:
            # not populated tire steering angle
            if ego_state.tire_steering_angle == 0:
                # approximation: delta = L * w / V
                vel = np.linalg.norm([ego_state.vel_lon, ego_state.vel_lat])
                if vel > 0.1:
                    ego_state[ego_state.tire_steering_angle_index] = ego_state.wheel_base * ego_state.yaw_rate / vel

    def to_feature_tensor(self) -> AbstractModelFeature:
        return self

    def to_device(self, device: torch.device) -> AbstractModelFeature:
        return self

    def unpack(self) -> List[AbstractModelFeature]:
        return [self]

    def prepare_scenario(self, scenario: AbstractScenario,
                         iterations: range) -> None:
        """
        Prepare scenario by populating a feature cache.

        Note that this is a pre-processing step. It is called before features are computed.

        :param scenario: Scenario to prepare.
        :param iterations: Iterations to prepare.
        """
        # Extract scenario information
        self._scenario = scenario
        self._map_name = scenario.map_api.map_name
        self._mission_goal = scenario.get_mission_goal()
        self._db_interval = scenario.database_interval
        self._log_name = scenario.log_name
        self._scenario_token = scenario.token
        self._initial_iteration = iterations[0]
        self._total_iterations = iterations[-1] - iterations[0] + 1
        self._iterations = iterations

        # Process states
        vehicle_parameters = scenario._initial_ego_state.car_footprint.vehicle_parameters
        ego_states = scenario._map_name_ego_states(iterations)
        timestamps = scenario._map_iteration_to_time_point(iterations)

        # Convert to NpEgoState
        self._ego_state = [self._build_np_ego_state(ego_state, vehicle_parameters) for ego_state in ego_states]
        self._time_stamps = [t.time_us for t in timestamps]

        # Populate missing dynamics
        self._populate_yaw_rate_and_acc()
        self._populate_tire_steering_angle()

    def add_ego_state_at_iteration(self, ego_state: EgoState, iteration: int):
        """
        Replace the ego state of this scenario at a given iteration.

        :param ego_state: New ego state.
        :param iteration: Iteration at which to replace the ego state.
        """
        if iteration not in self._iterations:
            raise ValueError(f"Cannot replace ego state at iteration {iteration} because it was not included during preparation.")

        np_ego_state = self._build_np_ego_state(ego_state, ego_state.car_footprint.vehicle_parameters)
        index = self._iter_to_index(iteration)
        self._ego_state[index] = np_ego_state

    def _build_np_ego_state(self, ego_state: EgoState, vehicle_parameters: VehicleParameters) -> NpEgoState:
        """Build an NpEgoState from an EgoState."""
        return np.array([
            ego_state.time_point.time_us / 1e6,  # Convert to seconds
            ego_state.rear_axle.x,
            ego_state.rear_axle.y,
            ego_state.rear_axle.heading,
            ego_state.dynamic_car_state.rear_axle_velocity_2d.x,
            ego_state.dynamic_car_state.rear_axle_velocity_2d.y,
            ego_state.dynamic_car_state.rear_axle_acceleration_2d.x,
            ego_state.dynamic_car_state.rear_axle_acceleration_2d.y,
            ego_state.tire_steering_angle,
            0.0,  # yaw_rate - populated later
            0.0,  # yaw_acc - populated later
            vehicle_parameters.width,
            vehicle_parameters.length,
            vehicle_parameters.front_length,
            vehicle_parameters.rear_length,
            vehicle_parameters.cog_position_from_rear_axle,
            vehicle_parameters.wheel_base,
            vehicle_parameters.height,
        ]).view(NpEgoState)

    def get_offset(self) -> np.ndarray:
        """Get the offset of this scenario."""
        ego_state_start = self._ego_state[0]
        return np.array([ego_state_start.x, ego_state_start.y])

    def get_feature(self, feature_name: str) -> Any:
        """
        Get a generic scenario feature.

        :param feature_name: Name of the feature to retrieve.
        :return: The feature, if it exists.
        :raises MissingFeatureException: If the feature is missing.
        """
        if not self.feature_exists(feature_name):
            raise MissingFeatureException()

        return self._features[feature_name]

    def feature_exists(self, feature_name: str) -> bool:
        """
        Return whether a feature exists.

        :param feature_name: Name of the feature to check.
        :return: True if the feature exists, False otherwise.
        """
        return feature_name in self._features

    def add_feature(self, feature_name: str, feature_value: Any):
        """
        Add a feature to the scenario.

        :param feature_name: Name of the feature to add.
        :param feature_value: Value of the feature to add.
        """
        self._features[feature_name] = feature_value

    def get_feature_at_center(self, feature_name: str,
                              center: Tuple[int, int]) -> Any:
        """
        Get a feature centered at a particular location on a grid.

        :param feature_name: Name of the feature to retrieve.
        :param center: Center of the grid.
        :return: The feature, if it exists.
        :raises MissingFeatureAtCenterException: If the feature is missing.
        """
        if not self.feature_exists_at_center(feature_name, center):
            raise MissingFeatureAtCenterException()

        return self._features_at_center[feature_name][center]

    def feature_exists_at_center(self, feature_name: str,
                                 center: Tuple[int, int]) -> bool:
        """
        Return whether a feature exists at a particular center.

        :param feature_name: Name of the feature to check.
        :param center: Center of the grid.
        :return: True if the feature exists, False otherwise.
        """
        return feature_name in self._features_at_center and center in self._features_at_center[feature_name]

    def add_feature_at_center(self, feature_name: str, feature_value,
                              center: Tuple[int, int]):
        """
        Add a feature to the scenario at a particular center.

        :param feature_name: Name of the feature to add.
        :param feature_value: Value of the feature to add.
        :param center: Center of the grid.
        """
        if feature_name not in self._features_at_center:
            self._features_at_center[feature_name] = {}
        self._features_at_center[feature_name][center] = feature_value

    def get_feature_at_iteration(self, feature_name: str,
                                 iteration: int) -> Any:
        """
        Get a feature at a particular iteration.

        :param feature_name: Name of the feature to retrieve.
        :param iteration: Iteration at which to retrieve the feature.
        :return: The feature, if it exists.
        :raises MissingFeatureAtIterationException: If the feature is missing.
        """
        if not self.feature_exists_at_iteration(feature_name, iteration):
            raise MissingFeatureAtIterationException()

        return self._features_at_iteration[feature_name][iteration]

    def feature_exists_at_iteration(self, feature_name: str,
                                    iteration: int) -> bool:
        """
        Return whether a feature exists at a particular iteration.

        :param feature_name: Name of the feature to check.
        :param iteration: Iteration at which to check the feature.
        :return: True if the feature exists, False otherwise.
        """
        return feature_name in self._features_at_iteration and iteration in self._features_at_iteration[feature_name]

    def add_feature_at_iteration(self, feature_name: str, feature_value,
                                 iteration: int):
        """
        Add a feature to the scenario at a particular iteration.

        :param feature_name: Name of the feature to add.
        :param feature_value: Value of the feature to add.
        :param iteration: Iteration at which to add the feature.
        """
        if feature_name not in self._features_at_iteration:
            self._features_at_iteration[feature_name] = {}
        self._features_at_iteration[feature_name][iteration] = feature_value

    @property
    def log_name(self) -> str:
        return self._log_name

    @property
    def token(self) -> str:
        return self._scenario_token

    @property
    def database_interval(self) -> float:
        return self._db_interval

    @property
    def iterations(self) -> range:
        return self._iterations

    def get_mission_goal(self) -> StateSE2:
        return self._mission_goal

    def _iter_to_index(self, iteration: int) -> int:
        return iteration - self._initial_iteration

    def get_ego_state_at_iteration(self, iteration: int) -> NpEgoState:
        """
        Get the ego state of this scenario at a given iteration.

        :param iteration: Iteration at which to get the ego state.
        :return: Ego state at the given iteration.
        """
        if iteration not in self._iterations:
            raise ValueError(f"Cannot get ego state at iteration {iteration} because it was not included during preparation.")

        index = self._iter_to_index(iteration)
        return self._ego_state[index]

    def get_number_of_iterations(self) -> int:
        return self._total_iterations

    def get_time_point(self, iteration: int) -> TimePoint:
        """
        Get the time point corresponding to an iteration.

        :param iteration: Iteration.
        :return: Time point.
        """
        index = self._iter_to_index(iteration)
        return TimePoint(self._time_stamps[index])

    def backup_feature(self, feature_name: str):
        """
        Back up a feature of the scenario.

        :param feature_name: Name of the feature to back up.
        """
        if self.feature_exists(feature_name):
            self._backup_features[feature_name] = deepcopy(self.get_feature(feature_name))
        else:
            self._backup_features[feature_name] = NONEXISTENT_FEATURE

    def get_backup_feature(self, feature_name: str):
        """Get a backup feature."""
        return self._backup_features.get(feature_name, NONEXISTENT_FEATURE)

    def restore_feature(self, feature_name: str):
        """
        Restore a feature of the scenario from backup.

        :param feature_name: Name of the feature to restore.
        """
        backup = self.get_backup_feature(feature_name)
        if backup is NONEXISTENT_FEATURE:
            if self.feature_exists(feature_name):
                del self._features[feature_name]
        else:
            self.add_feature(feature_name, backup)


class ScenarioPreparer(ABC):
    """
    Interface for preparing scenarios for feature extraction.
    """

    @abstractmethod
    def prepare_scenario(self, scenario: AbstractScenario,
                         prepared_scenario: PreparedScenario,
                         iterations: range) -> None:
        """
        Prepare a scenario for feature extraction.

        :param scenario: Scenario to be prepared.
        :param prepared_scenario: Prepared scenario to be populated.
        :param iterations: Iterations to prepare for.
        """
        pass


class PreparedScenarioFeatureBuilder(ScenarioPreparer):

    @abstractmethod
    def prepare_scenario(self, scenario: AbstractScenario,
                         prepared_scenario: PreparedScenario,
                         iterations: range) -> None:
        """
        Prepare scenario for feature extraction.

        :param scenario: Scenario to be prepared.
        :param prepared_scenario: Prepared scenario to be populated.
        :param iterations: Iterations to prepare for.
        """
        pass

    @abstractmethod
    def get_features_from_prepared_scenario(
            self, scenario: PreparedScenario, iteration: int,
            ego_state: NpEgoState) -> AbstractModelFeature:
        """
        Extract a feature from a prepared scenario.

        :param scenario: Prepared scenario.
        :param iteration: Iteration at which to extract the feature.
        :param ego_state: Ego state.
        :return: Extracted feature.
        """
        pass 