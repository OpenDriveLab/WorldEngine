import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import TimeDuration, TimePoint
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
    SimulationIteration,
)
import torch
from ..common.enum import StateIndex, ego_state_to_state_array
from typing import Any, Dict, List, Set, Tuple, Type, Union

from .torch_lqr import TorchLQRTracker
from .torch_kinematic_bicycle import TorchKinematicBicycleModel
import time

class TorchSimulator:
    def __init__(
        self,
        dt: float = 0.1,
        num_frames: int = 40,
        estop: bool = False,
        soft_brake: bool = False,
        dtype=torch.float64,
    ) -> None:
        self.dt = dt
        self.interval = int(dt * 10)
        self.num_frames = num_frames
        self.motion_model = TorchKinematicBicycleModel()
        self.tracker = TorchLQRTracker(
            discretization_time=dt,
            tracking_horizon=int(1 / dt),
            estop=estop,
            soft_brake=soft_brake,
            dtype=dtype,
        )

    def warmup(self, candidate_trajectories: torch.Tensor, init_ego_state: List[EgoState]):
        B, N, _, _ = candidate_trajectories.shape
        device = candidate_trajectories.device
        
        rollout_states = torch.zeros((B, N, self.num_frames + 1, StateIndex.size()), dtype=torch.float32, device=device) # (B, N, 41, 11)
        
        for b in range(B): 
            rollout_states[b, :, 0] = torch.tensor(
                ego_state_to_state_array(init_ego_state[b]),
                dtype=torch.float64, device=device
            )            

        t_now = init_ego_state[0].time_point  # TimePoint(time_us=1623264828999896)
        delta_t = TimeDuration.from_s(self.dt)  # TimeDuration(0.1s) 0.1s

        current_iteration = SimulationIteration(t_now, 0)  # SimulationIteration(time_point=TimePoint(time_us=1623264828999896), index=0)
        next_iteration = SimulationIteration(t_now + delta_t, 1)  # SimulationIteration(time_point=TimePoint(time_us=1623264829099896), index=1)

        self.tracker.update(candidate_trajectories[:, :, :: self.interval])  # self.interval=1
        
        sampling_time: TimePoint = (
            next_iteration.time_point - current_iteration.time_point
        )  # TimePoint(time_us=100000)
        
        command_states = self.tracker.track_trajectory(
            current_iteration,
            next_iteration,
            rollout_states[:, :, 0],
        )
        
        rollout_states[:, :, 0] = self.motion_model.propagate_state(
            states=rollout_states[:, :, 0],
            command_states=command_states,
            sampling_time=sampling_time,
        )
        
        current_iteration = next_iteration
        next_iteration = SimulationIteration(
            current_iteration.time_point + delta_t, 1 + 0
        )
        
        
    def forward(self, candidate_trajectories: torch.Tensor, init_ego_state: List[EgoState]):
        """
        Args:
            # candidate_trajectories: (N, 80+1, 3), sampled at 10 Hz
            candidate_trajectories: (B, N, 80+1, 3)
            init_ego_state: List[EgoState] * B
        """
        B, N, _, _ = candidate_trajectories.shape
        rollout_states = torch.zeros((B, N, self.num_frames + 1, StateIndex.size()), dtype=torch.float64, device="cuda")
        for b in range(B): 
            rollout_states[b, :, 0] = torch.tensor(
                ego_state_to_state_array(init_ego_state[b]),
                dtype=torch.float64, device="cuda"
            )     
            
        t_now = TimePoint(time_us=1623264828999896)
        delta_t = TimeDuration.from_s(self.dt)  # TimeDuration(0.1s) 0.1s

        current_iteration = SimulationIteration(t_now, 0)  # SimulationIteration(time_point=TimePoint(time_us=1623264828999896), index=0)
        next_iteration = SimulationIteration(t_now + delta_t, 1)  # SimulationIteration(time_point=TimePoint(time_us=1623264829099896), index=1)

        self.tracker.update(candidate_trajectories[:, :, :: self.interval])  # self.interval=1
        
        for t in range(1, self.num_frames + 1):
            sampling_time: TimePoint = (
                next_iteration.time_point - current_iteration.time_point
            )  # TimePoint(time_us=100000)
            
            command_states = self.tracker.track_trajectory(
                current_iteration,
                next_iteration,
                rollout_states[:, :, t - 1],
            )
            
            rollout_states[:, :, t] = self.motion_model.propagate_state(
                states=rollout_states[:, :, t - 1],
                command_states=command_states,
                sampling_time=sampling_time,
            )
            
            current_iteration = next_iteration
            next_iteration = SimulationIteration(
                current_iteration.time_point + delta_t, 1 + t
            )
        return rollout_states
