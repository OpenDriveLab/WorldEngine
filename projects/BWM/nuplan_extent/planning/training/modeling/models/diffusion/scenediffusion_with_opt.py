"""
This file contains an implementation of the pseudocode from the paper
"Simple Diffusion: End-to-End Diffusion for High Resolution Images"
by Emiel Hoogeboom, Tim Salimans, and Jonathan Ho.

Reference:
Hoogeboom, E., Salimans, T., & Ho, J. (2023).
Simple Diffusion: End-to-End Diffusion for High Resolution Images.
Retrieved from https://arxiv.org/abs/2301.11093
"""

import math
from typing import Optional
import os
import torch
import torch.nn as nn
from torch.special import expm1
import numpy as np
from nuplan_extent.planning.training.preprocessing.features.scene_tensor import (
    FEATURE_STD,
    FEATURE_MEANS,
    decode_scene_tensor,
    encode_scene_tensor,
    unnormalize_roadgraph
)
from nuplan_extent.planning.training.modeling.models.tokenizers.base_tokenizer_utils import (
    check_collision,
)
from collections import namedtuple
from .models.utils import linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule, extract, EinopsWrapper
from torch.amp import autocast
from torch.nn import functional as F

import casadi as ca
from typing import List


# helper
def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))

ModelPrediction = namedtuple("ModelPrediction", ["pred_noise", "pred_x_start", "model_out"])


class TrajectoryOptimizationError(RuntimeError):
    """A candidate must not be saved after its dynamics optimization fails."""


def solve_trajectory(solver, stage, **kwargs):
    """Expose solver failures to the generation loop instead of returning input."""
    try:
        solution = solver(**kwargs)
        stats = solver.stats()
        if not stats.get("success", False):
            raise TrajectoryOptimizationError(
                f"{stage} optimization failed: {stats.get('return_status', 'unknown status')}"
            )
        result = solution['x'].full().flatten()
        if not np.isfinite(result).all():
            raise TrajectoryOptimizationError(f"{stage} optimization returned non-finite states")
        return result
    except TrajectoryOptimizationError:
        raise
    except RuntimeError as error:
        raise TrajectoryOptimizationError(f"{stage} optimization raised: {error}") from error


def visualize_trajectories(trajectories, mask, map_tensor,num, save_path="trajectories.png"):
    import numpy as np
    import matplotlib.pyplot as plt
    # import pdb;pdb.set_trace()
    # visualize_trajectories(scene_tensor, mask, raw_map, num, save_path)
    # scene_tensor: [b,na,nt,ndim], mask: [b,na,nt], raw_map: [b,nm,2], num: int, save_path: str
    # scene_tensor and raw_map are both normalized while input
    trajectories = trajectories[0, :num, :, :4].cpu().detach().numpy() # na,nt,ndim
    mask = mask[0, :num, :].cpu().detach().numpy().astype(bool) # na,nt
    map_tensor = map_tensor[0,:,:2].cpu().detach().numpy() # nm,nt,2
    
    trajectories = decode_scene_tensor(trajectories)
    map_mask = ~ (map_tensor == 50).all(axis=-1) # nm,nt
    map_tensor = unnormalize_roadgraph(map_tensor)
    plt.figure(figsize=(8, 6))
    plt.scatter(map_tensor[map_mask, 0], map_tensor[map_mask, 1], marker=".", alpha=0.3, color='lightgrey')
    
    for i in range(trajectories.shape[0]):  # iterate over each trajectory 
        x = trajectories[i, mask[i], 0]  # extract x
        y = trajectories[i, mask[i], 1]  # extract y
        cos_h = trajectories[i, mask[i], 2]  # extract cos(heading)
        sin_h = trajectories[i, mask[i], 3]  # extract sin(heading) 
        if mask[i].sum() == 0:
            continue
        plt.plot(x, y, marker="o", linestyle="-", label=f"Trajectory {i+1}", alpha=0.7)  # plot trajectory
        for j in range(0, x.shape[0], 5):  # plot arrows every 5 points
            plt.arrow(x[j], y[j], 0.3 * cos_h[j], 0.3 * sin_h[j], head_width=0.1, color="black")


    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.title("Trajectory Visualization")
    plt.legend(loc="best", fontsize=8, frameon=False)
    plt.grid(True)

    plt.savefig(save_path, dpi=300)  
    plt.close()

class simpleDiffusion(nn.Module):
    def __init__(
        self,
        model,
        # image_size,
        noise_size=64,
        pred_param="v",
        schedule="shifted_cosine",
        steps=512,
        uncertainty_scale=1.0,
        condition_time=5,
        scheduling_matrix="full_sequence",
        final_step=True,
        fill_scene_tensor=True,
        constrain_mode=['clip'],
        constrain_gamma=1.0,
        loss_factor=[1.0, 0.0, 0.0, 0.0],
        distill=False,
    ): 
        super().__init__()
        self.distill = distill
        self.constraint_gamma = constrain_gamma
        self.loss_factor = loss_factor
        self.constrain_mode=constrain_mode
        # Training objective
        assert pred_param in [
            "v",
            "eps",
        ], "Invalid prediction parameterization. Must be 'v' or 'eps'"
        self.pred_param = pred_param

        # Sampling schedule
        assert schedule in [
            "cosine",
            "shifted_cosine",
        ], "Invalid schedule. Must be 'cosine' or 'shifted_cosine'"
        self.schedule = schedule
        self.noise_d = noise_size
        self.image_d = 128
        # self.image_d = image_size

        # Model
        assert isinstance(
            model, nn.Module
        ), "Model must be an instance of torch.nn.Module."
        self.model = model

        num_params = sum(p.numel() for p in self.model.parameters())
        print(f"Number of parameters: {num_params}")

        # Steps
        self.steps = steps
        self.uncertainty_scale = uncertainty_scale
        self.condition_time = condition_time
        self.scheduling_matrix = scheduling_matrix
        self.final_step = final_step
        self.fill_scene_tensor = fill_scene_tensor

        # optimization
        self.routes_tensor = None
        self.routes_mask = None

    def logsnr_schedule_cosine(self, t, logsnr_min=-15, logsnr_max=15):
        """
        Function to compute the logSNR schedule at timepoint t with cosine:

        logSNR(t) = -2 * log (tan (pi * t / 2))


        logsnr_t = -2 * log(tan(t_min + t * (t_max - t_min)))

        Args:
        t (int): The timepoint t.
        logsnr_min (int): The minimum logSNR value.
        logsnr_max (int): The maximum logSNR value.

        Returns:
        logsnr_t (float): The logSNR value at timepoint t.
        """
        logsnr_max = logsnr_max + math.log(self.noise_d / self.image_d)
        logsnr_min = logsnr_min + math.log(self.noise_d / self.image_d)
        t_min = math.atan(math.exp(-0.5 * logsnr_max))
        t_max = math.atan(math.exp(-0.5 * logsnr_min))

        logsnr_t = -2 * log(torch.tan(torch.tensor(t_min + t * (t_max - t_min))))

        return logsnr_t

    def logsnr_schedule_cosine_shifted(self, t):
        """
        Function to compute the logSNR schedule at timepoint t with shifted cosine:

        logSNR_shifted(t) = logSNR(t) + 2 * log(noise_d / image_d)

        Args:
        t (int): The timepoint t.
        image_d (int): The image dimension.
        noise_d (int): The noise dimension.

        Returns:
        logsnr_t_shifted (float): The logSNR value at timepoint t.
        """
        logsnr_t = self.logsnr_schedule_cosine(t)
        logsnr_t_shifted = logsnr_t + 2 * math.log(self.noise_d / self.image_d)

        return logsnr_t_shifted

    def diffuse(self, x, alpha_t, sigma_t):
        """
        Function to diffuse the input tensor x to a timepoint t with the given alpha_t and sigma_t.

        Args:
        x (torch.Tensor): The input tensor to diffuse.
        alpha_t (torch.Tensor): The alpha value at timepoint t.
        sigma_t (torch.Tensor): The sigma value at timepoint t.

        Returns:
        z_t (torch.Tensor): The diffused tensor at timepoint t.
        eps_t (torch.Tensor): The noise tensor at timepoint t.
        """
        eps_t = torch.randn_like(x)

        z_t = alpha_t * x + sigma_t * eps_t

        return z_t, eps_t

    def clip(self, x):
        """
        Function to clip the input tensor x to the range [-1, 1].

        Args:
        x (torch.Tensor): The input tensor to clip.

        Returns:
        x (torch.Tensor): The clipped tensor.
        """
        return torch.clamp(x, -1, 1)

    def constrain(self, x, mode=['clip'], window=3, gamma=0.4,
                raw_map=None, valid_mask=None, 
                threshold=2.7/(2*FEATURE_STD[0]), separation_distance=2.5,
                keep_mask=None, scene_tensor=None):
        
        if type(mode) is list:
            if type(gamma) is not list:
                gamma = [gamma] * len(mode)
            assert len(mode) == len(gamma), "mode and gamma must have the same length, but got {} and {}".format(len(mode), len(gamma))
            for m,g in zip(mode,gamma):
                x=self.constrain(x,m,window,g,raw_map,valid_mask,threshold,separation_distance,keep_mask,scene_tensor)
            return x

        B, NA, NT, D = x.shape
        
        if mode == 'keep':
            x[keep_mask.bool()] = scene_tensor[keep_mask.bool()]
            return x

        elif mode == 'clip':
            x = self.clip(x)
            return x

        elif mode == 'velocity':  # Update positions using the predicted velocities.
            x_pred = decode_scene_tensor(x) # [b, na, nt, dim]
            
            def compute_trajectory(velocity_matrix, start_point, t=0.5):
                trajectory = torch.zeros(velocity_matrix.shape, device=velocity_matrix.device)
                trajectory[..., 0, :] = start_point
                for i in range(velocity_matrix.shape[2]-1):
                    trajectory[...,i + 1,:] = trajectory[...,i,:] + velocity_matrix[...,i,:]*t
                return trajectory          
            
            x_pred[...,4:,:2] = torch.where(valid_mask[...,4:5,None].repeat(1,1,17,2).bool(), 
                                            compute_trajectory(x_pred[...,4:,4:6], x_pred[...,4,:2]), 
                                            x_pred[...,4:,:2])
            x_pred = encode_scene_tensor(x_pred)

        elif mode == 'sma':  # Smooth positions using a moving average.
            if window is None or NT<window:
                raise ValueError(f"window is illegal,got {window}")
            x_pred=[]
            for t in range(NT-window+1):
                x_avg= (x[:,:,t:t+window]*valid_mask.unsqueeze(-1)[:,:,t:t+window]).sum(-2) / valid_mask[:,:,t:t+window].sum(-1).unsqueeze(-1)
                x_avg = torch.nan_to_num(x_avg, nan=0.0)
                x_pred.append(x_avg)
            x_pred=torch.cat([x[:,:,0:window-1,:],torch.stack(x_pred,dim=2)],dim=2)  

        elif mode == 'collision':
            def resolve_collision(vehicle1, vehicle2, separation_distance=3.):
                # Calculate the centers of the two vehicles
                center1 = vehicle1[:2]  # (x, y)
                center2 = vehicle2[:2]  # (x, y)
                # Calculate the vector between the two vehicles
                delta = center2 - center1
                distance = np.linalg.norm(delta)
                # If the vehicles are closer than the separation distance, adjust their positions
                if distance < separation_distance:
                    direction = delta / distance  # Normalize the direction vector
                    vehicle1[:2] -= direction * (separation_distance - distance) / 2  # Move vehicle1 away
                    vehicle2[:2] += direction * (separation_distance - distance) / 2  # Move vehicle2 away
                return vehicle1, vehicle2  # Return the updated positions of the vehicles

            # After this, you can continue processing the vehicle states in x_pred
            x_pred = np.array(x.cpu())
            x_pred = decode_scene_tensor(x_pred)
            # B,NA,NT,D
            x_pred = np.swapaxes(x_pred,1,2) # B,NT,NA,C
            x_pred = np.reshape(x_pred,(B*NT,NA,D))
            valid_mask = np.reshape(np.swapaxes(np.array(valid_mask.cpu()),1,2),(B*NT,NA))

            # Main loop for processing vehicles
            for b in range(B * NT):
                for a in range(NA):
                    if not valid_mask[b, a]:  # Skip if the vehicle is not valid
                        continue
                    vehicle1 = x_pred[b,a]
                    # Get the current vehicle's state
                    xa, ya, cos_a, sin_a, _, _, la, wa = vehicle1
                    # Check for collisions with other vehicles
                    for other_a in range(NA):
                        if other_a == a or not valid_mask[b, other_a]:  # Skip if it's the same vehicle or not valid
                            continue
                        vehicle2 = x_pred[b,other_a]
                        xb, yb, cos_b, sin_b, _, _, lb, wb = vehicle2
                        ha, hb = np.arctan2(sin_a, cos_a), np.arctan2(sin_b, cos_b)

                        if check_collision(np.array([xa, ya, ha, wa, la]), np.array([xb, yb, hb, wb, lb])):  # If a collision is detected
                            # Call the collision resolution function and receive updated positions
                            vehicle1, vehicle2 = resolve_collision(vehicle1,vehicle2,separation_distance)
                            # Update the vehicle positions in x_pred
                            x_pred[b, a] = vehicle1
                            x_pred[b, other_a] = vehicle2
            valid_mask=valid_mask.reshape(B,NT,NA)
            valid_mask=torch.tensor(valid_mask).permute(0,2,1)
            x_pred=x_pred.reshape(B,NT,NA,D)
            x_pred = encode_scene_tensor(torch.tensor(x_pred).permute(0,2,1,3))
            return x_pred.to(dtype=x.dtype, device=x.device)

        elif mode == 'map':  # Constrain positions using the nearest map points.
            if raw_map is None or 0 in raw_map.shape:
                x_pred = x
                print('No valid map provided, skip map constraint')
            else: 
                # only constrain the x,y channel
                x_pred = torch.clone(x[...,:2]) # retail the x,y feature
                x_pred = x_pred.reshape(B,-1,2)
                encoded_map = raw_map[...,:2]
                # find the closet map anchor point for agent at any 
                agent_num,map_num = x_pred.shape[1],encoded_map.shape[1]
                anchor_pred = x_pred.unsqueeze(2).repeat(1,1,map_num,1) - encoded_map.unsqueeze(1).repeat(1,agent_num,1,1)
                min_index = torch.argmin(torch.norm(anchor_pred, dim=-1), dim=-1)
                # index out closet anchor map point
                anchor_pred = encoded_map[torch.arange(min_index.shape[0]).unsqueeze(-1).expand_as(min_index),min_index]
                replace_mask = torch.norm(anchor_pred-x_pred,dim=-1)>threshold
                x_pred[replace_mask] = anchor_pred[replace_mask]
                x_pred = x_pred.reshape(B,NA,NT,2)
                x_pred = torch.cat([x_pred,x[...,2:]],dim=-1)
        else:
            raise ValueError('Unsupported mode')
        
        # if velocity < 0.5, keep token consistent
        consist_mask = torch.norm(decode_scene_tensor(x)[...,4:6],dim=-1) <= 0.7
        consist_mask = consist_mask.unsqueeze(-1).repeat(1,1,1,x_pred.shape[-1]).bool()
        x_pred[consist_mask] = x[consist_mask]

        return x + gamma * (x_pred.to(dtype=x.dtype, device=x.device) - x)

    @torch.no_grad()
    def ddpm_sampler_step(self, input_features, z_t, pred, valid_mask, keep_mask, logsnr_t, logsnr_s, grad_list=None,
                          constrain={'mode':['clip']}, optimization=True, forward_simulation=True):
        """
        Compute the mean and variance for a denoising update that skips steps.
        Function to perform a single step of the DDPM sampler.

        Args:
        z_t (torch.Tensor): The diffused tensor at timepoint t.
        pred (torch.Tensor): The predicted value from the model (v or eps).
        logsnr_t (float): The logSNR value at timepoint t.
        logsnr_s (float): The logSNR value at the sampling timepoint s.

        Returns:
        z_s (torch.Tensor): The diffused tensor at sampling timepoint s.
        """
        c = -expm1(logsnr_t - logsnr_s)
        alpha_t = torch.sqrt(torch.sigmoid(logsnr_t))
        alpha_s = torch.sqrt(torch.sigmoid(logsnr_s))
        sigma_t = torch.sqrt(torch.sigmoid(-logsnr_t))
        sigma_s = torch.sqrt(torch.sigmoid(-logsnr_s))
        recip_alpha_t = torch.sqrt(1.0 / torch.sigmoid(logsnr_t))
        recipml_alpha_t = torch.sqrt(1.0 / torch.sigmoid(logsnr_t) - 1.0)

        if self.pred_param == "v":
            x_pred = alpha_t * z_t - sigma_t * pred # pred_x_start
            pred_noise = (recip_alpha_t * z_t - x_pred) / recipml_alpha_t  # pred_noise
        elif self.pred_param == "eps":
            x_pred = (z_t - sigma_t * pred) / alpha_t

        constrain = {'mode': []}
        x_pred = self.constrain(x_pred, **constrain)

        x_pred = self.optimization_constrain(input_features, x_pred, keep_mask, valid_mask, optimization, forward_simulation)

        if grad_list is not None:
            [grad, x_t, target] = grad_list
            mu = alpha_s * (z_t * (1 - c) / alpha_t + c * x_pred) - grad*300  # Apply optional guidance directly to the mean.
        else:
            mu = alpha_s * (z_t * (1 - c) / alpha_t + c * x_pred)
        
        variance = (sigma_s**2) * c  # Variance formula from Simple Diffusion.

        return mu, variance, x_pred


    def optimization_constrain(self,
                               input_features,
                               x_pred,
                               keep_mask,
                               valid_mask,
                               optimization,
                               forward_simulation):
        if optimization:
            x_pred[keep_mask.bool()] = input_features.tensor[keep_mask.bool()]
            if self.routes_tensor is None:
                self.compute_routes_tensor(input_features)

            has_initial = valid_mask[..., :6].any(dim=-1, keepdim=True)  # shape (B, N, 1)
            op_valid_mask =torch.logical_and(valid_mask.bool(), has_initial)


            # raw optimization
            x_pred = self.scene_nlp_optimization(
                        z_t=decode_scene_tensor(x_pred),
                        keep_mask=keep_mask,
                        valid_mask=op_valid_mask
                        )

            # forward simulation
            if forward_simulation:
                x_pred = self.forward_simulation(x_pred, keep_mask, op_valid_mask)

            x_pred = encode_scene_tensor(x_pred)

        return x_pred

    def compute_routes_tensor(
            self,
            input_features,
            max_hop: int = 8,
            connect_thresh: float = 0.5,
            n_route: int = 100,
            n_point: int = 200
    ) -> torch.Tensor:
        road_graph = unnormalize_roadgraph(input_features.road_graph.clone())
        road_graph_validity = input_features.road_graph_validity

        B, n_poly, n_pts, _ = road_graph.shape
        device = road_graph.device
        dtype = road_graph.dtype

        routes_tensor = torch.zeros(B, n_route, n_point, 3, device=device, dtype=dtype)
        routes_mask = torch.zeros(B, n_route, device=device, dtype=torch.bool)

        def sample_and_heading(coords: torch.Tensor) -> torch.Tensor:
            deltas = coords[1:] - coords[:-1]
            seg_len = torch.norm(deltas, dim=1)
            cum_len = torch.cat([torch.zeros(1, device=device), seg_len.cumsum(0)])
            total = cum_len[-1].item()
            if total == 0:
                pts = coords[0].unsqueeze(0).repeat(n_point, 1)
                heads = torch.zeros(n_point, device=device)
                return torch.cat([pts, heads.unsqueeze(1)], dim=1)

            target = torch.linspace(0, total, n_point, device=device)
            idx = torch.searchsorted(cum_len, target)
            idx0 = torch.clamp(idx - 1, 0, coords.size(0) - 2)
            idx1 = torch.clamp(idx, 1, coords.size(0) - 1)
            t = (target - cum_len[idx0]) / (cum_len[idx1] - cum_len[idx0])
            p0, p1 = coords[idx0], coords[idx1]
            pts = p0 + (p1 - p0) * t.unsqueeze(1)

            diffs = pts[1:] - pts[:-1]
            heads = torch.atan2(diffs[:, 1], diffs[:, 0])
            heads = torch.cat([heads, heads[-1:]], dim=0)
            return torch.cat([pts, heads.unsqueeze(1)], dim=1)

        for b in range(B):
            valid_idx_list, start_pts, end_pts = [], [], []
            for i in range(n_poly):
                point_valid = road_graph_validity[b, i].any(dim=-1)  # (n_pts,)
                vi = torch.nonzero(point_valid, as_tuple=True)[0]
                if vi.numel() == 0:
                    continue
                start_i, end_i = vi[0].item(), vi[-1].item()
                start_pts.append(road_graph[b, i, start_i, :2])
                end_pts.append(road_graph[b, i, end_i, :2])
                valid_idx_list.append(i)

            if not valid_idx_list:
                continue

            start_pts = torch.stack(start_pts, dim=0)  # (n_valid,2)
            end_pts = torch.stack(end_pts, dim=0)  # (n_valid,2)
            n_valid = len(valid_idx_list)

            ei = end_pts[:, None, :]  # (n_valid,1,2)
            sj = start_pts[None, :, :]  # (1,n_valid,2)
            adj = torch.norm(ei - sj, dim=-1) < connect_thresh

            in_deg = adj.sum(dim=0)  # (n_valid,)

            routes: List[List[int]] = []

            def dfs(path: List[int]):
                last = path[-1]
                extended = False
                for nxt in torch.nonzero(adj[last], as_tuple=True)[0].tolist():
                    if nxt not in path and len(path) < max_hop:
                        dfs(path + [nxt])
                        extended = True
                if not extended:
                    routes.append([valid_idx_list[k] for k in path])

            starts = torch.nonzero(in_deg == 0, as_tuple=True)[0].tolist()
            for s in starts:
                dfs([s])

            for r, route in enumerate(routes[:n_route]):
                coords_list = []
                for idx in route:
                    point_valid = road_graph_validity[b, idx].any(dim=-1)  # (n_pts,)
                    # Then filter the coordinates using the mask.
                    pts = road_graph[b, idx, :, :2][point_valid]  # (n_valid_pts,2)
                    if pts.numel() > 0:
                        coords_list.append(pts)
                if not coords_list:
                    continue
                coords_seq = torch.cat(coords_list, dim=0)
                if coords_seq.shape[0] < 2:
                    continue
                routes_tensor[b, r] = sample_and_heading(coords_seq)
                routes_mask[b, r] = True

        self.routes_tensor = routes_tensor
        self.routes_mask = routes_mask

    def assign_agent_routes(
            self,
            z_t: torch.Tensor,  # (B, n_agents, T, 8)
            valid_mask: torch.Tensor,  # (B, n_agents, T)
            angle_thresh: float = math.pi / 3,  # 60°
            disp_thresh: float = 20.0  # 20 m
    ) -> torch.Tensor:
        B, N, T, _ = z_t.shape
        _, R, P, _ = self.routes_tensor.shape

        device = z_t.device
        out = torch.full((B, N), -1, dtype=torch.long, device=device)

        for b in range(B):
            valid_routes = torch.nonzero(self.routes_mask[b], as_tuple=True)[0]  # (R_valid,)
            if valid_routes.numel() == 0:
                continue

            vm = valid_mask[b]  # (N, T)
            z = z_t[b, ..., :2]  # (N, T, 2)
            cos = z_t[b, ..., 2]  # (N, T)
            sin = z_t[b, ..., 3]  # (N, T)
            yaw = torch.atan2(sin, cos)  # (N, T)

            for i in range(N):
                t_valid = torch.nonzero(vm[i], as_tuple=True)[0]  # (Tv,)
                if t_valid.numel() == 0:
                    continue

                pos0 = z[i, t_valid[0]]  # (2,)
                yaw0 = yaw[i, t_valid[0]].item()
                disp = torch.norm(z[i, t_valid[-1]] - pos0)
                if disp < disp_thresh:
                    continue

                pts = self.routes_tensor[b, valid_routes, :, :2]  # (Rv, P, 2)
                heads = self.routes_tensor[b, valid_routes, :, 2]  # (Rv, P)

                #   (Rv, P) - (1,1,2) -> (Rv, P)
                d0 = torch.norm(pts - pos0.view(1, 1, 2), dim=2)  # (Rv, P)
                idx0 = torch.argmin(d0, dim=1)  # (Rv,)

                head0 = heads[torch.arange(idx0.size(0), device=device), idx0]  # (Rv,)
                ang_diff = ((yaw0 - head0 + math.pi) % (2 * math.pi)) - math.pi
                mask_angle = ang_diff.abs() <= angle_thresh  # (Rv,)

                if not mask_angle.any():
                    continue

                sel_routes = valid_routes[mask_angle]  # (K,)
                K = sel_routes.size(0)
                sel_pts = pts[mask_angle]  # (K, P, 2)

                pos_valid = z[i, t_valid]  # (Tv, 2)
                pos_batch = pos_valid.unsqueeze(0).expand(K, -1, -1)  # (K, Tv,2)
                dists = torch.cdist(pos_batch, sel_pts)  # (K, Tv, P)
                min_d, _ = dists.min(dim=2)  # (K, Tv)
                scores = min_d.sum(dim=1)  # (K,)

                best_idx = torch.argmin(scores).item()  # 0..K-1
                out[b, i] = sel_routes[best_idx]

        return out

    def optimize_nlp_agent_forward(
            self,
            z_i_pred,  # (T, 8)
            z_i_ref,
            z_others_pred,  # (M, T, 8)
            valid_others,  # (M, T)
            keep_i,  # (T, 8)
            valid_i,  # (T,)
            dt=0.5,
            dt_opt=0.1,
            a_min=-8.0, a_max=4.0,
            delta_min=-0.6, delta_max=0.6,
            safe_dist=1.0,
            pos_weight=1.0,
            lat_weight=1000.0,
            heading_weight=10000.0,
            vel_weight=0.0,
            control_a_weight=1.0,
            control_del_weight=10.0 * 2,
            control_ddel_weight=50.0 * 2,
            w_obs=10000.0,
            v_static_thresh=1.0,
            angle_thresh=np.deg2rad(60)
    ):
        if not np.any(np.asarray(valid_i, dtype=bool) & ~keep_i.any(axis=1)):
            return z_i_pred.copy()
        T = z_i_pred.shape[0]
        ratio = int(dt / dt_opt)
        T_opt = (T - 1) * ratio + 1

        orig_valid = np.where(valid_i)[0]
        if len(orig_valid) == 0:
            return z_i_pred.copy()

        x_ref = z_i_pred[:, 0]
        y_ref = z_i_pred[:, 1]
        v_ref = np.hypot(z_i_pred[:, 4], z_i_pred[:, 5])
        phi = np.arctan2(z_i_pred[:, 3], z_i_pred[:, 2])
        phi = np.unwrap(phi)
        f0 = orig_valid[0]
        off = ((phi[f0] + np.pi) % (2 * np.pi) - np.pi) - phi[f0]
        phi_ref = phi + off

        x_exp = z_i_ref[:, 0]
        y_exp = z_i_ref[:, 1]
        v_exp = np.hypot(z_i_ref[:, 4], z_i_ref[:, 5])
        phi = np.arctan2(z_i_ref[:, 3], z_i_ref[:, 2])
        phi = np.unwrap(phi)
        f0 = orig_valid[0]
        off = ((phi[f0] + np.pi) % (2 * np.pi) - np.pi) - phi[f0]
        phi_exp = phi + off

        collision_map = {t: [] for t in orig_valid}
        M = z_others_pred.shape[0]
        for j in range(M):
            for t in orig_valid:
                if not valid_others[j, t] or v_ref[t] <= v_static_thresh:
                    continue

                vx_t = z_others_pred[j, t, 4]
                vy_t = z_others_pred[j, t, 5]
                speed_t = np.hypot(vx_t, vy_t)
                dx_c = z_others_pred[j, t, 0] - x_ref[t]
                dy_c = z_others_pred[j, t, 1] - y_ref[t]
                fx, fy = np.cos(phi_ref[t]), np.sin(phi_ref[t])
                proj = fx * dx_c + fy * dy_c
                dist_c = np.hypot(dx_c, dy_c)
                ang = np.arccos(np.clip(proj / (dist_c), -1.0, 1.0))
                if not (speed_t <= v_static_thresh or ang < angle_thresh):
                    continue

                a_obs = z_others_pred[j, t, 6] / 2
                b_obs = z_others_pred[j, t, 7] / 2
                r_circle = z_i_pred[t, 7] / 2 + safe_dist
                d_front = z_i_pred[t, 6] / 2 - z_i_pred[t, 7] / 2
                d_rear = -d_front

                A = a_obs + r_circle
                B = b_obs + r_circle
                sf = lf = 10

                x_o, y_o = z_others_pred[j, t, 0], z_others_pred[j, t, 1]
                c, s_ = np.cos(phi_ref[t]), np.sin(phi_ref[t])
                x_f = x_ref[t] + d_front * c
                y_f = y_ref[t] + d_front * s_
                x_r = x_ref[t] + d_rear * c
                y_r = y_ref[t] + d_rear * s_

                for x_c, y_c in ((x_f, y_f), (x_r, y_r)):
                    dx = x_c - x_o
                    dy = y_c - y_o
                    u1 = c * dx + s_ * dy
                    u2 = -s_ * dx + c * dy
                    if (u1 / A) ** sf + (u2 / B) ** lf < 1.0:
                        collision_map[t].append((j, A, B, sf, lf, x_o, y_o, d_front, d_rear))
                        break

        if all(len(collision_map[t]) == 0 for t in orig_valid):
            return z_i_pred.copy()

        valid_opt = np.zeros(T_opt, bool)
        runs = []
        s = prev = orig_valid[0]
        for t in orig_valid[1:]:
            if t == prev + 1:
                prev = t
            else:
                runs.append((s, prev))
                s = t
                prev = t
        runs.append((s, prev))
        for a, b in runs:
            for k in range(a*ratio, b*ratio + 1):
                valid_opt[k] = True

        collision_map_opt = {}
        for t in orig_valid:
            k = t * ratio
            if valid_opt[k] and collision_map[t]:
                collision_map_opt[k] = collision_map[t].copy()

        var_idx = {}
        cnt = 0
        for k in range(T_opt):
            if valid_opt[k]:
                var_idx[('x', k)] = slice(cnt, cnt+4)
                cnt += 4
        for k in range(T_opt-1):
            if valid_opt[k] and valid_opt[k+1]:
                var_idx[('u', k, k+1)] = slice(cnt, cnt+2)
                cnt += 2

        coll_pairs = [
            (k, j, A, B, sf, lf, x_o, y_o, d_front, d_rear)
            for k, lst in collision_map_opt.items()
            for (j, A, B, sf, lf, x_o, y_o, d_front, d_rear) in lst
        ]
        n_slack = len(coll_pairs) * 2
        slack_slice = slice(cnt, cnt + n_slack)
        cnt_new = cnt + n_slack

        w = ca.SX.sym('w', cnt_new)
        g, lbg, ubg = [], [], []
        J = 0

        for t in orig_valid:
            k0 = t * ratio
            sl = var_idx.get(('x', k0))
            if sl is None:
                continue
            xi = w[sl]
            J += pos_weight * ((xi[0] - x_exp[t])**2 + (xi[1] - y_exp[t])**2)
            J += vel_weight * (xi[3] - v_exp[t])**2

            ang_diff =xi[2] - phi_exp[t]
            g.append(ang_diff)
            lbg.append(-np.pi / 3)
            ubg.append(+np.pi / 3)
            J += heading_weight * ang_diff ** 2

            n_x = -ca.sin(phi_exp[t])
            n_y = ca.cos(phi_exp[t])
            e_lat = n_x * (xi[0] - x_exp[t]) + n_y * (xi[1] - y_exp[t])
            J += lat_weight * e_lat ** 2

        for key, sl in var_idx.items():
            if key[0] == 'u':
                ui = w[sl]
                J += control_a_weight  * ui[0]**2 \
                   + control_del_weight* ui[1]**2
                _, k0, k1 = key
                nxt = var_idx.get(('u', k1, k1+1))
                if nxt is not None:
                    J += control_ddel_weight * (ui[1] - w[nxt][1])**2

        for key, sl in var_idx.items():
            if key[0] != 'u':
                continue
            _, k0, k1 = key
            sl_x0 = var_idx[('x', k0)]
            sl_x1 = var_idx[('x', k1)]
            x0 = w[sl_x0]
            x1 = w[sl_x1]
            u = w[sl]
            orig_t = k0 // ratio
            Lk = z_i_pred[orig_t, 6] * 0.6 + 1e-6

            f1 = x0[0] + x0[3]*ca.cos(x0[2])*dt_opt - x1[0]
            f2 = x0[1] + x0[3]*ca.sin(x0[2])*dt_opt - x1[1]
            f3 = x0[2] + (x0[3]/Lk)*ca.tan(u[1])*dt_opt - x1[2]
            f4 = x0[3] + u[0]*dt_opt - x1[3]
            g   += [f1, f2, f3, f4]
            lbg += [0, 0, 0, 0]
            ubg += [0, 0, 0, 0]

        sl0 = var_idx.get(('x', 0))
        if sl0 is not None:
            xi0 = w[sl0]
            g   += [xi0[0]-x_ref[0],
                    xi0[1]-y_ref[0],
                    xi0[2]-phi_ref[0],
                    xi0[3]-v_ref[0]]
            lbg += [0, 0, 0, 0]
            ubg += [0, 0, 0, 0]

        km = keep_i.any(axis=1)
        orig_true = np.where(km)[0]
        boundary_ts = [
            t for t in orig_true
            if (t > 0 and not km[t-1]) or (t < T-1 and not km[t+1])
        ]
        for t in boundary_ts:
            k0 = t * ratio
            sl = var_idx.get(('x', k0))
            if sl is None:
                continue
            xi = w[sl]
            g   += [xi[0]-x_ref[t], xi[1]-y_ref[t],
                    xi[2]-phi_ref[t], xi[3]-v_ref[t]]
            lbg += [0, 0, 0, 0]
            ubg += [0, 0, 0, 0]

        s_var = w[slack_slice]
        for idx, (k, j, A, B, sf, lf, x_o, y_o, d_front, d_rear) in enumerate(coll_pairs):
            slx = var_idx[('x', k)]
            xi = w[slx]
            x_s, y_s, phi_s = xi[0], xi[1], xi[2]
            c, s_ = ca.cos(phi_s), ca.sin(phi_s)
            x_f = x_s + d_front * c
            y_f = y_s + d_front * s_
            x_r = x_s + d_rear * c
            y_r = y_s + d_rear * s_
            for sub, (xc, yc) in enumerate(((x_f, y_f), (x_r, y_r))):
                dx = xc - x_o
                dy = yc - y_o
                u1 = c * dx + s_ * dy
                u2 = -s_ * dx + c * dy
                expr = ca.power(u1 / A, sf) + ca.power(u2 / B, lf) + s_var[idx * 2 + sub] - 1
                g.append(expr)
                lbg.append(0)
                ubg.append(ca.inf)
                J += w_obs * s_var[idx * 2 + sub] ** 2

        lbx = [-ca.inf] * cnt_new
        ubx = [ ca.inf] * cnt_new
        for key, sl in var_idx.items():
            if key[0] == 'u':
                lbx[sl.start]   = a_min
                ubx[sl.start]   = a_max
                lbx[sl.start+1] = delta_min
                ubx[sl.start+1] = delta_max
        for k in range(T_opt):
            sl = var_idx.get(('x', k))
            if sl:
                lbx[sl.start+3] = 0.0
        for idx in range(slack_slice.start, slack_slice.stop):
            lbx[idx] = 0.0
            # ubx[idx] = 0.0

        nlp = {'x': w, 'f': J, 'g': ca.vertcat(*g)}
        solver = ca.nlpsol('solver', 'ipopt', nlp, {
            'ipopt.max_iter': 1000,
            'ipopt.print_level': 0,
            'print_time': False,
        })

        w0 = np.zeros(cnt_new)
        for key, sl in var_idx.items():
            if key[0] == 'x':
                k = key[1]
                t_cont = k / ratio
                i0 = int(np.floor(t_cont))
                i1 = min(i0 + 1, T - 1)
                alpha = t_cont - i0
                z0, z1 = z_i_pred[i0], z_i_pred[i1]
                x_i = (1-alpha)*z0[0:2] + alpha*z1[0:2]
                phi_i = (1-alpha)*phi_ref[i0] + alpha*phi_ref[i1]
                v_i   = (1-alpha)*v_ref[i0]   + alpha*v_ref[i1]
                w0[sl] = [x_i[0], x_i[1], phi_i, v_i]
            elif key[0] == 'u':
                w0[sl] = [0.0, 0.0]

        w_opt = solve_trajectory(
            solver, "collision", x0=w0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg,
        )

        z_opt = z_i_pred.copy()
        for t in orig_valid:
            if not valid_i[t] or keep_i[t,0]:
                continue
            k0 = t * ratio
            sl = var_idx.get(('x', k0))
            xi = w_opt[sl]
            phi_opt = xi[2]; v_opt = xi[3]
            z_opt[t, 0] = xi[0]
            z_opt[t, 1] = xi[1]
            z_opt[t, 2] = np.cos(phi_opt)
            z_opt[t, 3] = np.sin(phi_opt)
            z_opt[t, 4] = v_opt * np.cos(phi_opt)
            z_opt[t, 5] = v_opt * np.sin(phi_opt)
        return z_opt

    def forward_simulation(
        self,
        x_pred: torch.Tensor,        # (B, N, T, 8)
        keep_mask: torch.Tensor,     # (B, N, T, 8)
        valid_mask: torch.Tensor,    # (B, N, T)
        dt: float = 0.5
    ) -> torch.Tensor:
        B, N, T, _ = x_pred.shape
        device = x_pred.device

        pred = x_pred.detach().cpu().numpy().copy()
        x_pred_cy = x_pred.detach().cpu().numpy().copy()
        vm_np = valid_mask.detach().cpu().numpy()  # (B, N, T)
        km_np = keep_mask.detach().cpu().numpy()  # (B, N, T, 8)
        out  = np.zeros_like(pred)

        for b in range(B):
            out[b, :, 0, :] = pred[b, :, 0, :]
            for t in range(T-1):
                fut  = pred[b, :, t:, :]       # (N, H+1,8)
                x_ref = x_pred_cy[b, :, t:, :]       # (N, H+1,8)
                vm   = vm_np[b, :, t:]    # (N, H+1)
                km   = km_np[b, :, t:, :]  # (N, H+1,8)

                for i in range(N):
                    if not (vm[i,0] and vm[i,1]) or km[i,0].any() or km[i,1].any():
                        out[b, i, t+1, :] = pred[b, i, t+1, :]
                        continue

                    traj = self.optimize_nlp_agent_forward(
                        z_i_pred      = fut[i],
                        z_i_ref       = x_ref[i],
                        z_others_pred = np.delete(fut, i, axis=0),
                        valid_others  = np.delete(vm, i, axis=0),
                        keep_i        = km[i],
                        valid_i       = vm[i],
                        dt            = dt
                    )

                    pred[b, i, t:, :] = traj
                    out[b, i, t+1, :] = traj[1]

        return torch.from_numpy(pred).to(device)

    def compute_start_from_v(self, z_t, pred, logsnr_t, logsnr_s):
        c = -expm1(logsnr_t - logsnr_s)
        alpha_t = torch.sqrt(torch.sigmoid(logsnr_t))
        alpha_s = torch.sqrt(torch.sigmoid(logsnr_s))
        sigma_t = torch.sqrt(torch.sigmoid(-logsnr_t))
        sigma_s = torch.sqrt(torch.sigmoid(-logsnr_s))
        recip_alpha_t = torch.sqrt(1.0 / torch.sigmoid(logsnr_t))
        recipml_alpha_t = torch.sqrt(1.0 / torch.sigmoid(logsnr_t) - 1.0)

        if self.pred_param == "v":
            x_pred = alpha_t * z_t - sigma_t * pred # pred_x_start
        return x_pred

    def _generate_scheduling_matrix(self, scene_tensor, zero_init=True):
        '''
        Build a (steps, B, A, T) schedule of noise levels for each denoising step, agent, and timestep.
        '''
        B, NA, NT = scene_tensor.shape[:3]
        if self.scheduling_matrix == "pyramid":
            return self._generate_pyramid_scheduling_matrix(zero_init, NT, self.uncertainty_scale)[:,np.newaxis,np.newaxis,:].repeat(B, 1).repeat(NA, 2)
        elif self.scheduling_matrix == "full_sequence":  # Share a linearly decreasing noise schedule across agents and timesteps; zero_init keeps the first five timesteps noise-free.
            scheduling_matrix = np.linspace(1, 0, self.steps)[:,np.newaxis,np.newaxis,np.newaxis].repeat(B, 1).repeat(NA, 2).repeat(NT, 3)  # (steps, B, A, T)
            if zero_init:
                scheduling_matrix[:,:,:,:5] = 0  # [m B NA NT]
            return scheduling_matrix.astype(np.float32)
        elif self.scheduling_matrix == "half_half_sequence":
            matrix_1 = np.linspace(1, 0, self.steps)[:,np.newaxis,np.newaxis,np.newaxis].repeat(B, 1).repeat(NA, 2).repeat(NT//2, 3)
            ones_matrix_1 = np.ones((self.steps, B, NA, NT-NT//2), dtype=np.float32)
            scheduling_matrix_1 = np.concatenate([matrix_1, ones_matrix_1], axis=-1)
            zeros_matrix_2 = np.zeros_like(matrix_1)
            matrix_2 = np.linspace(1, 0, self.steps)[:,np.newaxis,np.newaxis,np.newaxis].repeat(B, 1).repeat(NA, 2).repeat(NT-NT//2, 3)
            scheduling_matrix_2 = np.concatenate([zeros_matrix_2, matrix_2], axis=-1)
            scheduling_matrix = np.concatenate([scheduling_matrix_1, scheduling_matrix_2], axis=0)
            if zero_init:
                scheduling_matrix[:,:,:,:5] = 0 #[m B NA NT]
            return scheduling_matrix.astype(np.float32)            
        elif self.scheduling_matrix == "autoregressive":
            return self._generate_pyramid_scheduling_matrix(zero_init, NT, self.steps)[:,np.newaxis,np.newaxis,:].repeat(B, 1).repeat(NA, 2)
        elif self.scheduling_matrix == "trapezoid":
            return self._generate_trapezoid_scheduling_matrix(zero_init, NT, self.uncertainty_scale)[:,np.newaxis,np.newaxis,:].repeat(B, 1).repeat(NA, 2)

    def _generate_pyramid_scheduling_matrix(self, zero_init: bool, horizon: int, uncertainty_scale: float):
        if zero_init:
            horizon = horizon - self.condition_time
        height = self.steps + int((horizon - 1) * uncertainty_scale) + 1
        scheduling_matrix = np.zeros((height, horizon), dtype=np.int64)
        for m in range(height):
            for t in range(horizon):
                scheduling_matrix[m, t] = self.steps + int(t * uncertainty_scale) - m
        scheduling_matrix = np.concatenate([np.zeros((height, self.condition_time)), scheduling_matrix], axis=1)
        scheduling_matrix = np.clip(scheduling_matrix, 0, self.steps)/self.steps

        return scheduling_matrix.astype(np.float32)

    def _generate_trapezoid_scheduling_matrix(self, zero_init: bool, horizon: int, uncertainty_scale: float):
        if zero_init:
            horizon = horizon - self.condition_time
        extra_step = (horizon+1) % 2
        height = self.steps + int((horizon + 1) // 2 * uncertainty_scale) + extra_step
        scheduling_matrix = np.zeros((height, horizon), dtype=np.int64)
        for m in range(height):
            for t in range((horizon + 1) // 2 + extra_step):
                scheduling_matrix[m, t] = self.steps + int(t * uncertainty_scale) - m
                scheduling_matrix[m, -t] = self.steps + int(t * uncertainty_scale) - m

        scheduling_matrix = np.concatenate([np.zeros((height, self.condition_time)), scheduling_matrix], axis=1)
        scheduling_matrix = np.clip(scheduling_matrix, 0, self.steps)/self.steps

        return scheduling_matrix.astype(np.float32)

    def _filling_scene_tensor(self, scene_tensor, z_t, keep_mask, scaling_matrix):
        '''
        Initialize noise (B, A, T, D) and noise levels (steps, B, A, T), preserving known timesteps with zero noise and using scaling_matrix elsewhere.
        '''
        if not self.fill_scene_tensor:
            return scaling_matrix, z_t
        # keep_mask: [B NA NT D], scaling_matrix: [m B NA NT]
        z_t = torch.where(keep_mask.bool(), scene_tensor, z_t)  # Preserve known timesteps and use pure noise elsewhere.
        keep_mask = keep_mask[:,:,:,0].bool().unsqueeze(0).repeat(scaling_matrix.shape[0], 1, 1, 1)  # (steps, B, A, T)
        scaling_matrix = np.where(~keep_mask.cpu().numpy(), scaling_matrix, np.full(scaling_matrix.shape, 0).astype(np.float32))  # Set known timesteps to zero noise and retain scaling_matrix elsewhere.
        return scaling_matrix, z_t

    def guidance_fn(self, x_start, scene_tensor, keep_mask, valid_mask, target):

        # keep_mask[:,:,:5] = 0 # keep only the goals
        mask = keep_mask.clone()
        weight = torch.full_like(x_start, 4.0, device=x_start.device)
        weight = torch.where(mask.bool(), weight, torch.full_like(weight, 1.0, device=x_start.device))
        loss = nn.functional.mse_loss(x_start, target.requires_grad_(), reduction="none")
        loss = -(weight * valid_mask.unsqueeze(-1) * loss).mean() * 10000
        # import pdb; pdb.set_trace()
        # print('target', target[0,0,:,0])
        # print('loss', (x_start-target)[0,0,:,0])

        return loss, (x_start-target)
        # return (x_start-target)

    def sampler_step(self, input_features, scene_tensor, x, keep_mask, u_t, u_s, local_context, global_context,
                     valid_mask, schedule_func, use_guidance_fn, compute_mu, target, constrain={'mode':['clip']},
                     optimization=True, forward_simulation=True):

        # u_t = np.where(
        #     u_t <= 0,
        #     np.full_like(u_t, 0.017),
        #     u_t,
        # )

        orig_x = x.clone().detach()  # (B, A, T, D)
        logsnr_t = schedule_func(u_t)  #  (B, A, T)
        logsnr_t = logsnr_t.clone().detach().to(scene_tensor.device)
        alpha_t = (
            torch.sqrt(torch.sigmoid(logsnr_t))
            .view(scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)
            .to(scene_tensor.device)
        )  # (B, A, T, 1)
        sigma_t = (
            torch.sqrt(torch.sigmoid(-logsnr_t))
            .view(scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)
            .to(scene_tensor.device)
        )  # (B, A, T, 1)
        scaled_context, eps_t = self.diffuse(x, alpha_t, sigma_t)
        z_t = torch.where(keep_mask.bool(), scaled_context, orig_x)

        logsnr_s = schedule_func(u_s)  # (B, A, T)
        logsnr_s = logsnr_s.to(scene_tensor.device)

        u_t = torch.tensor(u_t, device=x.device)
        u_s = torch.tensor(u_s, device=x.device)

        grad_list = None
        if use_guidance_fn:
            with torch.enable_grad():
                x = z_t.detach().requires_grad_()
                pred = self.model(
                    local_context=local_context,
                    diffused_scene_tensor=x,
                    valid_mask=valid_mask,
                    diffusion_times=u_t,
                    global_context=global_context,
                )
                x_start = self.compute_start_from_v(z_t, pred, logsnr_t.unsqueeze(-1).repeat(1, 1, 1, scene_tensor.shape[3]), logsnr_s.unsqueeze(-1).repeat(1, 1, 1, scene_tensor.shape[3]))
                guidance_loss, dist = self.guidance_fn(x_start, scene_tensor, keep_mask, valid_mask, target)
                grad_compute = -torch.autograd.grad(
                    guidance_loss,
                    x_start,
                )[0]
                grad = dist/1000
                grad = grad_compute/10
                # print('grad', grad[0,0,:,0])
                # print('grad_compute', grad_compute[0,0,:,0])

                grad_list = [grad, x, target]
            mu, variance, x0_pred = self.ddpm_sampler_step(
                input_features,
                x, pred, valid_mask, keep_mask,
                logsnr_t.unsqueeze(-1).repeat(1, 1, 1, scene_tensor.shape[3]),
                logsnr_s.unsqueeze(-1).repeat(1, 1, 1, scene_tensor.shape[3]),
                grad_list, constrain,
                optimization=optimization,
                forward_simulation=forward_simulation
            )
        else:
            pred = self.model(
                local_context=local_context,
                diffused_scene_tensor=z_t,
                valid_mask=valid_mask,
                diffusion_times=u_t,
                global_context=global_context,
            )  #  (B, n_agents, n_timesteps, n_features)
            mu, variance, x0_pred = self.ddpm_sampler_step(
                input_features, z_t, pred, valid_mask, keep_mask,
                logsnr_t.unsqueeze(-1).repeat(1, 1, 1, scene_tensor.shape[3]),
                logsnr_s.unsqueeze(-1).repeat(1, 1, 1, scene_tensor.shape[3]),
                grad_list, constrain,
                optimization=optimization,
                forward_simulation=forward_simulation
            )

        intermidiates = mu.clone().detach()
        if not compute_mu:
            return mu, intermidiates, x0_pred

        # apply keep_mask
        mu[keep_mask.bool()] = scene_tensor[keep_mask.bool()]
        z_t = mu + torch.randn_like(mu) * torch.sqrt(variance)

        return z_t, intermidiates, x0_pred

    def optimize_dense_single_agent_with_heading(self,
                                                 z_agent,  # (T, 8)
                                                 keep_mask_agent,  # (T, 8) bool
                                                 valid_mask_agent,  # (T,)   bool
                                                 dt_orig,  # 0.5
                                                 dt_opt,  # 0.1
                                                 a_min, a_max,
                                                 delta_min, delta_max,
                                                 pos_weight, vel_weight,
                                                 control_a_weight, control_del_weight,
                                                 control_ddel_weight,
                                                 route=None,
                                                 heading_weight=100.0,
                                                 ):
        if not np.any(np.asarray(valid_mask_agent, dtype=bool) & ~keep_mask_agent.any(axis=1)):
            return z_agent

        T = z_agent.shape[0]
        ratio = int(dt_orig / dt_opt)
        T_opt = (T - 1) * ratio + 1

        orig_valid = np.where(valid_mask_agent)[0]
        phi_seq = np.arctan2(z_agent[:, 3], z_agent[:, 2])
        phi_seq = np.unwrap(phi_seq)
        first = orig_valid[0]
        val = phi_seq[first]
        val_wrapped = (val + np.pi) % (2 * np.pi) - np.pi
        offset = val_wrapped - val
        phi_seq = phi_seq + offset

        route_headings = None
        if route is not None:
            P = route.shape[0]
            pos_valid = z_agent[orig_valid, :2]  # (V,2)
            # route_pts: (P,2)
            route_pts = route[:, :2]  # (P,2)
            dmat = np.linalg.norm(pos_valid[:, None, :] - route_pts[None, :, :], axis=2)
            nearest = dmat.argmin(axis=1)  # (V,)
            raw_h = route[nearest, 2]  # (V,)
            unwrapped = np.unwrap(raw_h)  # (V,)
            first = orig_valid[0]
            phi0 = phi_seq[first]
            h_ref = unwrapped[0]
            diff = (h_ref - phi0 + np.pi) % (2 * np.pi) - np.pi
            offset = (phi0 + diff) - h_ref
            unwrapped = unwrapped + offset
            route_headings = np.full(T, np.nan)
            route_headings[orig_valid] = unwrapped

        valid_opt = np.zeros(T_opt, dtype=bool)
        if len(orig_valid) > 0:
            runs = []
            start = orig_valid[0]
            prev = start
            for t in orig_valid[1:]:
                if t == prev + 1:
                    prev = t
                else:
                    runs.append((start, prev))
                    start = t
                    prev = t
            runs.append((start, prev))
            for (s, e) in runs:
                for topt in range(s * ratio, e * ratio + 1):
                    valid_opt[topt] = True

        var_idx = {}
        cnt = 0
        for topt in range(T_opt):
            if not valid_opt[topt]:
                continue
            var_idx[('x', topt)] = slice(cnt, cnt + 4)
            cnt += 4
        for topt in range(T_opt - 1):
            if valid_opt[topt] and valid_opt[topt + 1]:
                var_idx[('u', topt, topt + 1)] = slice(cnt, cnt + 2)
                cnt += 2

        w = ca.SX.sym('w', cnt)
        g, lbg, ubg = [], [], []
        J = 0

        for torig in orig_valid:
            topt = torig * ratio
            idx_x = var_idx.get(('x', topt))
            if idx_x is None:
                continue
            x_i = w[idx_x]  # [x, y, phi, v]
            z_r = z_agent[torig]
            v_ref = np.hypot(z_r[4], z_r[5])
            J += pos_weight * ((x_i[0] - z_r[0]) ** 2 + (x_i[1] - z_r[1]) ** 2)
            J += vel_weight * ((x_i[3] - v_ref) ** 2)

            if route_headings is not None:
                h_ref = route_headings[torig]
                ang_diff = x_i[2] - h_ref
                g.append(ang_diff)
                lbg.append(-np.pi / 3)
                ubg.append(+np.pi / 3)
                J += heading_weight * ang_diff ** 2

        for key, sl in var_idx.items():
            if key[0] == 'u':
                u_i = w[sl]
                J += control_a_weight * u_i[0] ** 2 \
                     + control_del_weight * u_i[1] ** 2

                t0, t1 = key[1], key[2]
                next_key = ('u', t1, t1 + 1)
                sl_next = var_idx.get(next_key)
                if sl_next is None:
                    continue
                delta_curr = w[sl][1]
                delta_next = w[sl_next][1]
                J += control_ddel_weight * (delta_next - delta_curr) ** 2

        for key, sl in var_idx.items():
            if key[0] != 'u':
                continue
            t0, t1 = key[1], key[2]
            idx_x0 = var_idx[('x', t0)]
            idx_x1 = var_idx[('x', t1)]
            x0, x1, u = w[idx_x0], w[idx_x1], w[sl]
            orig_t0 = t0 // ratio
            wheelbase = z_agent[orig_t0, 6] * 0.6 + 1e-6
            f1 = x0[0] + x0[3] * ca.cos(x0[2]) * dt_opt - x1[0]
            f2 = x0[1] + x0[3] * ca.sin(x0[2]) * dt_opt - x1[1]
            f3 = x0[2] + (x0[3] / wheelbase) * ca.tan(u[1]) * dt_opt - x1[2]
            f4 = x0[3] + u[0] * dt_opt - x1[3]
            g += [f1, f2, f3, f4]
            lbg += [0] * 4
            ubg += [0] * 4

        km = keep_mask_agent.any(axis=1)
        orig_true = np.where(km)[0]
        boundary_ts = [
            t for t in orig_true
            if (t > 0 and not km[t - 1]) or (t < T - 1 and not km[t + 1])
        ]
        for torig in boundary_ts:
            topt = torig * ratio
            sl = var_idx.get(('x', topt))
            if sl is None:
                continue
            z0 = z_agent[torig]
            phi0 = phi_seq[torig]
            v0 = np.hypot(z0[4], z0[5])
            g += [
                w[sl][0] - z0[0],
                w[sl][1] - z0[1],
                w[sl][2] - phi0,
                w[sl][3] - v0
            ]
            lbg += [0] * 4
            ubg += [0] * 4

        lbx = [-ca.inf] * cnt
        ubx = [ca.inf] * cnt
        for key, sl in var_idx.items():
            if key[0] == 'u':
                lbx[sl.start] = a_min
                ubx[sl.start] = a_max
                lbx[sl.start + 1] = delta_min
                ubx[sl.start + 1] = delta_max
            elif key[0] == 'x':
                lbx[sl.start + 3] = 0.0

        nlp = {'x': w, 'f': J, 'g': ca.vertcat(*g)}
        solver = ca.nlpsol(
            'solver', 'ipopt', nlp,
            {
                'ipopt.max_iter': 100,
                'ipopt.print_level': 0,
                'print_time': False,
                'ipopt.tol': 1e-8,
                'ipopt.constr_viol_tol': 1e-8,
                'ipopt.compl_inf_tol': 1e-8,
                'ipopt.acceptable_tol': 1e-8,
            }
        )

        v_seq = np.hypot(z_agent[:, 4], z_agent[:, 5])
        w0 = np.zeros(cnt)
        for key, sl in var_idx.items():
            if key[0] != 'x':
                continue
            topt = key[1]
            t_cont = topt / ratio
            i0 = int(np.floor(t_cont))
            i1 = min(i0 + 1, T - 1)
            alpha = t_cont - i0  # 0..1
            z0, z1 = z_agent[i0], z_agent[i1]
            x_interp = (1 - alpha) * z0[0:2] + alpha * z1[0:2]
            v_interp = (1 - alpha) * v_seq[i0] + alpha * v_seq[i1]
            phi_interp = (1 - alpha) * phi_seq[i0] + alpha * phi_seq[i1]
            w0[sl] = [x_interp[0], x_interp[1], phi_interp, v_interp]

        w_opt = solve_trajectory(
            solver, "dynamics", x0=w0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg,
        )
        z_opt = z_agent.copy()

        for torig in range(T):
            if not valid_mask_agent[torig]:
                continue
            if keep_mask_agent[torig, 0]:
                continue
            topt = torig * ratio
            idx = var_idx.get(('x', topt))
            if idx is None:
                continue
            xi = w_opt[idx]
            phi, v = xi[2], xi[3]
            z_opt[torig, 0] = xi[0]
            z_opt[torig, 1] = xi[1]
            z_opt[torig, 2] = np.cos(phi)
            z_opt[torig, 3] = np.sin(phi)
            z_opt[torig, 4] = v * np.cos(phi)
            z_opt[torig, 5] = v * np.sin(phi)

        return z_opt

    def scene_nlp_optimization(self, z_t, keep_mask, valid_mask,
                                     dt=0.5, a_min=-8.0, a_max=4.0,
                                     delta_min=-0.6, delta_max=0.6,
                                     pos_weight=1.0, vel_weight=0.0,
                                     control_a_weight=1.0,
                                     control_del_weight=10.0,
                                     control_ddel_weight=50.0
                                ):
        B, n_agents, T, _ = z_t.shape
        opt_z = z_t.clone().cpu().numpy()
        agent_route_idx = self.assign_agent_routes(z_t, valid_mask)
        for b in range(B):
            for i in range(n_agents):
                z_ai = opt_z[b, i]  # (T,8)
                km_ai = keep_mask[b, i].cpu().numpy().astype(bool)
                vm_ai = valid_mask[b, i].cpu().numpy().astype(bool)

                r_idx = int(agent_route_idx[b, i].item())
                route = self.routes_tensor[b, r_idx].cpu().numpy()  if r_idx >= 0 else None# (P,3)
                z_opt = self.optimize_dense_single_agent_with_heading(
                    z_ai, km_ai, vm_ai,
                    dt, 0.1, a_min, a_max, delta_min, delta_max,
                    pos_weight, vel_weight,
                    control_a_weight, control_del_weight, control_ddel_weight,
                    route=route
                )

                opt_z[b, i] = z_opt
        return torch.from_numpy(opt_z).to(z_t.device)

    @torch.no_grad()
    def compute_target(self, scene_tensor, keep_mask):
        # keep_mask[:,:,:5] = 0 # keep only the goals
        keep_flag_mask = keep_mask[:, :, :, 0] == 1
        indices = torch.nonzero(keep_flag_mask, as_tuple=False)
        first_index = indices[0] if indices.numel() > 0 else torch.tensor([0])
        target = scene_tensor.clone()

        return target

    def extrapolate(self, scene_tensor, valid_mask, keep_mask):
        batch_size, num_vehicles, num_times, num_params = scene_tensor.shape
        extrapolated_scene_tensor = torch.zeros_like(scene_tensor, device=scene_tensor.device, dtype=scene_tensor.dtype)

        for b in range(batch_size):
            for v in range(num_vehicles):
                vehicle_mask = keep_mask[b, v, :, 0] # [NT]
                vehicle_scene = scene_tensor[b, v] # [NT, D]

                keep_indices = torch.nonzero(vehicle_mask, as_tuple=False).squeeze(-1)  #[num_keep_T]
                if vehicle_mask.sum() == 0:
                    continue
                else:          
                    pre_idx, post_idx = keep_indices[-2], keep_indices[-1]
                    extrapolated_scene_tensor[b, v, :5] = vehicle_scene[:5]
                    extrapolated_scene_tensor[b, v, 5:] = vehicle_scene[4] + (vehicle_scene[post_idx] - vehicle_scene[pre_idx]) * (torch.arange(5, num_times, device=scene_tensor.device).float().unsqueeze(-1) - 4)/ (post_idx - pre_idx) 
                    extrapolated_scene_tensor[b, v, 5:,-2:] = vehicle_scene[4,-2:].unsqueeze(0)
        
        return extrapolated_scene_tensor, []                       
    # @torch.no_grad()
    def sample(
        self,
        input_features,
        scene_tensor,   # (B, n_agents, n_timesteps, n_features)
        valid_mask,     # (B, n_agents, n_timesteps)
        keep_mask,      # (B, n_agents, n_timesteps, n_features)
        global_context, # map_encoding
        z_t: Optional[torch.Tensor] = None,  # noise (B, n_agents, n_timesteps, n_features)
        return_intermidates: bool = False,   # whether to return intermediate results
        use_guidance_fn: bool = False,       # whether to use guidance function
        raw_map=None                         # (B, n_polylines, n_max_valid_points, n_features)
    ):
        """
        Standard DDPM sampling procedure. Begun by sampling z_T ~ N(0, 1)
        and then repeatedly sampling z_s ~ p(z_s | z_t)

        Args:
        x_shape (tuple): The shape of the input tensor.
        global_context (torch.Tensor): The global context tensor.


        Returns:
        x_pred (torch.Tensor): The predicted tensor.
        """
        # Routes belong to this input map and batch. Reuse them only within
        # this sampling call, including its repeated optimization steps.
        self.routes_tensor = None
        self.routes_mask = None

        use_extrapolate = os.environ.get('EXTRAPOLATE', False)
        if use_extrapolate:
            print('extrapolate')
            return self.extrapolate(scene_tensor, valid_mask, keep_mask)

        if z_t is None:
            z_t = torch.randn(scene_tensor.shape).to(scene_tensor.device)
        fuse_mask = False
        if fuse_mask == True:
            keep_mask = keep_mask * valid_mask.unsqueeze(-1)
        local_context = scene_tensor * keep_mask
        # add the valid mask as a channel
        local_context = torch.cat([local_context, keep_mask], dim=-1)  # (B, n_agents, n_timesteps, n_features*2)

        intermidiates = []
        schedule_func = (
            self.logsnr_schedule_cosine
            if self.schedule == "cosine"
            else self.logsnr_schedule_cosine_shifted
        )
        
        constrain={'mode':self.constrain_mode,'gamma':self.constraint_gamma,'raw_map':raw_map,'valid_mask':valid_mask,'keep_mask':keep_mask.bool(),'scene_tensor':scene_tensor}
        scaling_matrix = self._generate_scheduling_matrix(scene_tensor)  # (steps, B, A, T)
        scaling_matrix, z_t = self._filling_scene_tensor(scene_tensor, z_t, keep_mask, scaling_matrix)  # (steps, B, A, T)
        # import pdb; pdb.set_trace()
        gt_replace = os.environ.get('GT_REPLACE', False) #
        if gt_replace:
            res = torch.zeros_like(scene_tensor)
            gt_replace_mask = np.logical_not(scaling_matrix[0].astype(bool))
            res[gt_replace_mask] = scene_tensor[gt_replace_mask] 
            if self.fill_scene_tensor:
                res = torch.where(keep_mask.bool(), scene_tensor, res)

        # original_z_t = z_t.clone()
        target = self.compute_target(scene_tensor, keep_mask)  #

        # ******************* Sampling Loop *******************
        # Steps T -> 1
        for t in range(scaling_matrix.shape[0]-1):
            u_t = scaling_matrix[t]
            u_s = scaling_matrix[t+1]
            z_t, mu, x0_pred = self.sampler_step(
                input_features, scene_tensor,
                z_t, keep_mask, u_t, u_s,
                local_context, global_context, valid_mask, schedule_func,
                use_guidance_fn,
                True, target,
                constrain,
                optimization=(scaling_matrix.shape[0]-1 - t <= 5),  # (scaling_matrix.shape[0]-1 - t <= 5)  False  True
                forward_simulation=(scaling_matrix.shape[0]-1 - t <= 1),  # (scaling_matrix.shape[0]-1 - t <= 1)  False  True
            )
            # z_t = torch.where(keep_mask.bool(), original_z_t, z_t)

            if return_intermidates:
                intermidiates.append(mu)
            if gt_replace:
                gt_replace_mask = np.logical_and(np.logical_not(u_s.astype(bool)), u_t.astype(bool))
                res[gt_replace_mask] = z_t[gt_replace_mask]
                z_t[gt_replace_mask] = scene_tensor[gt_replace_mask]
            # input() 
        if gt_replace:
            z_t = res

        # Final step
        if self.final_step:
            u_t = np.full_like(u_t, 1 / self.steps)
            u_s = np.full_like(u_s, 0)

            x_pred, _, x0_pred = self.sampler_step(
                input_features, scene_tensor,
                z_t, keep_mask, u_t, u_s,
                local_context, global_context, valid_mask, schedule_func,
                use_guidance_fn,
                False, target,
                constrain,
                optimization=True,  # False True
                forward_simulation=True  # False True
            )

        x_pred[keep_mask.bool()] = scene_tensor[keep_mask.bool()]
        if return_intermidates:
            intermidiates.append(x_pred)
        return x_pred, intermidiates
    
    def compute_loss(
        self,
        scene_tensor,
        valid_mask,
        global_context,
        diffusion_times,
        task_mask,
        control_mask,
        raw_map = None
    ):
        """
        A function to compute the loss of the model. The loss is computed as the mean squared error
        between the predicted noise tensor and the true noise tensor. Various prediction parameterizations
        imply various weighting schemes as outlined in Kingma et al. (2023)

        Args:
        scene_tensor (torch.Tensor): The scene tensor (B, NA, NT, ND).
        valid_mask (torch.Tensor): The validity mask (B, NA, NT).
        global_context (torch.Tensor): The global context tensor (B, S, NC).
        diffusion_times (torch.Tensor): The diffusion times (B, NT).
        task_mask (torch.Tensor): The inpainting mask (B, NA, NT, ND).
        control_mask (torch.Tensor): The control mask (B, NA, NT, ND).

        Returns:
        loss (torch.Tensor): The loss value.
        """

        if False and self.distill:
            return self.compute_consist_loss(
                scene_tensor,
                valid_mask,
                global_context,
                diffusion_times,
                task_mask,
                control_mask,
                raw_map
            )

        schedule_func = (
            self.logsnr_schedule_cosine
            if self.schedule == "cosine"
            else self.logsnr_schedule_cosine_shifted
        )
        task_mask = torch.logical_or(task_mask, control_mask)
        # if self.fill_scene_tensor:
        #     keep_mask = task_mask[:,:,:,0].bool()
        #     diffusion_times = torch.where(~keep_mask, diffusion_times, torch.full(diffusion_times.shape, 0.017, device=diffusion_times.device))
        logsnr_t = schedule_func(diffusion_times)
        logsnr_t = logsnr_t.to(scene_tensor.device)
        alpha_t = (
            torch.sqrt(torch.sigmoid(logsnr_t))
            .view(scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)
            .to(scene_tensor.device)
        )
        sigma_t = (
            torch.sqrt(torch.sigmoid(-logsnr_t))
            .view(scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)
            .to(scene_tensor.device)
        )
        z_t, eps_t = self.diffuse(scene_tensor, alpha_t, sigma_t)
        # create the local context
        local_context = scene_tensor * task_mask
        # add the valid mask as a channel
        local_context = torch.cat([local_context, task_mask], dim=-1)

        pred = self.model(
            local_context=local_context,
            diffused_scene_tensor=z_t,
            valid_mask=valid_mask,
            diffusion_times=diffusion_times,
            global_context=global_context,
        )

        if self.pred_param == "v":
            eps_pred = sigma_t * z_t + alpha_t * pred
        else:
            eps_pred = pred

        # Apply min-SNR weighting (https://arxiv.org/pdf/2303.09556)
        snr = torch.exp(logsnr_t).clamp_(max=5)
        if self.pred_param == "v":
            weight = 1 / (1 + snr)
        else:
            weight = 1 / snr

        weight = weight.view(scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)

        # add zero weights to invalid pixels
        weight = weight * valid_mask.unsqueeze(-1)
        # weight = weight * torch.logical_not(task_mask)

        loss = torch.sum(weight * (eps_pred - eps_t) ** 2)
        # velo_loss = self.compute_traj_loss(pred, alpha_t, z_t, sigma_t, valid_mask, weight)
        # map_loss = self.compute_map_loss(pred, alpha_t, z_t, sigma_t, valid_mask, weight, raw_map)
        # coll_loss = self.compute_collision_loss(pred, alpha_t, z_t, sigma_t, valid_mask, weight)

        # loss = loss + velo_loss + map_loss + coll_loss
        # loss = loss + map_loss + velo_loss
        return (
            loss,
            dict(
            ),
        )
    
    def compute_collision_loss(self, pred, alpha_t, z_t, sigma_t, validity, weight, min_distance=2.15):

        x_pred = alpha_t * z_t - sigma_t * pred
        x_pred = decode_scene_tensor(x_pred)

        trajectories = x_pred[...,:2]

        B, NA, NT, D = trajectories.shape

        # compute pairwise L2 distance
        traj_exp1 = trajectories.unsqueeze(2)  # (B, NA, 1, NT, D)
        traj_exp2 = trajectories.unsqueeze(1)  # (B, 1, NA, NT, D)
        distances = torch.norm(traj_exp1 - traj_exp2, dim=-1)  # (B, NA, NA, NT)

        # avoid computing self-distance(i == j)
        mask_self = torch.eye(NA, device=trajectories.device).unsqueeze(0).unsqueeze(-1)  # (1, NA, NA, 1)
        distances = distances + mask_self * 1e6  

        # compute validity mask
        validity_exp1 = validity.unsqueeze(2)  # (B, NA, 1, NT)
        validity_exp2 = validity.unsqueeze(1)  # (B, 1, NA, NT)
        valid_mask = (validity_exp1 * validity_exp2).bool()  # (B, NA, NA, NT)

        # compute collision penalty(distances < min_distance)
        collision_mask = (distances < min_distance) & valid_mask  # only consider valid trajectory points
        collision_penalty = (min_distance - distances).clamp(min=0)  # only punish violations
        weight = weight.unsqueeze(1)[...,0]
        loss = torch.sum(collision_penalty * collision_mask * weight)

        return loss

    def compute_repulsion_loss(self, pred, alpha_t, z_t, sigma_t, validity, min_dist=2.15, sigma=0.5):
            x_pred = alpha_t * z_t - sigma_t * pred
            x_pred = decode_scene_tensor(x_pred)

            trajs = x_pred[...,:2]

            B, NA, NT, D = trajs.shape

            # Expand for pairwise distance computation
            traj_i = trajs.unsqueeze(2)  # [B, NA, 1, NT, D]
            traj_j = trajs.unsqueeze(1)  # [B, 1, NA, NT, D]

            # Compute pairwise Euclidean distance
            dist = torch.norm(traj_i - traj_j, dim=-1)  # [B, NA, NA, NT]

            # Compute Gaussian penalty: exp(- ((d - min_dist)² / (2σ²)))
            penalty = torch.exp(-((dist - min_dist) ** 2) / (2 * sigma ** 2))

            # Mask out self-interactions (i == j)
            mask_self = torch.eye(NA, device=trajs.device).unsqueeze(0).unsqueeze(-1)  # [1, NA, NA, 1]
            penalty = penalty * (1 - mask_self)  # [B, NA, NA, NT]

            # Apply validity mask: only consider valid agents at each timestep
            valid_mask = (validity.unsqueeze(2) * validity.unsqueeze(1)).unsqueeze(0)  # [B, NA, NA, NT]
            penalty = penalty * valid_mask

            # Compute final loss, normalized by number of valid interactions
            valid_pairs = valid_mask.sum()
            # loss = penalty.sum() / (valid_pairs + 1e-6)  # Avoid division by zero
            loss = penalty.sum()

            return loss

    def compute_traj_loss(self, pred, alpha_t, z_t, sigma_t, valid_mask, weight):
        x_pred = alpha_t * z_t - sigma_t * pred
        B, NA, NT, D = x_pred.shape
        x_pred = decode_scene_tensor(x_pred)
        freq = 2

        def expand_zeros(valid_mask):
            kernel = torch.tensor([1, 1, 1], dtype=torch.float32).view(1, 1, 3).to(valid_mask.device)
            pad_mask = torch.nn.functional.pad(valid_mask, (1, 1), mode='replicate')
            expanded_mask = torch.nn.functional.conv1d(pad_mask.view(-1, 1, 23), kernel, padding=0, groups=1).view_as(valid_mask)
            return (expanded_mask > 0).float()

        valid_mask = expand_zeros(valid_mask)

        compute_traj = x_pred[...,:2] + x_pred[...,4:6] / freq
        compute_traj = torch.cat((x_pred[...,:1,:2], compute_traj[...,:-1,:]), -2)

        traj_loss = torch.sum(weight * valid_mask.unsqueeze(-1) * encode_scene_tensor(compute_traj-x_pred[...,:2])**2)

        return traj_loss

    def compute_map_loss(self, pred, alpha_t, z_t, sigma_t, valid_mask, weight, raw_map=None):
        # map L2 loss mean
        # compute the L2 distance between the predicted_x and closet map center line point
        if raw_map is None or 0 in raw_map.shape:
            return torch.tensor(0.0).to(pred.device)
        x_pred = alpha_t * z_t - sigma_t * pred
        B, NA, NT, D = x_pred.shape
        # only constrain the x,y channel
        x_pred = x_pred[...,:2].reshape(B,-1,2)
        encoded_map = raw_map[...,:2]
        # find the closet map anchor point for agent at any time
        agent_num,map_num = x_pred.shape[1],encoded_map.shape[1]
        anchor_pred = x_pred.unsqueeze(2).repeat(1,1,map_num,1) - encoded_map.unsqueeze(1).repeat(1,agent_num,1,1)
        min_index = torch.argmin(torch.norm(anchor_pred, dim=-1), dim=-1)
        # index out closet anchor map point
        anchor_pred = encoded_map[torch.arange(min_index.shape[0]).unsqueeze(-1).expand_as(min_index),min_index]
        # if distance > threshold, then compute the l2 loss
        threshold = 3.75/(2*FEATURE_STD[0]) # 3.5m
        distance = torch.norm((anchor_pred-x_pred),dim=-1).reshape(B*NA,NT)     
        in_threshold_mask = distance < threshold
        first_true_indices = torch.argmax(valid_mask.reshape(B*NA,NT), dim=-1) 
        use_mask = in_threshold_mask[torch.arange(B*NA), first_true_indices] * torch.any(valid_mask.reshape(B*NA,NT), dim=-1)
        loss_mask = use_mask.unsqueeze(-1)
        map_loss = (distance * loss_mask * weight.reshape(B*NA,NT)).sum()
        return map_loss
 
    def compute_consist_loss(
        self,
        scene_tensor,
        valid_mask,
        global_context,
        diffusion_times,
        task_mask,
        control_mask,
        raw_map=None
    ):
        """
        A function to compute the loss of the model. The loss is computed as the mean squared error
        between the predicted noise tensor and the true noise tensor. Various prediction parameterizations
        imply various weighting schemes as outlined in Kingma et al. (2023)

        Args:
        scene_tensor (torch.Tensor): The scene tensor (B, NA, NT, ND).
        valid_mask (torch.Tensor): The validity mask (B, NA, NT).
        global_context (torch.Tensor): The global context tensor (B, S, NC).
        diffusion_times (torch.Tensor): The diffusion times (B, NT).
        task_mask (torch.Tensor): The inpainting mask (B, NA, NT, ND).
        control_mask (torch.Tensor): The control mask (B, NA, NT, ND).

        Returns:
        loss (torch.Tensor): The loss value.
        """
        # common part: scene_tensor, task_mask, local_context
        schedule_func = (
            self.logsnr_schedule_cosine
            if self.schedule == "cosine"
            else self.logsnr_schedule_cosine_shifted
        )
        task_mask = torch.logical_or(task_mask, control_mask)

        # create the local context
        local_context = scene_tensor * task_mask
        # add the valid mask as a channel
        local_context = torch.cat([local_context, task_mask], dim=-1)


        # create diffusion from diffusion_times with less noise
        diffusion_times_ln = torch.clamp(diffusion_times - 0.1, 0., 1.)
        diffusion_times = torch.cat([diffusion_times, diffusion_times_ln], dim=0) # [2B, NA, NT, C]

        logsnr_t = schedule_func(diffusion_times)
        logsnr_t = logsnr_t.to(scene_tensor.device)

        alpha_t = (
            torch.sqrt(torch.sigmoid(logsnr_t))
            .view(2*scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)
            .to(scene_tensor.device)
        )
        sigma_t = (
            torch.sqrt(torch.sigmoid(-logsnr_t))
            .view(2*scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)
            .to(scene_tensor.device)
        )
        z_t, eps_t = self.diffuse(scene_tensor.repeat(2,1,1,1), alpha_t, sigma_t)

        pred = self.model(
            diffused_scene_tensor=z_t,
            diffusion_times=diffusion_times,
            local_context=local_context.repeat(2,1,1,1),
            valid_mask=valid_mask.repeat(2,1,1),
            global_context=global_context.repeat(2,1,1),
        )

        if self.pred_param == "v":
            x_pred = alpha_t * z_t - sigma_t * pred
        else:
            x_pred = (z_t - sigma_t * pred) / alpha_t

        z_t_hn,z_t_ln = z_t.chunk(2, dim=0)
        x_pred_hn,x_pred_ln = x_pred.chunk(2, dim=0)
        logsnr_t_hn,logsnr_t_ln = logsnr_t.chunk(2, dim=0)
        alpha_t_hn,alpha_t_ln = alpha_t.chunk(2, dim=0)
        sigma_t_hn,sigma_t_ln = sigma_t.chunk(2, dim=0)
        pred_hn,pred_ln = pred.chunk(2, dim=0)

        # Apply min-SNR weighting (https://arxiv.org/pdf/2303.09556)
        snr = torch.exp(logsnr_t_hn).clamp_(max=5)
        if self.pred_param == "v":
            weight = 1 / (1 + snr)
        else:
            weight = 1 / snr

        weight = weight.view(scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2], 1)

        # add zero weights to invalid pixels
        weight = weight * valid_mask.unsqueeze(-1)
        # weight = weight * torch.logical_not(task_mask)

        loss = torch.sum(weight * (x_pred_hn - scene_tensor) ** 2)
        consist_loss = torch.sum(weight * (x_pred_hn - x_pred_ln) ** 2)
        velo_loss = self.compute_traj_loss(pred_hn, alpha_t_hn, z_t_hn, sigma_t_hn, valid_mask, weight)
        map_loss = self.compute_map_loss(pred_hn, alpha_t_hn, z_t_hn, sigma_t_hn, valid_mask, weight, raw_map)

        loss = self.loss_factor[0] * loss + self.loss_factor[1] * velo_loss + self.loss_factor[2] * map_loss + self.loss_factor[3] * consist_loss
        # loss = loss + map_loss + velo_loss
        return (
            loss,
            dict(
                # diffused_scene_tensor=z_t,
                # pred_scene_tensor=x_pred,
            ),
        )
