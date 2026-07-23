"""
This file contains an implementation of the pseudocode from the paper
"Simple Diffusion: End-to-End Diffusion for High Resolution Images"
by Emiel Hoogeboom, Tim Salimans, and Jonathan Ho.

This is a modified version for experimental purposes that removes the task_mask 
concatenation from local_context and uses NexusNoTaskMask instead of Nexus.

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
# helper
def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))

ModelPrediction = namedtuple("ModelPrediction", ["pred_noise", "pred_x_start", "model_out"])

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
        x_clipped (torch.Tensor): The clipped tensor.
        """
        return torch.clamp(x, -1, 1)

    def constrain(self, x, mode=['clip'], window=3, gamma=0.4,
                raw_map=None, valid_mask=None, 
                threshold=2.7/(2*FEATURE_STD[0]), separation_distance=2.5,
                keep_mask=None, scene_tensor=None):
        
        if 'clip' in mode:
            x = self.clip(x)
            
        if 'trajectory' in mode:
            # Additional trajectory constraints can be added here
            pass
            
        return x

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
        schedule_func = (
            self.logsnr_schedule_cosine
            if self.schedule == "cosine"
            else self.logsnr_schedule_cosine_shifted
        )
        task_mask = torch.logical_or(task_mask, control_mask)
        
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
        
        # create the local context without task_mask concatenation
        local_context = scene_tensor * task_mask
        # REMOVED: local_context = torch.cat([local_context, task_mask], dim=-1)
        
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

        loss = torch.sum(weight * (eps_pred - eps_t) ** 2)
        
        return (
            loss,
            dict(
                # diffused_scene_tensor=z_t,
                # pred_scene_tensor=x_pred,
            ),
        )

    @torch.no_grad()
    def sample(
        self,
        scene_tensor,
        valid_mask,
        keep_mask,
        global_context,
        z_t: Optional[torch.Tensor] = None,
        return_intermidates: bool = False,
        use_guidance_fn: bool = False,
        raw_map=None
    ):
        """
        Standard DDPM sampling procedure. Begun by sampling z_T ~ N(0, 1)
        and then repeatedly sampling z_s ~ p(z_s | z_t)

        Args:
        scene_tensor (torch.Tensor): The scene tensor.
        valid_mask (torch.Tensor): The validity mask.
        keep_mask (torch.Tensor): The keep mask.
        global_context (torch.Tensor): The global context tensor.
        z_t (Optional[torch.Tensor]): Initial noise tensor.
        return_intermidates (bool): Whether to return intermediate results.
        use_guidance_fn (bool): Whether to use guidance function.
        raw_map: Raw map data.

        Returns:
        x_pred (torch.Tensor): The predicted tensor.
        intermidiates (list): List of intermediate results.
        """
        if z_t is None:
            z_t = torch.randn(scene_tensor.shape).to(scene_tensor.device)
        
        local_context = scene_tensor * keep_mask
        # REMOVED: local_context = torch.cat([local_context, keep_mask], dim=-1)

        intermidiates = []
        schedule_func = (
            self.logsnr_schedule_cosine
            if self.schedule == "cosine"
            else self.logsnr_schedule_cosine_shifted
        )
        
        # Steps T -> 1
        for t in reversed(range(1, self.steps + 1)):
            u_t = t / self.steps
            u_s = (t - 1) / self.steps

            logsnr_t = schedule_func(u_t)
            logsnr_s = schedule_func(u_s)

            logsnr_t = logsnr_t.to(scene_tensor.device)
            logsnr_s = logsnr_s.to(scene_tensor.device)

            # Create diffusion times tensor
            diffusion_times = torch.full(
                (scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2]),
                u_t,
                device=scene_tensor.device
            )

            pred = self.model(
                local_context=local_context,
                diffused_scene_tensor=z_t,
                valid_mask=valid_mask,
                diffusion_times=diffusion_times,
                global_context=global_context,
            )

            mu, variance = self.ddpm_sampler_step(
                z_t, pred, torch.tensor(logsnr_t), torch.tensor(logsnr_s)
            )
            z_t = mu + torch.randn_like(mu) * torch.sqrt(variance)

            if return_intermidates:
                intermidiates.append(z_t.clone())

        # Final step
        u_t = 1 / self.steps
        u_s = 0
        logsnr_t = schedule_func(u_t)
        logsnr_s = schedule_func(u_s)

        logsnr_t = logsnr_t.to(scene_tensor.device)
        logsnr_s = logsnr_s.to(scene_tensor.device)

        diffusion_times = torch.full(
            (scene_tensor.shape[0], scene_tensor.shape[1], scene_tensor.shape[2]),
            u_t,
            device=scene_tensor.device
        )

        pred = self.model(
            local_context=local_context,
            diffused_scene_tensor=z_t,
            valid_mask=valid_mask,
            diffusion_times=diffusion_times,
            global_context=global_context,
        )

        x_pred, _ = self.ddpm_sampler_step(
            z_t, pred, torch.tensor(logsnr_t), torch.tensor(logsnr_s)
        )

        x_pred = self.constrain(x_pred, mode=self.constrain_mode)

        if return_intermidates:
            intermidiates.append(x_pred)

        return x_pred, intermidiates

    @torch.no_grad()
    def ddpm_sampler_step(self, z_t, pred, logsnr_t, logsnr_s):
        """
        A function to perform a single step of the DDPM sampling procedure.
        """
        alpha_t = torch.sqrt(torch.sigmoid(logsnr_t))
        alpha_s = torch.sqrt(torch.sigmoid(logsnr_s))
        sigma_t = torch.sqrt(torch.sigmoid(-logsnr_t))
        sigma_s = torch.sqrt(torch.sigmoid(-logsnr_s))

        if self.pred_param == "v":
            # Convert v-prediction to x_start
            x_start = alpha_t * z_t - sigma_t * pred
        else:
            # Convert eps-prediction to x_start
            x_start = (z_t - sigma_t * pred) / alpha_t

        # Compute the mean and variance for the next step
        mu = alpha_s * x_start + sigma_s * (z_t - alpha_t * x_start) / sigma_t
        variance = (sigma_s ** 2) * (1 - (alpha_s / alpha_t) ** 2)

        return mu, variance 