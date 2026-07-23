"""
Main pipeline entry point for SceneGen data processing and generation.
Supports three modes: scenario-based, database-based, and road block-based processing.
"""
import sys
import os
import pickle
import copy
import logging
import datetime
import shutil
from omegaconf import DictConfig, OmegaConf
import torch
from torch.cuda.amp import autocast
import jsonlines
import numpy as np
from tqdm import tqdm
from nuplan.planning.script.builders.worker_pool_builder import build_worker
from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder
from nuplan.planning.script.builders.model_builder import build_torch_module_wrapper
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

is_task_type_need_attach = {
    'scenario_copy': False,
    'scenario_copy_with_nearby_vehicle_filter': False,
    'bp': False,
    'scene_gen': False,
    'intent_attack': True,
    'intent_attack_we': True,
    'intent_attack_with_goal_selection': True,
    'goal_conditional_inpainting': True
}

from data_loaders import (
    build_scenarios_from_config,
    get_features_from_scenario,
    get_features_from_db,
    split_video_from_road_block,
    sort_road_block_video_infos,
    get_features_from_road_block
)
from processors import (
    generate_new_scene_tensor_wrapper_from_wrapper_v2,
    convert_scene_tensor_wrapper_to_scene_template,
    convert_scene_tensor_wrapper_to_scenario_description,
    to_tensor,
    to_numpy
)
from visualizers import (
    visualize_scene_tensor,
    visualize_scene_tensor_global,
    visualize_scene_template,
    visualize_scenario_description
)
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from post_processor.lqr_tracker.test_unified_lqr_v2 import UnifiedLQRV2Tester
from post_processor.eval_metric.example_usage import calculate_metrics_for_agent_from_sd

digitaltwin_data_root_dict = {
    'navtest_failures': "/cpfs01/shared/opendrivelab/sii/luyuhang/WorldEngine/data/DigitalTwin/data_navtest_failures",
    'navtrain_failures_per1': "/cpfs01/shared/opendrivelab/sii/luyuhang/WorldEngine/data/DigitalTwin/data_navtrain_failures_per1",
    'navtrain_ep_per1': "/cpfs01/shared/opendrivelab/sii/luyuhang/WorldEngine/data/DigitalTwin/data_navtrain_ep_per1"
}

def visualize_lqr_trajectory_comparison(trajectory_comparisons, output_dir=None, task=None, cnt=None):
    """
    Visualize trajectory comparison before and after LQR tracking.
    
    Args:
        trajectory_comparisons: List of dictionaries containing:
            - 'agent_token': str
            - 'original_positions': numpy array of shape (T, 2) 
            - 'new_positions': numpy array of shape (T, 2)
            - 'original_headings': numpy array of shape (T,)
            - 'new_headings': numpy array of shape (T,)
            - 'original_valid': numpy array of shape (T,) - 添加valid字段
            - 'new_valid': numpy array of shape (T,) - 添加valid字段
        output_dir: Directory to save the visualization
    """
    if not trajectory_comparisons:
        return
        
    n_agents = len(trajectory_comparisons)

    # Calculate grid layout
    cols = min(3, n_agents)  # Maximum 3 columns
    rows = (n_agents + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    if n_agents == 1:
        axes = [axes]
    elif rows == 1 and cols > 1:
        pass
    elif rows > 1:
        axes = axes.flatten()
    else:
        axes = [axes]
    
    for i, comparison in enumerate(trajectory_comparisons):
        ax = axes[i]
        
        original_pos = comparison['original_positions']
        new_pos = comparison['new_positions'] 
        original_heading = comparison['original_headings']
        new_heading = comparison['new_headings']
        agent_token = comparison['agent_token']
        
        # 获取valid字段，如果不存在则创建全部为True的mask（向后兼容）
        original_valid = comparison.get('original_valid', np.ones(len(original_pos), dtype=bool))
        new_valid = comparison.get('new_valid', np.ones(len(new_pos), dtype=bool))

        # Check for NaN/inf values AND valid mask
        valid_orig_mask = (~(np.isnan(original_pos).any(axis=1) | np.isinf(original_pos).any(axis=1)) & 
                          (original_valid > 0.5))  # 结合valid字段
        valid_new_mask = (~(np.isnan(new_pos).any(axis=1) | np.isinf(new_pos).any(axis=1)) & 
                         (new_valid > 0.5))  # 结合valid字段

        # Track what gets plotted for legend
        legend_elements = []
        
        # Plot original trajectory - Always try to plot with fallback
        if valid_orig_mask.any():
            orig_valid_pos = original_pos[valid_orig_mask]
            orig_valid_heading = original_heading[valid_orig_mask]
        else:
            # Fallback: use all points if filtering is too strict
            print(f"  Warning: No valid original trajectory points for agent {agent_token}, using all points")
            orig_valid_pos = original_pos
            orig_valid_heading = original_heading
            valid_orig_mask = np.ones(len(original_pos), dtype=bool)
        
        if len(orig_valid_pos) > 0:
            line_orig = ax.plot(orig_valid_pos[:, 0], orig_valid_pos[:, 1], 
                               'b-', linewidth=2.5, alpha=0.8, label='Original Trajectory')[0]
            ax.scatter(orig_valid_pos[:, 0], orig_valid_pos[:, 1], 
                      c='blue', s=30, alpha=0.8, zorder=5, edgecolors='darkblue', linewidth=0.5)
            
            # Add heading arrows for original trajectory (every 5th point to avoid clutter)
            for j in range(0, len(orig_valid_pos), 5):
                x, y = orig_valid_pos[j]
                if j < len(orig_valid_heading):  # Safety check
                    heading = orig_valid_heading[j]
                    if not (np.isnan(heading) or np.isinf(heading)):  # Valid heading check
                        dx = 0.6 * np.cos(heading)
                        dy = 0.6 * np.sin(heading)
                        ax.arrow(x, y, dx, dy, head_width=0.3, head_length=0.3, 
                                fc='blue', ec='darkblue', alpha=0.6, width=0.05)
            
            legend_elements.append(line_orig)
        
        # Plot new trajectory - Always try to plot with fallback  
        if valid_new_mask.any():
            new_valid_pos = new_pos[valid_new_mask]
            new_valid_heading = new_heading[valid_new_mask]
        else:
            print(f"  Warning: No valid new trajectory points for agent {agent_token}, using all points")
            new_valid_pos = new_pos
            new_valid_heading = new_heading
            valid_new_mask = np.ones(len(new_pos), dtype=bool)
        
        if len(new_valid_pos) > 0:
            line_new = ax.plot(new_valid_pos[:, 0], new_valid_pos[:, 1], 
                              'r-', linewidth=2.5, alpha=0.8, label='LQR Tracked Trajectory')[0]
            ax.scatter(new_valid_pos[:, 0], new_valid_pos[:, 1], 
                      c='red', s=30, alpha=0.8, zorder=5, edgecolors='darkred', linewidth=0.5)
            
            # Add heading arrows for new trajectory (every 5th point to avoid clutter)
            for j in range(0, len(new_valid_pos), 5):
                x, y = new_valid_pos[j]
                if j < len(new_valid_heading):  # Safety check
                    heading = new_valid_heading[j]
                    if not (np.isnan(heading) or np.isinf(heading)):  # Valid heading check
                        dx = 0.6 * np.cos(heading)
                        dy = 0.6 * np.sin(heading)
                        ax.arrow(x, y, dx, dy, head_width=0.3, head_length=0.3, 
                                fc='red', ec='darkred', alpha=0.6, width=0.05)
            
            legend_elements.append(line_new)
        
        # 可选：标记invalid点为浅色点
        if 'original_valid' in comparison:
            invalid_orig_mask = ~valid_orig_mask & ~(np.isnan(original_pos).any(axis=1) | np.isinf(original_pos).any(axis=1))
            if invalid_orig_mask.any():
                invalid_orig_pos = original_pos[invalid_orig_mask]
                ax.scatter(invalid_orig_pos[:, 0], invalid_orig_pos[:, 1], 
                          c='lightblue', s=15, alpha=0.5, zorder=3, marker='x', 
                          label='Invalid Original Points')
        
        if 'new_valid' in comparison:
            invalid_new_mask = ~valid_new_mask & ~(np.isnan(new_pos).any(axis=1) | np.isinf(new_pos).any(axis=1))
            if invalid_new_mask.any():
                invalid_new_pos = new_pos[invalid_new_mask]
                ax.scatter(invalid_new_pos[:, 0], invalid_new_pos[:, 1], 
                          c='lightcoral', s=15, alpha=0.5, zorder=3, marker='x', 
                          label='Invalid LQR Points')
        
        # Set plot properties
        ax.set_title(f'Agent: {agent_token}', fontsize=10, fontweight='bold', pad=8)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        
        # Add legend only if we have elements to show
        if legend_elements:
            ax.legend(handles=legend_elements, loc='best', frameon=True, framealpha=0.9, 
                     fancybox=True, shadow=True)
        
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axis('equal')
        
        # Add start/end markers (use whichever trajectory is available)
        reference_pos = None
        if len(orig_valid_pos) > 0:
            reference_pos = orig_valid_pos
        elif len(new_valid_pos) > 0:
            reference_pos = new_valid_pos
            
        if reference_pos is not None and len(reference_pos) > 1:
            ax.plot(reference_pos[0, 0], reference_pos[0, 1], 'go', markersize=10, 
                   markeredgecolor='darkgreen', markeredgewidth=2, zorder=10)
            ax.plot(reference_pos[-1, 0], reference_pos[-1, 1], 'rs', markersize=10,
                   markeredgecolor='darkred', markeredgewidth=2, zorder=10)
            # Add text labels for start/end
            ax.text(reference_pos[0, 0], reference_pos[0, 1] + 0.5, 'START', 
                   ha='center', va='bottom', fontsize=7, fontweight='bold', color='darkgreen')
            ax.text(reference_pos[-1, 0], reference_pos[-1, 1] + 0.5, 'END', 
                   ha='center', va='bottom', fontsize=7, fontweight='bold', color='darkred')
        else:
            print(f"  Warning: No valid reference position for start/end markers")
    
    # Hide unused subplots
    for i in range(n_agents, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)  # Make room for the suptitle
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f'lqr_trajectory_comparison-{task}-{cnt}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        print(f"LQR trajectory comparison saved to: {output_path}")
    
    plt.close()

def lqr_track_and_metric_check(scenario_description, agent_token, output_dir=None, task=None, cnt=None):
    """
    Efficiently process agents with LQR tracking and metric checking.
    Stops early if any agent fails metric check.
    """
    scenario_key = list(scenario_description.keys())[0]
    tester = UnifiedLQRV2Tester(pkl_path=None, scenario_description=scenario_description, input_mode='scenario_description')

    # List to store trajectory comparisons for visualization
    trajectory_comparisons = []
    
    for token in agent_token:
        # Step 1: LQR tracking for current agent
        result = tester.test_agent_v2(token)  # Use the new method with proper coordinate handling

        if result['lqr_trajectory'] is not None and result['tracking_performed']:
            new_positions = result['lqr_trajectory']['positions']     # (21, 2) - Now Global coordinates
            new_headings = result['lqr_trajectory']['headings']       # (21, 1)
            new_velocities = result['lqr_trajectory']['velocities']   # (21, 2)
            
            # If the agent is not ego, convert its trajectory from rear-axle back to center coordinates
            if token != 'ego':
                original_track = scenario_description[scenario_key]['object_track'][token]
                agent_length = np.mean(original_track['state']['length'])
                ego_params = get_pacifica_parameters()
                agent_rear_axle_to_center_dist = (agent_length / ego_params.length) * ego_params.rear_axle_to_center
                center_offset_x = agent_rear_axle_to_center_dist * np.cos(new_headings.squeeze())
                center_offset_y = agent_rear_axle_to_center_dist * np.sin(new_headings.squeeze())
                new_positions[:, 0] += center_offset_x
                new_positions[:, 1] += center_offset_y

            original_positions = scenario_description[scenario_key]['object_track'][token]['state']['position']
            original_headings = scenario_description[scenario_key]['object_track'][token]['state']['heading']
            original_velocities = scenario_description[scenario_key]['object_track'][token]['state']['velocity']
            original_valid = scenario_description[scenario_key]['object_track'][token]['state']['valid']


            # 显示原始valid状态
            valid_count = np.sum(original_valid > 0.5)
            total_count = len(original_valid)

            # Store trajectory comparison data for visualization (both in Global coordinates)
            trajectory_comparisons.append({
                'agent_token': token,
                'original_positions': original_positions[:,:2].copy(),  # Global coordinates
                'new_positions': new_positions.copy(),  # Global coordinates from LQR tracker
                'original_headings': original_headings.copy(),
                'new_headings': new_headings.squeeze().copy(),
                'original_valid': original_valid.copy(),  # 从原始scenario description中获取
                'new_valid': original_valid.copy()  # LQR处理后的valid应该与原始一致（LQR只是改变轨迹，不改变valid性）
            })

            # Update the scenario description with new trajectory (Global coordinates)
            scenario_description[scenario_key]['object_track'][token]['state']['position'][:,:2] = new_positions
            scenario_description[scenario_key]['object_track'][token]['state']['heading'] = new_headings.squeeze()
            scenario_description[scenario_key]['object_track'][token]['state']['velocity'] = new_velocities
        else:
            print(f"警告: Agent {token} LQR跟踪失败或未执行")
        
        # Step 2: Immediate metric check for current agent
        results = calculate_metrics_for_agent_from_sd(scenario_description, token, use_segmented=True)
        
        metrics = results['results']
        nc_score, nc_details = metrics['NC']
        dac_score, dac_details = metrics['DAC']
        
        agent_passed = nc_score > 0 and dac_score > 0

        scenario_description[scenario_key]['object_track'][token]['metadata']['metric_check_passed'] = agent_passed
        
        if not agent_passed:
            print(f"❌ Agent {token} failed metric check, stopping validation")
            print(f"   NC分数: {nc_score}, DAC分数: {dac_score}")
            return None

    # All agents passed - generate visualization and return result
    if trajectory_comparisons:
        visualize_lqr_trajectory_comparison(trajectory_comparisons, output_dir, task, cnt)
        print(f"Generated LQR trajectory comparison visualization for {len(trajectory_comparisons)} agents")

    return scenario_description


def setup_logging(log_dir=None, log_filename=None):
    """Setup logging to save terminal output to file while still displaying on console."""
    if log_dir is None:
        log_dir = os.path.join(os.getcwd(), 'logs')
    
    os.makedirs(log_dir, exist_ok=True)
    
    if log_filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"pipeline_{timestamp}.log"
    
    log_filepath = os.path.join(log_dir, log_filename)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filepath, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)  # Also display on console
        ]
    )
    
    # Create a custom logger
    logger = logging.getLogger(__name__)
    
    # Override print function to also log to file
    original_print = print
    def logged_print(*args, **kwargs):
        # Convert all arguments to string and join them
        message = ' '.join(str(arg) for arg in args)
        logger.info(message)
        # Still call original print for immediate console output
        original_print(*args, **kwargs)
    
    # Replace built-in print with logged version
    import builtins
    builtins.print = logged_print
    
    print(f"Logging initialized. Log file: {log_filepath}")
    return log_filepath


def setup_model_and_feature_builder(cfg):
    """Initialize model and feature builder from configuration."""
    model = build_torch_module_wrapper(cfg.model)
    if cfg.checkpoint:
        my_ckpt = torch.load(cfg.checkpoint, map_location="cpu")
        my_ckpt["state_dict"] = {k[6:]: v for k, v in my_ckpt["state_dict"].items()}
        model.load_state_dict(my_ckpt["state_dict"], strict=True)
    
    # Move model to GPU if available
    if torch.cuda.is_available():
        model = model.cuda()
    
    feature_builder = model.get_list_of_required_feature()[0]
    return model, feature_builder


def process_scene_tensor(scene_tensor_wrapper, model, task="intent_attack"):
    """Common processing pipeline for scene tensor wrapper."""
    # Get the device where the model is located
    device = next(model.parameters()).device
    
    # Convert to tensor with correct device, process, and convert back to numpy
    scene_tensor_wrapper = to_tensor(scene_tensor_wrapper, device=device)
    new_scene_tensor_wrapper, generator_infos_dict = generate_new_scene_tensor_wrapper_from_wrapper_v2(
        scene_tensor_wrapper, model, task
    )
    new_scene_tensor_wrapper = to_numpy(new_scene_tensor_wrapper)
    

    return new_scene_tensor_wrapper, generator_infos_dict


def save_scenario_description(scenario_description, output_dir, filename_prefix):
    """Save scenario description to file."""
    output_dir_full = os.path.join(output_dir, filename_prefix)
    if scenario_description and output_dir:
        os.makedirs(output_dir_full, exist_ok=True)
        output_file = os.path.join(output_dir_full, f"{filename_prefix}.pkl")
        with open(output_file, "wb") as f:
            pickle.dump(scenario_description, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved scenario description to {output_file}")


def process_database_based_approach(cfg, model, feature_builder):
    """Process using direct database access approach."""
    # root_path = f"/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/scripts/generation_general/output/world_model_generated/{cfg.data_type}"
    # scenario_list = os.listdir(root_path)
    # for scenario in scenario_list:
    #     path = os.path.join(root_path, scenario, 'combined')
    #     if os.path.exists(path):
    #         shutil.rmtree(path)
    print("Using direct database access for multi-task batched...")
    
    # Get configuration parameters
    data_root = cfg.scenario_builder.data_root
    map_root = cfg.scenario_builder.map_root
    log_names = cfg.log_names
    config_tokens = cfg.tokens if hasattr(cfg, 'tokens') else []
    
    # Load log information and create token mapping
    with jsonlines.open('/cpfs01/shared/opendrivelab/sii/luyuhang/nuplan_log_infos.jsonl', 'r') as reader:
        log_name2lidar_pc_token = {item['log_name']: item for item in reader}
    
    selected_tokens = set(config_tokens)
    token_mapping = {}
    for log_name in log_name2lidar_pc_token:
        for tokens in log_name2lidar_pc_token[log_name]['lidar_pc_tokens']:
            if tokens in selected_tokens:
                token_mapping[tokens] = log_name
    
    log_names = list(token_mapping.values())
    lidarpc_tokens = list(token_mapping.keys())
    task = ['goal_conditional_copy_with_noise', 'intent_attack_with_goal_selection']

    # Process each log and token pair
    for log_name, lidarpc_token in zip(log_names, lidarpc_tokens):
    
        digitaltwin_data_root = digitaltwin_data_root_dict[cfg.data_type]
        digitaltwin_data_folder = os.path.join(digitaltwin_data_root, f"{log_name}-{lidarpc_token}")
        filename_prefix = f"{log_name}-{lidarpc_token}"
        video_scene_dict_path = os.path.join(digitaltwin_data_folder, "video_scene_dict.pkl")
        output_path = os.path.join(cfg.output_dir, filename_prefix, f"{filename_prefix}.pkl")
        
        # if os.path.exists(output_path) or not os.path.exists(video_scene_dict_path):
        #     continue
        if not os.path.exists(video_scene_dict_path):
            continue
        
        print(f"Processing {filename_prefix}")
        # Initialize database and map API
        log_db = NuPlanDB(data_root=data_root, load_path=log_name)
        map_api = get_maps_api(map_root, "nuplan-maps-v1.0", log_db.log.map_version)

        scene_tensor_wrapper = get_features_from_db(
            feature_builder, 
            log_name, 
            lidarpc_token,
            data_root,
            map_root,
            past_timesteps=cfg.num_history_frames,
            future_timesteps=cfg.num_future_frames,
            world_engine_compatible=cfg.world_engine_compatible
        )
        
        # Generate valid scenarios
        final_scenario_description = generate_valid_scenarios(
            scene_tensor_wrapper, model, task, map_api, data_root, 
            digitaltwin_data_root=digitaltwin_data_root,
            output_dir=os.path.join(cfg.output_dir, filename_prefix)
        )
            
        # Save results and update status
        if final_scenario_description and len(final_scenario_description) > 0:
            save_scenario_description(final_scenario_description, cfg.output_dir, filename_prefix)
        else:
            print(f"No valid scenario description found for {filename_prefix}")


def generate_valid_scenarios(scene_tensor_wrapper, model, tasks, map_api, data_root, digitaltwin_data_root=None, output_dir=None):
    """Generate valid scenarios through multiple iterations with validation."""
    original_scene_tensor_wrapper = copy.deepcopy(scene_tensor_wrapper)

    visualize_scene_tensor_global(
        scene_tensor=original_scene_tensor_wrapper.scene_tensor, 
        local_to_global=original_scene_tensor_wrapper.trans, 
        center=original_scene_tensor_wrapper.center, 
        global_offset=original_scene_tensor_wrapper.offset, 
        output_dir=output_dir
    )

    final_scenario_description = {}
    
    task_configs = [
        {
            'task': tasks[0],
            'max_iterations': 30,
            'max_success': 7,
            'success_counter': 0
        },
        {
            'task': tasks[1], 
            'max_iterations': 20,
            'max_success': 3,
            'success_counter': 0
        }
    ]

    def process_single_task(task_config, base_counter=0):
        """Process a single task with the given configuration."""
        task = task_config['task']
        max_iterations = task_config['max_iterations']
        max_success = task_config['max_success']
        success_counter = task_config['success_counter']
        
        for i in range(max_iterations):
            if success_counter >= max_success:
                break
                
            try:
                # Process scene tensor
                scene_tensor_wrapper_copy = copy.deepcopy(original_scene_tensor_wrapper)
                new_scene_tensor_wrapper, generator_infos_dict = process_scene_tensor(
                    scene_tensor_wrapper_copy, model, task
                )
                
                attack_agent_token = generator_infos_dict.get("attack_agent_token", None)
                scenario_valid = generator_infos_dict.get("scenario_valid", False)

                if not scenario_valid:
                    continue
                
                # Convert to scenario description
                scenario_description = convert_scene_tensor_wrapper_to_scenario_description(
                    new_scene_tensor_wrapper, map_api, data_root, digitaltwin_data_root=digitaltwin_data_root
                )
                
                # Determine agent tokens
                agent_tokens = ['ego']
                if attack_agent_token is not None:
                    if isinstance(attack_agent_token, str):
                        agent_tokens.append(attack_agent_token)
                    elif isinstance(attack_agent_token, list):
                        agent_tokens.extend(attack_agent_token)
                    else:
                        print(f"Warning: Invalid attack_agent_token type: {type(attack_agent_token)}")
                        continue

                # LQR tracking and metric check
                scenario_description = lqr_track_and_metric_check(
                    scenario_description, agent_tokens, output_dir, task, success_counter
                )
                
                if scenario_description is not None:
                    # Visualize successful scenario
                    visualize_scenario_description(
                        scenario_description, 
                        output_dir=output_dir, 
                        output_filename=f"scenario_description-{task}-{success_counter}.gif"
                    )
                    
                    # Update scenario metadata
                    scenario_keys = list(scenario_description.keys())
                        
                    ori_token = scenario_keys[0]
                    current_total = base_counter + success_counter
                    new_key_token = f"{ori_token}-{current_total:03d}"
                    new_sd_token = f"{scenario_description[ori_token]['token']}-{task}"
                    
                    scenario_description[ori_token].update({
                        'id': new_key_token,
                        'name': new_key_token,
                        'token': new_sd_token
                    })
                    
                    final_scenario_description[new_key_token] = scenario_description[ori_token]
                    success_counter += 1
                else:
                    # Clean up failed visualization file
                    failed_viz_path = os.path.join(output_dir, f'lqr_trajectory_comparison-{task}-{success_counter}.png')
                    if os.path.exists(failed_viz_path):
                        try:
                            os.remove(failed_viz_path)
                        except OSError as e:
                            print(f"Warning: Could not remove failed visualization file: {e}")
                            
            except Exception as e:
                print(f"Error processing task {task}, iteration {i}: {e}")
                continue
        
        return success_counter

    # Process each task
    total_success = 0
    for task_config in task_configs:
        task_config['success_counter'] = process_single_task(task_config, total_success)
        total_success += task_config['success_counter']
        print(f"Task {task_config['task']}: {task_config['success_counter']}/{task_config['max_success']} successful scenarios")

    print(f"Total successful scenarios generated: {total_success}")
    return final_scenario_description



def main():
    # Load configuration
    cfg_path = '/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/scripts/generation_general/configs/v2/navtrain_50pct_with_aug/navtrain_ep_per1.yaml'
    with open(cfg_path, 'r') as f:
        cfg = OmegaConf.load(f)
    

    # Setup logging
    log_dir = cfg.get('log_dir', './logs')
    log_filename = f"{cfg.get('task_type', None)}-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_filepath = setup_logging(log_dir, log_filename)
    
    print("=== Pipeline Started ===")
    print(f"Configuration loaded from: {cfg_path}")
    print(f"Logs will be saved to: {log_filepath}")
    
    # Setup model and feature builder
    model, feature_builder = setup_model_and_feature_builder(cfg)
    
    process_database_based_approach(cfg, model, feature_builder)
    
    print("=== Pipeline Completed Successfully ===")


if __name__ == '__main__':
    main()

