"""
Main pipeline entry point for BWM data processing and generation.
Supports three modes: scenario-based, database-based, and road block-based processing.
"""
import argparse
import sys
import os
import pickle
import copy
import logging
import datetime
import shutil
from pathlib import Path

# Make repository-local BWM packages importable regardless of the caller's cwd.
BWM_ROOT = Path(__file__).resolve().parents[2]
if str(BWM_ROOT) not in sys.path:
    sys.path.insert(0, str(BWM_ROOT))

from omegaconf import DictConfig, OmegaConf
import torch
from torch.cuda.amp import autocast
import numpy as np
from tqdm import tqdm
from nuplan.planning.script.builders.worker_pool_builder import build_worker
from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder
from nuplan.planning.script.builders.model_builder import build_torch_module_wrapper
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from utils.config_loader import (
    ConfigError,
    RUNTIME_PATH_KEYS,
    load_entrypoint_config,
    validate_runtime_paths,
)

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

from post_processor.eval_metric.example_usage import calculate_metrics_for_agent_from_sd

NAVTRAIN_ASSETS_ROOT = "/inspire/hdd/project/roboticsystem2/wangcaojun-240208020180/repo-wcj/WorldEngine/data/sim_engine/assets/navtrain/assets"

digitaltwin_data_root_dict = {
    'navtest_failures': NAVTRAIN_ASSETS_ROOT,
    'navtrain_offroad': NAVTRAIN_ASSETS_ROOT,
    'navtrain_ep_per1': NAVTRAIN_ASSETS_ROOT,
    'navtrain_collision': NAVTRAIN_ASSETS_ROOT,
}


def metric_check(scenario_description, agent_token, output_dir=None, task=None, cnt=None):
    """
    Efficiently process agents with LQR tracking and metric checking.
    Stops early if any agent fails metric check.
    """
    scenario_key = list(scenario_description.keys())[0]

    for token in agent_token:
        object_track = scenario_description[scenario_key]['object_track']
        if token not in object_track:
            print(f"⚠️  Agent {token} not found in object_track, skipping metric check")
            continue

        results = calculate_metrics_for_agent_from_sd(scenario_description, token, use_segmented=True)

        metrics = results['results']
        nc_score, nc_details = metrics['NC']
        dac_score, dac_details = metrics['DAC']

        agent_passed = nc_score > 0 and dac_score > 0

        object_track[token]['metadata']['metric_check_passed'] = agent_passed

        if not agent_passed:
            print(f"❌ Agent {token} failed metric check, stopping validation")
            print(f"   NC分数: {nc_score}, DAC分数: {dac_score}")
            return None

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


def process_database_based_approach(
    cfg,
    model,
    feature_builder,
    digitaltwin_data_root,
):
    """Process using direct database access approach."""
    print("Using direct database access for multi-task batched...")

    data_root = cfg.scenario_builder.data_root
    map_root = cfg.scenario_builder.map_root

    # Load token filter from scene_filter_path if provided, else fall back to cfg.tokens
    if hasattr(cfg, 'scene_filter_path') and cfg.scene_filter_path:
        scene_filter_cfg = OmegaConf.load(cfg.scene_filter_path)
        config_tokens = set(scene_filter_cfg.tokens) if scene_filter_cfg.get('tokens') else None
    else:
        config_tokens = set(cfg.tokens) if hasattr(cfg, 'tokens') and cfg.tokens else None

    # Build (log_name, lidarpc_token) pairs from asset folder names.
    # Folder name format: "{log_name}-{lidarpc_token}"
    token_mapping = {}
    for folder_name in os.listdir(digitaltwin_data_root):
        video_scene_dict_path = os.path.join(digitaltwin_data_root, folder_name, "video_scene_dict.pkl")
        if not os.path.exists(video_scene_dict_path):
            continue
        log_name, lidarpc_token = folder_name.rsplit('-', 1)
        if config_tokens is None or lidarpc_token in config_tokens:
            token_mapping[lidarpc_token] = log_name

    lidarpc_tokens = list(token_mapping.keys())
    log_names = list(token_mapping.values())
    task = ['goal_conditional_copy_with_noise', 'intent_attack_with_goal_selection']

    # Process each log and token pair
    for log_name, lidarpc_token in zip(log_names, lidarpc_tokens):
    
        digitaltwin_data_folder = os.path.join(digitaltwin_data_root, f"{log_name}-{lidarpc_token}")
        filename_prefix = f"{log_name}-{lidarpc_token}"
        video_scene_dict_path = os.path.join(digitaltwin_data_folder, "video_scene_dict.pkl")
        output_path = os.path.join(cfg.output_dir, filename_prefix, f"{filename_prefix}.pkl")
        
        if os.path.exists(output_path) or not os.path.exists(video_scene_dict_path):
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
                scenario_description = metric_check(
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
                    
            except torch.cuda.OutOfMemoryError:
                print(f"CUDA OOM in task {task}, iteration {i} — stopping task early")
                torch.cuda.empty_cache()
                break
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



LEGACY_RUNTIME_CONFIG_KEYS = (
    "checkpoint",
    "scenario_builder.data_root",
    "scenario_builder.map_root",
    "scenario_builder.sensor_root",
)


def parse_args(argv=None):
    """Parse the small public CLI for the BWM generation pipeline."""
    parser = argparse.ArgumentParser(description="Run the BWM generation pipeline.")
    parser.add_argument(
        "--config",
        help="Repository-relative path to a layered BWM scenario YAML.",
    )
    parser.add_argument(
        "--validate-config",
        action="store_true",
        help="Load and summarize configuration without starting generation.",
    )
    return parser.parse_args(argv)


def _display_value(value):
    return "<unset>" if value is None else value


def print_config_summary(loaded):
    """Print a deterministic, side-effect-free summary of a loaded config."""
    cfg = loaded.config
    runtime_keys = (
        RUNTIME_PATH_KEYS
        if loaded.mode == "layered"
        else LEGACY_RUNTIME_CONFIG_KEYS
    )
    missing_runtime = [
        key for key in runtime_keys if OmegaConf.select(cfg, key) is None
    ]
    print("=== BWM Configuration ===")
    print(f"mode: {loaded.mode}")
    print(f"source: {loaded.source}")
    print(f"scenario_name: {_display_value(cfg.get('scenario_name'))}")
    print(f"data_type: {_display_value(cfg.get('data_type'))}")
    print(f"scene_filter_path: {_display_value(cfg.get('scene_filter_path'))}")
    print(f"log_names_count: {len(cfg.get('log_names') or [])}")
    print(f"tokens_count: {len(cfg.get('tokens') or [])}")
    print(
        "num_history_frames: "
        f"{_display_value(cfg.get('num_history_frames'))}"
    )
    print(
        "num_future_frames: "
        f"{_display_value(cfg.get('num_future_frames'))}"
    )
    if loaded.mode == "layered":
        for key in RUNTIME_PATH_KEYS:
            print(f"{key}: {_display_value(OmegaConf.select(cfg, key))}")

    print(
        "runtime_unset: "
        + (", ".join(missing_runtime) if missing_runtime else "none")
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        loaded = load_entrypoint_config(args.config)
        if loaded.mode == "layered":
            validate_runtime_paths(loaded.config)
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    if loaded.mode == "legacy":
        print(
            "Using legacy BWM configuration; pass --config to use "
            "a layered scenario."
        )

    if args.validate_config:
        print_config_summary(loaded)
        return 0

    cfg = loaded.config
    cfg_path = loaded.source

    # Setup logging
    log_dir = cfg.get('log_dir', './logs')
    log_filename = f"{cfg.get('task_type', None)}-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_filepath = setup_logging(log_dir, log_filename)
    
    print("=== Pipeline Started ===")
    print(f"Configuration loaded from: {cfg_path}")
    print(f"Logs will be saved to: {log_filepath}")
    
    # Setup model and feature builder
    model, feature_builder = setup_model_and_feature_builder(cfg)
    
    digitaltwin_data_root = (
        cfg.digitaltwin_data_root
        if loaded.mode == "layered"
        else digitaltwin_data_root_dict[cfg.data_type]
    )
    process_database_based_approach(
        cfg,
        model,
        feature_builder,
        digitaltwin_data_root,
    )
    
    print("=== Pipeline Completed Successfully ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

