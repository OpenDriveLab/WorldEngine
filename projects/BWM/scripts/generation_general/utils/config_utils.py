"""
Configuration utility functions.
"""
from omegaconf import DictConfig, OmegaConf


def update_config_for_training(cfg: DictConfig) -> None:
    """
    Update configuration for training by modifying scenario filter and builder settings.
    
    Args:
        cfg: Omegaconf dictionary configuration
    """
    # Set the struct to False to allow changes to the config
    OmegaConf.set_struct(cfg, False)
    # You can change settings in cfg here

    # choose your scenario log name and lidar_pc token
    cfg.scenario_filter.log_names = ['log_1', 'log_2']
    cfg.scenario_filter.scenario_tokens = ['lidar_pc_1', 'lidar_pc_2']
    # specify the root directories for nuplan data and maps
    cfg.scenario_builder.scenario_mapping.data_root = 'NUPLAN_DATA_ROOT'
    cfg.scenario_builder.scenario_mapping.map_root = 'NUPLAN_MAP_ROOT'

    # Save all interpolations and remove keys that were only used for interpolation and have no further use.
    OmegaConf.resolve(cfg)
    # Freeze the config to avoid accidental changes
    OmegaConf.set_struct(cfg, True)
    return cfg 