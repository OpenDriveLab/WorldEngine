
# SAVE_DIR="/mnt/nas20/kun.li/workspace/trained_params/nuplan/simulation_save_dir"
# SAVE_DIR='/mnt/nas37/kun.li/workspace/trained_params/nuplan/simulation_save_dir'
SAVE_DIR=/nas/shared/opendrivelab/zhouyunsong/nuplan/trainval/cache_nuPlan
# SAVE_DIR="/mnt/nas37/yihan01.hu/workspace/trained_params/nuplan/simulation_save_dir/"


# MODEL_PATH="/mnt/nas37/kun.li/workspace/policy_model/training/nuplan_v1.1/raster_35W/resnet18_unet_vcs_rearAxle_pertubation_11_trajectory_4s_epoch20/training_raster_model/2023.10.09.15.35.15/checkpoints/epoch\=19.ckpt"
MODEL_PATH=CHECKPOINT_PATH=/cpfs01/shared/opendrivelab/opendrivelab_hdd/zhouyunsong/nuplan/trainval/cache_nuPlan/test_nuplan/training_world_model/2024.11.08.15.28.09/best_model/last.ckpt


# EXPERIMENT="tmp"
# EXPERIMENT="nuplan_v1.1/raster_375k/resnet18_pertubation_11_trajectory_epoch20/world_model_ego_isLast"
# EXPERIMENT="nuplan_v1.1/pdm/"
EXPERIMENT=test_nuplan


export NUPLAN_SENSOR_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/nuplan-v1.1/sensor_blobs
export NUPLAN_DATA_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/nuplan-v1.1/splits/trainval
export NUPLAN_MAPS_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/maps

export NUPLAN_HYDRA_CONFIG_PATH=$PWD/nuplan_extent/planning/script/config
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 # #4,5 #,5,6,7,0,1,2,3


# Dataset split to use
# Options: 
#   - "test14-random"
#   - "test14-hard"
#   - "val14"
SPLIT="val14"  # e.g., "val14"

# Challenge type
# Options: 
#   - "closed_loop_nonreactive_agents"
#   - "closed_loop_reactive_agents"
CHALLENGE="closed_loop_reactive_agents"  # e.g., "closed_loop_nonreactive_agents"

if [ "$SPLIT" == "val14" ]; then
    SCENARIO_BUILDER="nuplan"
else
    SCENARIO_BUILDER="nuplan_challenge"
fi
###################################

# conda env hoplan2
python -W ignore $PWD/nuplan_extent/planning/script/run_simulation.py \
    experiment_name=$EXPERIMENT \
    group=$SAVE_DIR \
    +simulation='closed_loop_reactive_agents' \
    planner=ml_planner \
    planner.ml_planner.model_config='${model}' \
    planner.ml_planner.checkpoint_path=$MODEL_PATH \
    common_cfg=policy_model \
    common_cfg.input_cfg.input_channel_indexes=[0,1,2,3,4,5] \
    common_cfg.output_cfg.trajectory_steps=16 \
    common_cfg.output_cfg.time_horizon=8. \
    scenario_builder=$SCENARIO_BUILDER \
    scenario_filter=$SPLIT \
    scenario_builder.data_root=$NUPLAN_DATA_ROOT \
    scenario_builder.scenario_mapping.subsample_ratio_override=0.5 \
    model=nexus \
    scenario_filter.timestamp_threshold_s=15 \
    number_of_gpus_allocated_per_simulation=1.0 \
    scenario_builder.map_root=$NUPLAN_MAPS_ROOT \
    scenario_filter.num_scenarios_per_type=1 \
    ~callback.simulation_nuboard_video_callback \
    simulation_history_buffer_duration=6.0 \
    worker.threads_per_node=8 \
    max_callback_workers=8 \
    observation=world_model_agents_observation \
    callback.simulation_feature_video_callback.visualize_all_scenarios=True \
    scenario_filter.limit_total_scenarios=1 \

