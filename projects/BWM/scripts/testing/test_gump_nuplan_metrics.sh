SAVE_DIR=/nas/shared/opendrivelab/zhouyunsong/nuplan/trainval/cache_nuPlan
CACHE_DIR=/nas/shared/opendrivelab/zhouyunsong/nuplan/trainval/cache
CACHE_META_PATH=/nas/shared/opendrivelab/zhouyunsong/nuplan/trainval/cache/metadata/cache_metadata_node_0.csv
export NUPLAN_SENSOR_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/nuplan-v1.1/sensor_blobs
export NUPLAN_DATA_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/nuplan-v1.1/splits/trainval
export NUPLAN_MAPS_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/maps

# gump
CHECKPOINT_PATH='/cpfs01/user/yenaisheng/epoch_llama_sm.ckpt'

EXPERIMENT=test_nuplan
export PYTHONPATH=$PWD:$PYTHONPATH
export PYTHONPATH=$NUPLAN_DEVKIT_PATH:$PYTHONPATH
export DEBUG=1
# export WANDB_MODE=offline
wandb login 6d3a1b6c6c97f461e5746235526eefd17c01e7c1

export USE_WANDB=False # False
export WANDB_PROJECT="scenegen_project"
export WANDB_EXP_NAME="gump"
export WANDB_ENTITY="opendrivelab"

python -W ignore $PWD/nuplan_extent/planning/script/run_training.py \
    group=$SAVE_DIR \
    cache.cache_path=$CACHE_DIR \
    cache.cache_metadata_path=$CACHE_META_PATH \
    cache.force_feature_computation=false \
    cache.use_cache_without_dataset=true \
    cache.versatile_caching=false \
    experiment_name=$EXPERIMENT \
    py_func=train \
    seed=0 \
    +training=training_nuplan_gump_v1_1 \
    scenario_builder=nuplan \
    scenario_builder.data_root=$NUPLAN_DATA_ROOT \
    lightning.trainer.params.num_sanity_val_steps=3 \
    scenario_builder.scenario_mapping.subsample_ratio_override=1 \
    lightning.trainer.params.accelerator=gpu \
    lightning.trainer.params.max_epochs=15 \
    lightning.trainer.params.max_time=14:32:00:00\
    lightning.trainer.params.gradient_clip_val=5.0 \
    lightning.trainer.params.strategy=ddp_find_unused_parameters_false \
    +lightning.trainer.params.val_check_interval=1 \
    lightning.trainer.params.accumulate_grad_batches=1\
    data_loader.params.batch_size=64 \
    data_loader.params.num_workers=0 \
    worker=single_machine_thread_pool \
    model=gump_nuplan_lamma_sm_v1_1 \
    optimizer=adamw \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=1e-3 \
    lr_scheduler=multistep_lr \
    lr_scheduler.milestones=[8,13] \
    lr_scheduler.gamma=0.2 \
    lightning.trainer.checkpoint.resume_training=true \
    scenario_filter=all_scenarios \
    +checkpoint.strict=true \
    +checkpoint.resume=true \
    +checkpoint.ckpt_path=$CHECKPOINT_PATH 

