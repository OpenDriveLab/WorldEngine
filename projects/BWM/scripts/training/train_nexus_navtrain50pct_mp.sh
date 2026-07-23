#! /usr/bin/env bash
SAVE_DIR="/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/logs"
EXPERIMENT="train_navtrain_50pct_with_aug"
JOB_NAME="nuplan"

CACHE_DIR=/nas/shared/opendrivelab/luyuhang/nuplan/trainval/cache_nexus_nuplan/navtrain_50pct_with_aug
CACHE_META_PATH=/nas/shared/opendrivelab/luyuhang/nuplan/trainval/cache_nexus_nuplan/navtrain_50pct_with_aug/metadata/navtrain_50pct_with_aug_metadata_node_0.csv

export NUPLAN_SENSOR_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/nuplan-v1.1/sensor_blobs
export NUPLAN_DATA_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/nuplan-v1.1/splits/trainval
export NUPLAN_MAPS_ROOT=/cpfs01/shared/opendrivelab/datasets/nuplan/dataset/maps
export NUPLAN_DEVKIT_PATH=/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/third_party/nuplan-devkit

NUM_GPUS=16
BATCH_SIZE_PER_GPU=64
NUM_ACCUM_BATCHES=$((1024 / BATCH_SIZE_PER_GPU / NUM_GPUS))
NUM_WORKERS=12

export PYTHONPATH=$PWD:$PYTHONPATH
export PYTHONPATH=$NUPLAN_DEVKIT_PATH:$PYTHONPATH

wandb login 6d3a1b6c6c97f461e5746235526eefd17c01e7c1
export USE_WANDB=true
export WANDB_PROJECT="Nexus"
export WANDB_EXP_NAME="navtrain 50pct with aug"
export WANDB_ENTITY="opendrivelab"

# 使用SLURM的srun进行多节点训练
# 只需要提交一个作业，SLURM会自动分配到两个节点

srun --nodes=2 --ntasks-per-node=8 --gres=gpu:8 \
    python -W ignore $PWD/nuplan_extent/planning/script/run_training.py \
    group=$SAVE_DIR \
    cache.cache_path=$CACHE_DIR \
    cache.cache_metadata_path=$CACHE_META_PATH \
    cache.force_feature_computation=false \
    cache.use_cache_without_dataset=true \
    cache.versatile_caching=false \
    experiment_name=$EXPERIMENT \
    job_name=$JOB_NAME \
    py_func=train \
    seed=0 \
    +lightning.trainer.params.num_nodes=2 \
    +training=training_nuplan_nexus \
    scenario_builder=nuplan \
    scenario_builder.data_root=$NUPLAN_DATA_ROOT \
    lightning.trainer.params.max_epochs=350 \
    lightning.trainer.params.max_time=14:32:00:00 \
    lightning.trainer.params.gradient_clip_val=1.0 \
    lightning.trainer.params.num_sanity_val_steps=64 \
    lightning.trainer.params.strategy=ddp_find_unused_parameters_true \
    lightning.trainer.params.fast_dev_run=false \
    lightning.trainer.params.detect_anomaly=false \
    lightning.trainer.params.log_every_n_steps=10 \
    lightning.trainer.checkpoint.monitor=loss/train_loss \
    +lightning.trainer.overfitting.enable=false \
    +lightning.trainer.overfitting.params.overfit_batches=0 \
    +lightning.trainer.params.val_check_interval=1.0 \
    lightning.trainer.params.accumulate_grad_batches=$NUM_ACCUM_BATCHES \
    data_loader.params.batch_size=$BATCH_SIZE_PER_GPU \
    data_loader.params.num_workers=$NUM_WORKERS \
    data_loader.params.pin_memory=true \
    worker=single_machine_thread_pool \
    model=nexus \
    +model.forcing=false \
    optimizer=adamw \
    optimizer.lr=1e-3 \
    optimizer.weight_decay=0.01 \
    scenario_filter=all_scenarios \
    lr_scheduler=warmup_cos_lr \
    +lightning.trainer.resume_training=true \
    +checkpoint.resume=true \
    +checkpoint.strict=true \
    +checkpoint.ckpt_path=null