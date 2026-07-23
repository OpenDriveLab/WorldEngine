#! /usr/bin/env bash
EXPERIMENT=caching
SAVE_DIR=/cpfs01/shared/opendrivelab/opendrivelab_hdd/zhouyunsong/nuplan/trainval/cache_nuPlan
CACHE_DIR=/cpfs01/shared/opendrivelab/opendrivelab_hdd/zhouyunsong/nuplan/trainval/cache_tokenized_adv
ADV_PATH=/cpfs01/shared/opendrivelab/opendrivelab_hdd/zhouyunsong/nuplan/trainval/cache_tokenized_adv_CAT
CAT_PATH=/cpfs01/user/yenaisheng/SceneGen/third_party/CAT

export NUPLAN_SENSOR_ROOT=/cpfs01/shared/opendrivelab/opendrivelab_hdd/nuplan/dataset/nuplan-v1.1/sensor_blobs
export NUPLAN_DATA_ROOT=/cpfs01/shared/opendrivelab/opendrivelab_hdd/nuplan/dataset/nuplan-v1.1/splits/trainval
export NUPLAN_MAPS_ROOT=/cpfs01/shared/opendrivelab/opendrivelab_hdd/nuplan/dataset/maps
export PYTHONPATH=$PWD:$PYTHONPATH
export PYTHONPATH=$NUPLAN_DEVKIT_PATH:$PYTHONPATH
export PYTHONPATH=$CAT_PATH:$PYTHONPATH
export OPENBLAS_NUM_THREADS=1 # This is to avoid OpenBlas creating too many threads
export OMP_NUM_THREADS=1  # Control the number of threads per process for OpenMP

NUM_WORKERS=192
CONVERT_WORKERS=$((NUM_WORKERS * 20))

python nuplan_extent/planning/script/run_training.py \
    group=$SAVE_DIR \
    cache.cache_path=$CACHE_DIR \
    cache.force_feature_computation=true \
    cache.versatile_caching=false \
    experiment_name=$EXPERIMENT \
    py_func=cache_adv \
    +caching=cache_nuplan_nexus_adv\
    scenario_builder=nuplan \
    scenario_builder.data_root=$NUPLAN_DATA_ROOT \
    scenario_builder.map_root=$NUPLAN_MAPS_ROOT \
    scenario_builder.sensor_root=$NUPLAN_SENSOR_ROOT \
    scenario_filter=all_scenarios \
    scenario_builder.scenario_mapping.subsample_ratio_override=0.5 \
    worker=single_machine_thread_pool \
    worker.use_process_pool=true \
    worker.max_workers=96 \
    worker.max_workers=$NUM_WORKERS \
    +convert_workers=$CONVERT_WORKERS \
    model=adv_nexus \
    +store_mid_results=true \
    model.feature_builders.0.adv_path=$ADV_PATH\
    scenario_filter.timestamp_threshold_s=15 \
    scenario_filter.expand_scenarios=false \
    scenario_filter.remove_invalid_goals=false \