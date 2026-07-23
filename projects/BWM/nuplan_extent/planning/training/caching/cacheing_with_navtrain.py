import gc
import itertools
import logging
import os
import uuid
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Union
from omegaconf import DictConfig
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor, as_completed
from tqdm import tqdm
import os
from pathlib import Path
from hydra.utils import instantiate
import torch 
import numpy as np
from nuplan.database.nuplan_db.nuplan_db_utils import get_lidarpc_sensor_data
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    get_lidarpc_tokens_with_scenario_tag_from_db,
    get_sensor_data_token_timestamp_from_db,
    get_sensor_token_map_name_from_db
)
from nuplan.planning.script.builders.worker_pool_builder import build_worker
from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder
from nuplan.planning.script.builders.scenario_filter_builder import build_scenario_filter
from nuplan.planning.script.builders.model_builder import build_torch_module_wrapper
from nuplan.planning.scenario_builder.abstract_scenario_builder import AbstractScenarioBuilder, RepartitionStrategy
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan.planning.training.modeling.types import TargetsType
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
from nuplan.planning.training.experiments.cache_metadata_entry import CacheMetadataEntry, CacheResult, save_cache_metadata
from nuplan.planning.training.preprocessing.feature_preprocessor import FeaturePreprocessor
from nuplan.planning.utils.multithreading.worker_utils import chunk_list, worker_map

logger = logging.getLogger(__name__)

def get_openscenes_lidarpc_tokens(log_name):
    """
    Get all lidarpc tokens from openscene data.
    """
    openscene_dataroot = "/cpfs01/shared/opendrivelab/sii/luyuhang/WorldEngine/data/openscene-v1.1"
    openscene_data_infos = os.path.join(openscene_dataroot, 'meta_datas', 'trainval', f"{log_name}.pkl")
    if not os.path.exists(openscene_data_infos):
        openscene_data_infos = os.path.join(openscene_dataroot, 'meta_datas', 'test', f"{log_name}.pkl")
    if not os.path.exists(openscene_data_infos):
        assert False, f"OpenScene data not found: {openscene_data_infos}"
    try:
        openscene_data = pickle.load(open(openscene_data_infos, 'rb'))
        lidar_pc_tokens = []
        for os_data in openscene_data:
            lidar_path = os_data['lidar_path']
            lidar_pc_tokens.append(lidar_path.split('/')[-1].split('.')[0])
        return lidar_pc_tokens
    except Exception as e:
        assert False, f"Failed to load OpenScene data: {e}"

def get_openscenes_scenarios(custom_tokens_config, map_root, map_version, data_root, sensor_root):
    with open("/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/cache_nuplan/caching/log_tokens_timestep_dict.pkl", "rb") as f:
        log_tokens_dict = pickle.load(f)
    openscenes_scenarios = []
    log_names = []
    for log_name, lidar_token in custom_tokens_config:
        log_names.append(log_name)
    log_names = list(set(log_names))
    custom_scenarios = []

    def get_openscenes_scenarios_group(openscenes_tokens):
        group_size = 30
        overlap = 21
        step = group_size - overlap

        groups = []
        num_groups = (len(openscenes_tokens) - overlap) // step
        for i in range(num_groups):
            start_idx = i * step
            end_idx = start_idx + group_size
            group = openscenes_tokens[start_idx:end_idx]
            if len(group) == group_size:
                groups.append(group)

        if len(openscenes_tokens) >= group_size:
            last_group = openscenes_tokens[-group_size:]
            if groups == [] or last_group != groups[-1]:
                groups.append(last_group)
        return groups

    for log_name in log_names:
        openscenes_tokens = get_openscenes_lidarpc_tokens(log_name)
        groups = get_openscenes_scenarios_group(openscenes_tokens)
        for group in groups:
            lidar_token = group[6]

            timestamp = get_sensor_data_token_timestamp_from_db(
                f"{data_root}/{log_name}.db", 
                get_lidarpc_sensor_data(), 
                lidar_token
            )
            if timestamp is None:
                logger.warning(f"Token {lidar_token} 在log {log_name} 中无法获取时间戳，跳过")
                continue
                
            map_name = get_sensor_token_map_name_from_db(
                f"{data_root}/{log_name}.db", 
                get_lidarpc_sensor_data(), 
                lidar_token
            )
            if map_name is None:
                logger.warning(f"Token {lidar_token} 在log {log_name} 中无法获取地图名称，跳过")
                continue

            all_tokens = log_tokens_dict[log_name]['tokens']
            # 找到当前token在列表中的位置
            current_token_index = None
            if lidar_token not in all_tokens:
                logger.warning(f"Token {lidar_token} 在log {log_name} 中未找到，跳过")
                continue
            else:
                current_token_index = all_tokens.index(lidar_token)
            
            tokens_per_second = 20  # 0.05秒间隔（原始数据频率）
            tokens_needed_before = 3 * tokens_per_second  # 前3秒
            tokens_needed_after = 12 * tokens_per_second   # 后12秒
            total_tokens_needed = tokens_needed_before + tokens_needed_after
            
            # 检查是否有足够的前后数据
            start_index = max(0, current_token_index - tokens_needed_before)
            end_index = min(len(all_tokens), current_token_index + tokens_needed_after)
            
            # 验证数据长度 - 使用计算值替代硬编码
            if end_index - start_index < total_tokens_needed:
                logger.warning(f"Token {lidar_token} 在log {log_name} 中数据长度不足15秒（需要{total_tokens_needed}个tokens，实际可用{end_index - start_index}个），跳过")
                continue
            
            timestamps = log_tokens_dict[log_name]['timestamps'][start_index:end_index]
            # 如果时间戳列表不完整，跳过这个scenario
            if len(timestamps) != end_index - start_index:
                continue
            
            # 检查时间戳是否按顺序递增 - 修复逻辑：发现不连续时跳过scenario
            timestamp_continuous = True
            for i in range(1, len(timestamps)):
                if timestamps[i] <= timestamps[i-1]:
                    logger.warning(f"Token {lidar_token} 在log {log_name} 中时间戳不连续:")
                    logger.warning(f"  位置 {i-1}: token={all_tokens[start_index + i-1]}, timestamp={timestamps[i-1]}")
                    logger.warning(f"  位置 {i}: token={all_tokens[start_index + i]}, timestamp={timestamps[i]}")
                    logger.warning(f"  时间差: {timestamps[i] - timestamps[i-1]} 微秒")
                    timestamp_continuous = False
                    break
            
            # 如果时间戳不连续，跳过这个scenario
            if not timestamp_continuous:
                continue
            
            custom_scenario = NuPlanScenario(
                data_root=data_root,
                log_file_load_path=f"{data_root}/{log_name}.db",
                initial_lidar_token=lidar_token,
                initial_lidar_timestamp=timestamp,
                scenario_type="custom_openscenes_scenario",
                map_root=map_root,
                map_version=map_version,
                map_name=map_name,
                scenario_extraction_info=ScenarioExtractionInfo(
                    scenario_name="custom_openscenes",
                    scenario_duration=15.0,  
                    extraction_offset=-3.0,
                    subsample_ratio=0.5
                ),
                ego_vehicle_parameters=get_pacifica_parameters(),
                sensor_root=sensor_root,
            )

            if not hasattr(custom_scenario, '_lidarpc_tokens'):
                logger.warning(f"Scenario创建失败：缺少_lidarpc_tokens属性")
                continue
            if not custom_scenario._lidarpc_tokens:
                logger.warning(f"Scenario创建失败：lidar tokens为空")
                continue
            expected_tokens = int(15.0 / 0.1)  # 15秒，每0.1秒一个token（subsample后）
            if len(custom_scenario._lidarpc_tokens) < expected_tokens * 0.8:  # 允许20%的误差
                logger.warning(f"Scenario创建失败：token数量不足，期望至少{expected_tokens * 0.8}个，实际{len(custom_scenario._lidarpc_tokens)}个")
                continue
                
            logger.info(f"成功创建opensecnes scenario: log={log_name}, token={lidar_token}, tokens_count={len(custom_scenario._lidarpc_tokens)}")
            custom_scenarios.append(custom_scenario)

    return custom_scenarios

def generate_custom_scenarios_from_tokens(custom_tokens_config, map_root, map_version, data_root, sensor_root):
    custom_scenarios = []
    total_count = len(custom_tokens_config)
    filtered_count = 0
    
    logger.info(f"开始生成custom scenarios，总共 {total_count} 个token")
    
    # 统计信息
    timestamp_stats = {
        'total_checked': 0,
        'timestamp_issues': 0,
        'data_length_issues': 0,
        'other_issues': 0
    }
    
    with open("/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/cache_nuplan/caching/log_tokens_timestep_dict.pkl", "rb") as f:
        log_tokens_dict = pickle.load(f)
    
    for log_name, lidar_token in custom_tokens_config:

        timestamp = get_sensor_data_token_timestamp_from_db(
            f"{data_root}/{log_name}.db", 
            get_lidarpc_sensor_data(), 
            lidar_token
        )
        
        # 检查timestamp是否为None
        if timestamp is None:
            logger.warning(f"Token {lidar_token} 在log {log_name} 中无法获取时间戳，跳过")
            continue
            
        map_name = get_sensor_token_map_name_from_db(
            f"{data_root}/{log_name}.db", 
            get_lidarpc_sensor_data(), 
            lidar_token
        )
        
        # 检查map_name是否为None
        if map_name is None:
            logger.warning(f"Token {lidar_token} 在log {log_name} 中无法获取地图名称，跳过")
            continue
        
        # 验证数据长度是否足够15秒（前3秒+后12秒）
        try:
            # 获取该log文件中的所有lidar tokens
            all_tokens = log_tokens_dict[log_name]['tokens']
            # 找到当前token在列表中的位置
            current_token_index = None
            if lidar_token not in all_tokens:
                logger.warning(f"Token {lidar_token} 在log {log_name} 中未找到，跳过")
                continue
            else:
                current_token_index = all_tokens.index(lidar_token)
            
            # 计算前3秒和后12秒需要的token数量
            tokens_per_second = 20  # 0.05秒间隔（原始数据频率）
            tokens_needed_before = 3 * tokens_per_second  # 前3秒
            tokens_needed_after = 12 * tokens_per_second   # 后12秒
            total_tokens_needed = tokens_needed_before + tokens_needed_after
            
            # 检查是否有足够的前后数据
            start_index = max(0, current_token_index - tokens_needed_before)
            end_index = min(len(all_tokens), current_token_index + tokens_needed_after)
            
            # 验证数据长度 - 使用计算值替代硬编码
            if end_index - start_index < total_tokens_needed:
                continue
            
            # 额外验证：检查时间戳连续性
            try:
                # 验证时间戳的连续性，确保没有大的时间跳跃
                timestamps = log_tokens_dict[log_name]['timestamps'][start_index:end_index]
                # 如果时间戳列表不完整，跳过这个scenario
                if len(timestamps) != end_index - start_index:
                    continue
                
                # 检查时间戳是否按顺序递增 - 修复逻辑：发现不连续时跳过scenario
                timestamp_continuous = True
                for i in range(1, len(timestamps)):
                    if timestamps[i] <= timestamps[i-1]:
                        logger.warning(f"Token {lidar_token} 在log {log_name} 中时间戳不连续:")
                        logger.warning(f"  位置 {i-1}: token={all_tokens[start_index + i-1]}, timestamp={timestamps[i-1]}")
                        logger.warning(f"  位置 {i}: token={all_tokens[start_index + i]}, timestamp={timestamps[i]}")
                        logger.warning(f"  时间差: {timestamps[i] - timestamps[i-1]} 微秒")
                        timestamp_continuous = False
                        break
                
                # 如果时间戳不连续，跳过这个scenario
                if not timestamp_continuous:
                    continue
                        
            except Exception as e:
                logger.warning(f"验证时间戳连续性时出错 {log_name}:{lidar_token}, 错误: {e}，跳过")
                continue
                
        except Exception as e:
            logger.warning(f"验证数据长度时出错 {log_name}:{lidar_token}, 错误: {e}，跳过")
            continue
        
        # 创建自定义scenario
        custom_scenario = NuPlanScenario(
            data_root=data_root,
            log_file_load_path=f"{data_root}/{log_name}.db",
            initial_lidar_token=lidar_token,
            initial_lidar_timestamp=timestamp,
            scenario_type="custom_scenario",
            map_root=map_root,
            map_version=map_version,
            map_name=map_name,
            scenario_extraction_info=ScenarioExtractionInfo(
                scenario_name="custom",
                scenario_duration=15.0,  
                extraction_offset=-3.0,
                subsample_ratio=0.5
            ),
            ego_vehicle_parameters=get_pacifica_parameters(),
            sensor_root=sensor_root,
        )
        
        # 验证scenario创建是否成功
        try:
            # 检查scenario的基本属性
            if not hasattr(custom_scenario, '_lidarpc_tokens'):
                logger.warning(f"Scenario创建失败：缺少_lidarpc_tokens属性")
                continue
                
            # 检查lidar tokens是否为空
            if not custom_scenario._lidarpc_tokens:
                logger.warning(f"Scenario创建失败：lidar tokens为空")
                continue
                
            # 检查scenario长度是否符合预期
            # 原始数据20Hz，subsample_ratio=0.5，所以最终scenario是10Hz
            # 15秒的scenario应该有 15.0 / 0.1 = 150个tokens
            expected_tokens = int(15.0 / 0.1)  # 15秒，每0.1秒一个token（subsample后）
            if len(custom_scenario._lidarpc_tokens) < expected_tokens * 0.8:  # 允许20%的误差
                logger.warning(f"Scenario创建失败：token数量不足，期望至少{expected_tokens * 0.8}个，实际{len(custom_scenario._lidarpc_tokens)}个")
                continue
                
            custom_scenarios.append(custom_scenario)
            
        except Exception as e:
            logger.warning(f"验证scenario时出错 {log_name}:{lidar_token}, 错误: {e}，跳过")
            continue
    
    logger.info(f"Custom scenarios生成完成: 成功 {len(custom_scenarios)} 个，过滤掉 {total_count - len(custom_scenarios)} 个数据不足的")
    return custom_scenarios

def sliding_windows_augmentation(scenarios, ori_type=None):
    """
    通过滑动窗口方式扩增场景数量
    :param scenarios: 原始场景列表
    :return: 扩增后的场景列表
    """
    augmented_scenarios = []
    
    # 滑动窗口参数
    slide_steps = [-80, -60, -40, -20, 20, 40, 60, 80, 100]  
    tokens_per_second = 20  # 原始数据频率
    tokens_needed_before = 3 * tokens_per_second  # 前3秒
    tokens_needed_after = 12 * tokens_per_second   # 后12秒
    total_tokens_needed = tokens_needed_before + tokens_needed_after
    
    logger.info(f"开始滑动窗口扩增，原始场景数量: {len(scenarios)}")
    
    # 加载log tokens字典
    with open("/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/cache_nuplan/caching/log_tokens_timestep_dict.pkl", "rb") as f:
        log_tokens_dict = pickle.load(f)

    for scenario in scenarios:
        # 添加原始场景
        augmented_scenarios.append(scenario)
        
        try:
            # 获取场景信息
            log_name = scenario._log_file_load_path.split('/')[-1].replace('.db', '')
            original_token = scenario._initial_lidar_token
            data_root = scenario._data_root
            map_root = scenario._map_root
            map_version = scenario._map_version
            sensor_root = scenario._sensor_root

            all_tokens = log_tokens_dict[log_name]['tokens']
            all_timestamps = log_tokens_dict[log_name]['timestamps']
            
            # 找到原始token在列表中的位置
            if original_token not in all_tokens:
                logger.warning(f"Token {original_token} 在log {log_name} 中未找到，跳过滑动扩增")
                continue
                
            original_token_index = all_tokens.index(original_token)
            
            # 为每个滑动步长生成新场景
            for slide_step in slide_steps:
                new_token_index = original_token_index + slide_step
                
                # 检查新token索引是否有效
                if new_token_index < 0 or new_token_index >= len(all_tokens):
                    logger.debug(f"滑动步长 {slide_step} 超出范围，跳过")
                    continue
                
                new_token = all_tokens[new_token_index]
                
                # 计算新token为中心的数据范围
                start_index = max(0, new_token_index - tokens_needed_before)
                end_index = min(len(all_tokens), new_token_index + tokens_needed_after)
                
                # 验证数据长度是否足够
                if end_index - start_index < total_tokens_needed:
                    logger.debug(f"滑动步长 {slide_step} 数据长度不足，跳过")
                    continue
                
                # 验证时间戳连续性
                try:
                    timestamps = all_timestamps[start_index:end_index]
                    if len(timestamps) != end_index - start_index:
                        logger.debug(f"滑动步长 {slide_step} 时间戳列表不完整，跳过")
                        continue
                    
                    # 检查时间戳是否按顺序递增
                    timestamp_continuous = True
                    for i in range(1, len(timestamps)):
                        if timestamps[i] <= timestamps[i-1]:
                            logger.debug(f"滑动步长 {slide_step} 时间戳不连续，跳过")
                            timestamp_continuous = False
                            break
                    
                    if not timestamp_continuous:
                        continue
                        
                except Exception as e:
                    logger.debug(f"滑动步长 {slide_step} 验证时间戳时出错: {e}，跳过")
                    continue
                
                # 获取新token的时间戳和地图名称
                try:
                    new_timestamp = get_sensor_data_token_timestamp_from_db(
                        f"{data_root}/{log_name}.db", 
                        get_lidarpc_sensor_data(), 
                        new_token
                    )
                    
                    if new_timestamp is None:
                        logger.debug(f"滑动步长 {slide_step} 无法获取时间戳，跳过")
                        continue
                        
                    new_map_name = get_sensor_token_map_name_from_db(
                        f"{data_root}/{log_name}.db", 
                        get_lidarpc_sensor_data(), 
                        new_token
                    )
                    
                    if new_map_name is None:
                        logger.debug(f"滑动步长 {slide_step} 无法获取地图名称，跳过")
                        continue
                        
                except Exception as e:
                    logger.debug(f"滑动步长 {slide_step} 获取token信息时出错: {e}，跳过")
                    continue
                
                # 创建新的滑动场景
                try:
                    new_scenario = NuPlanScenario(
                        data_root=data_root,
                        log_file_load_path=f"{data_root}/{log_name}.db",
                        initial_lidar_token=new_token,
                        initial_lidar_timestamp=new_timestamp,
                        scenario_type=f"sliding_window_scenarios_{ori_type}",
                        map_root=map_root,
                        map_version=map_version,
                        map_name=new_map_name,
                        scenario_extraction_info=ScenarioExtractionInfo(
                            scenario_name=f"sliding_window_{ori_type}",
                            scenario_duration=15.0,  
                            extraction_offset=-3.0,
                            subsample_ratio=0.5
                        ),
                        ego_vehicle_parameters=get_pacifica_parameters(),
                        sensor_root=sensor_root,
                    )
                    
                    # 验证新场景创建是否成功
                    if not hasattr(new_scenario, '_lidarpc_tokens') or not new_scenario._lidarpc_tokens:
                        logger.debug(f"滑动步长 {slide_step} 场景创建失败，跳过")
                        continue
                    
                    # 检查scenario长度是否符合预期
                    expected_tokens = int(15.0 / 0.1)  # 15秒，每0.1秒一个token（subsample后）
                    if len(new_scenario._lidarpc_tokens) < expected_tokens * 0.8:  # 允许20%的误差
                        logger.debug(f"滑动步长 {slide_step} token数量不足，跳过")
                        continue
                    
                    logger.info(f"成功创建滑动场景: log={log_name}, 原始token={original_token}, 新token={new_token}, 滑动步长={slide_step}, tokens_count={len(new_scenario._lidarpc_tokens)}")
                    augmented_scenarios.append(new_scenario)

                except Exception as e:
                    logger.debug(f"滑动步长 {slide_step} 创建场景时出错: {e}，跳过")
                    continue
                    
        except Exception as e:
            logger.warning(f"处理场景滑动扩增时出错: {e}，跳过该场景")
            continue
    
    logger.info(f"滑动窗口扩增完成: 原始场景 {len(scenarios)} 个，扩增后 {len(augmented_scenarios)} 个，新增 {len(augmented_scenarios) - len(scenarios)} 个")
    return augmented_scenarios

def cache_scenarios(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[CacheResult]:
    """
    Performs the caching of scenario DB files in parallel.
    :param args: A list of dicts containing the following items:
        "scenario": the scenario as built by scenario_builder
        "cfg": the DictConfig to use to process the file.
    :return: A dict with the statistics of the job. Contains the following keys:
        "successes": The number of successfully processed scenarios.
        "failures": The number of scenarios that couldn't be processed.
    """
    # Define a wrapper method to help with memory garbage collection.
    # This way, everything will go out of scope, allowing the python GC to clean up after the function.
    #
    # This is necessary to save memory when running on large datasets.
    def cache_scenarios_internal(args: List[Dict[str, Union[List[AbstractScenario], DictConfig]]]) -> List[CacheResult]:
        node_id = int(os.environ.get("NODE_RANK", 0))
        thread_id = str(uuid.uuid4())
        cfg: DictConfig = args[0]["cfg"]
        if cfg.get('cache_adv',False):
            for arg in args:
                arg['scenario'].adv_info=arg['adv_info']
        scenarios: List[AbstractScenario] = [a["scenario"] for a in args]
        model = build_torch_module_wrapper(cfg.model)
        feature_builders = model.get_list_of_required_feature()
        target_builders = model.get_list_of_computed_target()

        # Now that we have the feature and target builders, we do not need the model any more.
        # Delete it so it gets gc'd and we can save a few system resources.
        del model

        # Create feature preprocessor
        assert cfg.cache.cache_path is not None, f"Cache path cannot be None when caching, got {cfg.cache.cache_path}"
        preprocessor = FeaturePreprocessor(
            cache_path=cfg.cache.cache_path,
            force_feature_computation=cfg.cache.force_feature_computation,
            feature_builders=feature_builders,
            target_builders=target_builders,
        )

        logger.info("Extracted %s scenarios for thread_id=%s, node_id=%s.", str(len(scenarios)), thread_id, node_id)
        num_failures = 0
        num_successes = 0
        all_file_cache_metadata: List[Optional[CacheMetadataEntry]] = []
        for idx, scenario in enumerate(scenarios):
            logger.info(
                "Processing scenario %s / %s in thread_id=%s, node_id=%s",
                idx + 1,
                len(scenarios),
                thread_id,
                node_id,
            )
            
            # 添加scenario信息日志
            try:
                scenario_info = f"log: {scenario._log_file_load_path.split('/')[-1]}, token: {scenario._initial_lidar_token}, type: {scenario.scenario_type}"
                logger.info(f"Processing scenario: {scenario_info}")
            except Exception as e:
                logger.warning(f"无法获取scenario信息: {e}")
            
            try:
                features, targets, file_cache_metadata = preprocessor.compute_features(scenario)
                
                scenario_num_failures = sum(
                    0 if feature.is_valid else 1 for feature in itertools.chain(features.values(), targets.values())
                )
                scenario_num_successes = len(features.values()) + len(targets.values()) - scenario_num_failures
                num_failures += scenario_num_failures
                num_successes += scenario_num_successes
                all_file_cache_metadata += file_cache_metadata
                
                # 记录处理结果
                if scenario_num_failures > 0:
                    logger.warning(f"Scenario处理完成但有失败: {scenario_num_failures}个失败, {scenario_num_successes}个成功")
                else:
                    logger.info(f"Scenario处理成功: {scenario_num_successes}个特征/目标")
                    
            except Exception as e:
                logger.error(f"处理scenario时发生异常: {e}")
                logger.error(f"Scenario信息: log={getattr(scenario, '_log_file_load_path', 'N/A')}, token={getattr(scenario, '_initial_lidar_token', 'N/A')}")
                
                # 添加更详细的错误信息
                try:
                    if hasattr(scenario, '_lidarpc_tokens'):
                        logger.error(f"Scenario lidar tokens数量: {len(scenario._lidarpc_tokens)}")
                    if hasattr(scenario, '_initial_lidar_timestamp'):
                        logger.error(f"Scenario初始时间戳: {scenario._initial_lidar_timestamp}")
                    if hasattr(scenario, 'scenario_type'):
                        logger.error(f"Scenario类型: {scenario.scenario_type}")
                except Exception as debug_e:
                    logger.error(f"获取调试信息时出错: {debug_e}")
                
                num_failures += 1
                continue

        logger.info("Finished processing scenarios for thread_id=%s, node_id=%s", thread_id, node_id)
        return [CacheResult(failures=num_failures, successes=num_successes, cache_metadata=all_file_cache_metadata)]

    result = cache_scenarios_internal(args)

    # Force a garbage collection to clean up any unused resources
    gc.collect()

    return result

def build_scenarios_from_config(
    cfg: DictConfig, scenario_builder: AbstractScenarioBuilder, worker: WorkerPool
) -> List[AbstractScenario]:
    """
    Build scenarios from config file.
    :param cfg: Omegaconf dictionary
    :param scenario_builder: Scenario builder.
    :param worker: Worker to submit tasks which can be executed in parallel
    :return: A list of scenarios
    """
    scenario_filter = build_scenario_filter(cfg.scenario_filter)
    return scenario_builder.get_scenarios(scenario_filter, worker) 


def cache_data(cfg: DictConfig, worker: WorkerPool) -> None:
    """
    Build the lightning datamodule and cache all samples.
    :param cfg: omegaconf dictionary
    :param worker: Worker to submit tasks which can be executed in parallel
    """
    assert cfg.cache.cache_path is not None, f"Cache path cannot be None when caching, got {cfg.cache.cache_path}"
    scenario_builder = build_scenario_builder(cfg)
     
    logger.debug(
        "Building scenarios without distribution, if you're running on a multi-node system, make sure you aren't"
        "accidentally caching each scenario multiple times!"
    )
    
    custom_scenarios = generate_custom_scenarios_from_tokens(
        cfg.custom_scenarios.tokens,
        cfg.scenario_builder.map_root,
        cfg.scenario_builder.map_version,
        cfg.scenario_builder.data_root,
        cfg.scenario_builder.sensor_root
    )
    logger.info(f"Added {len(custom_scenarios)} custom navtrain scenarios")
    
    sliding_windows_augmented_scenarios = sliding_windows_augmentation(custom_scenarios, ori_type="custom")
    logger.info(f"Added {len(sliding_windows_augmented_scenarios)} sliding windows augmented scenarios")

    openscenes_scenarios = get_openscenes_scenarios(
        cfg.custom_scenarios.tokens,
        cfg.scenario_builder.map_root,
        cfg.scenario_builder.map_version,
        cfg.scenario_builder.data_root,
        cfg.scenario_builder.sensor_root
    )
    logger.info(f"Added {len(openscenes_scenarios)} openscenes scenarios")

    sliding_windows_augmented_openscenes_scenarios = sliding_windows_augmentation(openscenes_scenarios, ori_type="openscenes")
    logger.info(f"Added {len(sliding_windows_augmented_openscenes_scenarios)} sliding windows augmented openscenes scenarios")

    nuplan_scenarios = build_scenarios_from_config(cfg, scenario_builder, worker)
    logger.info(f"{len(nuplan_scenarios)} nuplan scenarios have been built.")

    scenarios = sliding_windows_augmented_scenarios + nuplan_scenarios + sliding_windows_augmented_openscenes_scenarios
    
    data_points = [{"scenario": scenario, "cfg": cfg} for scenario in scenarios]

    logger.info("Starting dataset caching of %s files...", str(len(data_points)))

    cache_results = worker_map(worker, cache_scenarios, data_points)

    num_success = sum(result.successes for result in cache_results)
    num_fail = sum(result.failures for result in cache_results)
    num_total = num_success + num_fail
    logger.info("Completed dataset caching! Successed features and targets: %s out of %s", str(num_success), str(num_total))
    cached_metadata = [
        cache_metadata_entry
        for cache_result in cache_results
        for cache_metadata_entry in cache_result.cache_metadata
        if cache_metadata_entry is not None
    ]            
    node_id = int(os.environ.get("NODE_RANK", 0))
    logger.info(f"Node {node_id}: Storing metadata csv file containing cache paths for valid features and targets...")
    save_cache_metadata(cached_metadata, Path(cfg.cache.cache_path), node_id)
    logger.info("Done storing metadata csv file.")