import os
import pickle
import numpy as np
from typing import Dict, Any, Optional, Union
from shapely.geometry import Polygon, LineString
try:
    from post_processor.eval_metric.standalone_metrics import (
        EgoTrajectory, 
        ObjectTrack, 
        MapInfo, 
        AgentTrajectory,
        calculate_metrics_from_scenario,
        calculate_metrics_for_agent,
        find_agent_by_token,
        StandaloneMetricsCalculator
    )
    from post_processor.eval_metric.description_converter import (
        convert_scenario_data, 
        convert_multi_scenario_data,
        convert_scenario_data_with_agent_token,
        get_available_agents
    )
except ImportError:
    from standalone_metrics import (
        EgoTrajectory, 
        ObjectTrack, 
        MapInfo, 
        AgentTrajectory,
        calculate_metrics_from_scenario,
        calculate_metrics_for_agent,
        find_agent_by_token,
        StandaloneMetricsCalculator
    )
    from description_converter import (
        convert_scenario_data, 
        convert_multi_scenario_data,
        convert_scenario_data_with_agent_token,
        get_available_agents
    )

def calculate_metrics_from_scenario_description(scenario_dict: dict, 
                              scenario_id: Optional[str] = None,
                              custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # 选择要计算的scenario
    if scenario_id is None:
        scenario_id = list(scenario_dict.keys())[0]
    elif scenario_id not in scenario_dict:
        available_ids = list(scenario_dict.keys())
        raise ValueError(f"Scenario {scenario_id} not found. Available scenarios: {available_ids}")
    
    scenario_description = scenario_dict[scenario_id]
    
    try:
        ego_trajectory, object_tracks, map_info = convert_scenario_data(scenario_description)
    except Exception as e:
        raise ValueError(f"Failed to convert scenario data: {e}")
    
    # 计算指标
    if custom_params:
        calculator = StandaloneMetricsCalculator(**custom_params)
        nc_score, nc_details = calculator.calculate_nc_metric(ego_trajectory, object_tracks)
        dac_score, dac_details = calculator.calculate_dac_metric(ego_trajectory, map_info)
        results = {
            'NC': (nc_score, nc_details),
            'DAC': (dac_score, dac_details)
        }
    else:
        results = calculate_metrics_from_scenario(
            ego_trajectory=ego_trajectory,
            object_tracks=object_tracks,
            map_info=map_info
        )
    
    return {
        'scenario_id': scenario_id,
        'results': results,
        'scenario_info': {
            'ego_timesteps': len(ego_trajectory.positions),
            'num_objects': len(object_tracks),
            'num_drivable_areas': len(map_info.drivable_areas),
            'num_centerlines': len(map_info.centerlines)
        }
    }

def load_scenario_description(pkl_file_path: str) -> Dict[str, Any]:
    if not os.path.exists(pkl_file_path):
        raise FileNotFoundError(f"Pickle file not found: {pkl_file_path}")
    
    with open(pkl_file_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"Successfully loaded scenario data from: {pkl_file_path}")
    
    return data

def calculate_metrics_for_agent_from_pkl(pkl_file_path: str, 
                                        agent_token: Union[int, str] = None,
                                        scenario_id: Optional[str] = None,
                                        custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    从pickle文件加载scenario并为指定agent计算指标
    
    Args:
        pkl_file_path: pickle文件路径
        agent_token: 目标agent的ID或token，None/'ego'表示ego车辆
        scenario_id: 指定计算特定scenario的ID，如果为None则计算第一个
        custom_params: 自定义计算参数
        
    Returns:
        Dict: 包含指标计算结果的字典
    """
    # 加载scenario description数据
    scenario_dict = load_scenario_description(pkl_file_path)

    # 选择要计算的scenario
    if scenario_id is None:
        scenario_id = list(scenario_dict.keys())[0]
        # print(f"No scenario_id specified, using first scenario: {scenario_id}")
    elif scenario_id not in scenario_dict:
        available_ids = list(scenario_dict.keys())
        raise ValueError(f"Scenario {scenario_id} not found. Available scenarios: {available_ids}")
    
    scenario_description = scenario_dict[scenario_id]
    
    # 获取所有可用的agents
    available_agents = get_available_agents(scenario_description)
    print(f"Available agents in scenario: {available_agents}")
    
    # 转换数据格式，根据agent_token指定目标agent
    print(f"Converting scenario data for agent: {agent_token}")
    try:
        target_agent, other_tracks, map_info = convert_scenario_data_with_agent_token(
            scenario_description, agent_token)
        print(f"Successfully converted scenario data:")
        print(f"  - Target agent ({target_agent.agent_id}): {len(target_agent.positions)} timesteps")
        print(f"  - Other tracks: {len(other_tracks)} objects")
        print(f"  - Map info: {len(map_info.drivable_areas)} drivable areas, {len(map_info.centerlines)} centerlines")
    except Exception as e:
        raise ValueError(f"Failed to convert scenario data: {e}")
    
    # 计算指标
    print(f"Calculating metrics for agent {target_agent.agent_id}...")
    if custom_params:
        calculator = StandaloneMetricsCalculator(**custom_params)
        nc_score, nc_details = calculator.calculate_nc_metric_for_agent(target_agent, other_tracks)
        dac_score, dac_details = calculator.calculate_dac_metric_for_agent(target_agent, map_info)
        results = {
            'NC': (nc_score, nc_details),
            'DAC': (dac_score, dac_details)
        }
    else:
        results = calculate_metrics_for_agent(
            target_agent=target_agent,
            other_tracks=other_tracks,
            map_info=map_info
        )
    
    return {
        'scenario_id': scenario_id,
        'target_agent_id': target_agent.agent_id,
        'target_agent_type': target_agent.agent_type,
        'results': results,
        'scenario_info': {
            'agent_timesteps': len(target_agent.positions),
            'num_other_objects': len(other_tracks),
            'num_drivable_areas': len(map_info.drivable_areas),
            'num_centerlines': len(map_info.centerlines),
            'available_agents': available_agents
        }
    }


def calculate_metrics_from_pkl(pkl_file_path: str, 
                              scenario_id: Optional[str] = None,
                              custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    从pickle文件加载scenario并计算指标
    
    Args:
        pkl_file_path: pickle文件路径
        scenario_id: 指定计算特定scenario的ID，如果为None则计算第一个
        custom_params: 自定义计算参数
        
    Returns:
        Dict: 包含指标计算结果的字典
    """
    # 加载scenario description数据
    scenario_dict = load_scenario_description(pkl_file_path)


    # 选择要计算的scenario
    if scenario_id is None:
        scenario_id = list(scenario_dict.keys())[0]
        # print(f"No scenario_id specified, using first scenario: {scenario_id}")
    elif scenario_id not in scenario_dict:
        available_ids = list(scenario_dict.keys())
        raise ValueError(f"Scenario {scenario_id} not found. Available scenarios: {available_ids}")
    
    scenario_description = scenario_dict[scenario_id]
    
    # 转换数据格式
    print(f"Converting scenario data for: {scenario_id}")
    try:
        ego_trajectory, object_tracks, map_info = convert_scenario_data(scenario_description)
        print(f"Successfully converted scenario data:")
        print(f"  - Ego trajectory: {len(ego_trajectory.positions)} timesteps")
        print(f"  - Object tracks: {len(object_tracks)} objects")
        print(f"  - Map info: {len(map_info.drivable_areas)} drivable areas, {len(map_info.centerlines)} centerlines")
    except Exception as e:
        raise ValueError(f"Failed to convert scenario data: {e}")
    
    # 计算指标
    print("Calculating metrics...")
    if custom_params:
        calculator = StandaloneMetricsCalculator(**custom_params)
        nc_score, nc_details = calculator.calculate_nc_metric(ego_trajectory, object_tracks)
        dac_score, dac_details = calculator.calculate_dac_metric(ego_trajectory, map_info)
        results = {
            'NC': (nc_score, nc_details),
            'DAC': (dac_score, dac_details)
        }
    else:
        results = calculate_metrics_from_scenario(
            ego_trajectory=ego_trajectory,
            object_tracks=object_tracks,
            map_info=map_info
        )
    
    return {
        'scenario_id': scenario_id,
        'results': results,
        'scenario_info': {
            'ego_timesteps': len(ego_trajectory.positions),
            'num_objects': len(object_tracks),
            'num_drivable_areas': len(map_info.drivable_areas),
            'num_centerlines': len(map_info.centerlines)
        }
    }


def calculate_metrics_for_agent_from_sd(scenario_dict: dict, 
                                        agent_token: Union[int, str] = None,
                                        scenario_id: Optional[str] = None,
                                        use_segmented: bool = True,
                                        custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # 选择要计算的scenario
    if scenario_id is None:
        scenario_id = list(scenario_dict.keys())[0]
        # print(f"No scenario_id specified, using first scenario: {scenario_id}")
    elif scenario_id not in scenario_dict:
        available_ids = list(scenario_dict.keys())
        raise ValueError(f"Scenario {scenario_id} not found. Available scenarios: {available_ids}")
    
    scenario_description = scenario_dict[scenario_id]
    
    available_agents = get_available_agents(scenario_description)

    try:
        target_agent, other_tracks, map_info = convert_scenario_data_with_agent_token(
            scenario_description, agent_token)
        
    except Exception as e:
        print(f"❌ 轨迹转换失败: {e}")
        raise ValueError(f"Failed to convert scenario data: {e}")

    # 添加对完全无效agent轨迹的检查
    valid_points_count = np.sum(target_agent.valid_mask)
    total_points = len(target_agent.valid_mask)
    
    if valid_points_count == 0:
        print(f"❌ Warning: Agent {agent_token} has no valid trajectory points")
        # 返回默认的失败结果
        results = {
            'NC': (0.0, {
                'has_collision': False,
                'collision_time': None,
                'collision_type': 'no_collision',
                'collided_object_id': None,
                'collision_info': [],
                'target_agent_id': target_agent.agent_id,
                'error': 'no_valid_trajectory_points'
            }),
            'DAC': (0.0, {
                'is_compliant': False,
                'violation_times': [],
                'violation_positions': [],
                'total_violation_time': 0.0,
                'target_agent_id': target_agent.agent_id,
                'error': 'no_valid_trajectory_points'
            })
        }
    elif valid_points_count < 3:
        print(f"⚠️  Warning: Agent {agent_token} has only {valid_points_count} valid points (less than 3)")
        # 对于轨迹点太少的情况，也返回低分
        results = {
            'NC': (0.1, {
                'has_collision': False,
                'collision_time': None,
                'collision_type': 'no_collision',
                'collided_object_id': None,
                'collision_info': [],
                'target_agent_id': target_agent.agent_id,
                'warning': 'insufficient_valid_trajectory_points'
            }),
            'DAC': (0.1, {
                'is_compliant': False,
                'violation_times': [],
                'violation_positions': [],
                'total_violation_time': 0.0,
                'target_agent_id': target_agent.agent_id,
                'warning': 'insufficient_valid_trajectory_points'
            })
        }
    else:
        # 正常计算metrics
        results = calculate_metrics_for_agent(
            target_agent=target_agent,
            other_tracks=other_tracks,
            map_info=map_info,
            use_segmented=use_segmented
        )
    
    return {
        'scenario_id': scenario_id,
        'target_agent_id': target_agent.agent_id,
        'target_agent_type': target_agent.agent_type,
        'results': results,
        'use_segmented': use_segmented,
        'scenario_info': {
            'agent_timesteps': len(target_agent.positions),
            'valid_timesteps': valid_points_count,
            'valid_ratio': valid_points_count / total_points if total_points > 0 else 0.0,
            'num_other_objects': len(other_tracks),
            'num_drivable_areas': len(map_info.drivable_areas),
            'num_centerlines': len(map_info.centerlines),
            'available_agents': available_agents
        }
    }

def batch_calculate_metrics(pkl_file_path: str, 
                           custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """
    批量计算多个scenario的指标
    
    Args:
        pkl_file_path: pickle文件路径
        custom_params: 自定义计算参数
        
    Returns:
        Dict: 所有scenario的指标结果
    """
    # 加载所有scenario
    scenario_dict = load_scenario_description(pkl_file_path)
    
    print(f"Batch processing {len(scenario_dict)} scenarios...")
    
    # 批量转换数据
    converted_data = convert_multi_scenario_data(scenario_dict)
    print(f"Successfully converted {len(converted_data)} scenarios")
    
    # 批量计算指标
    all_results = {}
    
    for scenario_id, (ego_trajectory, object_tracks, map_info) in converted_data.items():
        print(f"Calculating metrics for scenario: {scenario_id}")
        
        try:
            if custom_params:
                calculator = StandaloneMetricsCalculator(**custom_params)
                nc_score, nc_details = calculator.calculate_nc_metric(ego_trajectory, object_tracks)
                dac_score, dac_details = calculator.calculate_dac_metric(ego_trajectory, map_info)
                results = {
                    'NC': (nc_score, nc_details),
                    'DAC': (dac_score, dac_details)
                }
            else:
                results = calculate_metrics_from_scenario(
                    ego_trajectory=ego_trajectory,
                    object_tracks=object_tracks,
                    map_info=map_info
                )
            
            all_results[scenario_id] = {
                'results': results,
                'scenario_info': {
                    'ego_timesteps': len(ego_trajectory.positions),
                    'num_objects': len(object_tracks),
                    'num_drivable_areas': len(map_info.drivable_areas),
                    'num_centerlines': len(map_info.centerlines)
                }
            }
            
        except Exception as e:
            print(f"Failed to calculate metrics for scenario {scenario_id}: {e}")
            continue
    
    return all_results


def print_metrics_results(results: Dict[str, Any]):
    """打印指标结果 (向后兼容)"""
    scenario_id = results['scenario_id']
    metrics = results['results']
    info = results['scenario_info']
    
    print(f"\n=== 场景指标结果: {scenario_id} ===")
    print(f"场景信息:")
    print(f"  - Ego轨迹时间步数: {info.get('ego_timesteps', info.get('agent_timesteps', 'N/A'))}")
    print(f"  - 其他对象数量: {info.get('num_objects', info.get('num_other_objects', 'N/A'))}")
    print(f"  - 可驾驶区域数量: {info['num_drivable_areas']}")
    print(f"  - 中心线数量: {info['num_centerlines']}")
    
    nc_score, nc_details = metrics['NC']
    dac_score, dac_details = metrics['DAC']
    
    print(f"\nNC指标结果:")
    print(f"  - NC评分: {nc_score:.4f}")
    print(f"  - 是否有碰撞: {nc_details['has_collision']}")
    if nc_details['has_collision']:
        print(f"  - 碰撞时间: {nc_details['collision_time']}")
        print(f"  - 碰撞对象ID: {nc_details['collided_object_id']}")
        print(f"  - 碰撞类型: {nc_details['collision_type']}")
        print(f"  - 总碰撞次数: {len(nc_details['collision_info'])}")
    
    print(f"\nDAC指标结果:")
    print(f"  - DAC评分: {dac_score:.4f}")
    print(f"  - 是否合规: {dac_details['is_compliant']}")
    print(f"  - 违规次数: {dac_details['total_violation_time']}")
    if not dac_details['is_compliant']:
        print(f"  - 违规时间点: {dac_details.get('violation_times', 'N/A')}")


def print_agent_metrics_results(results: Dict[str, Any]):
    """打印指定agent的指标结果"""
    scenario_id = results['scenario_id']
    agent_id = results['target_agent_id']
    agent_type = results['target_agent_type']
    metrics = results['results']
    info = results['scenario_info']
    use_segmented = results.get('use_segmented', False)
    
    print(f"\n=== Agent指标结果: {scenario_id} ===")
    print(f"目标Agent信息:")
    print(f"  - Agent ID: {agent_id}")
    print(f"  - Agent类型: {agent_type}")
    print(f"  - 轨迹时间步数: {info['agent_timesteps']}")
    print(f"  - 有效时间步数: {info['valid_timesteps']}")
    print(f"  - 有效性比例: {info['valid_ratio']:.3f}")
    print(f"  - 其他对象数量: {info['num_other_objects']}")
    print(f"  - 可驾驶区域数量: {info['num_drivable_areas']}")
    print(f"  - 中心线数量: {info['num_centerlines']}")
    print(f"  - 场景中可用agents: {info['available_agents']}")
    print(f"  - 计算方式: {'分段计算' if use_segmented else '全局计算'}")
    
    nc_score, nc_details = metrics['NC']
    dac_score, dac_details = metrics['DAC']
    
    print(f"\nNC指标结果 (Agent {agent_id}):")
    print(f"  - NC评分: {nc_score:.4f}")
    print(f"  - 是否有碰撞: {nc_details['has_collision']}")
    
    # 显示分段信息（如果可用）
    if use_segmented and 'segments_info' in nc_details:
        segments_info = nc_details['segments_info']
        total_segments = nc_details.get('total_segments', len(segments_info))
        print(f"  - 连续有效段数: {total_segments}")
        for segment in segments_info:
            print(f"    段{segment['segment_idx']}: 时间步{segment['start_idx']}-{segment['end_idx']} "
                  f"(长度{segment['length']}, NC={segment['nc_score']:.3f}, "
                  f"碰撞{'是' if segment['has_collision'] else '否'})")
    
    if nc_details['has_collision']:
        print(f"  - 碰撞时间: {nc_details['collision_time']}")
        print(f"  - 碰撞对象ID: {nc_details['collided_object_id']}")
        print(f"  - 碰撞类型: {nc_details['collision_type']}")
        print(f"  - 总碰撞次数: {len(nc_details['collision_info'])}")
        # 显示所有碰撞详情
        for i, collision in enumerate(nc_details['collision_info']):
            segment_info = f" (段{collision['segment_idx']})" if 'segment_idx' in collision else ""
            print(f"    碰撞{i+1}: 时间{collision['time']}{segment_info}, "
                  f"与对象{collision['object_id']}({collision['object_type']})")
    
    print(f"\nDAC指标结果 (Agent {agent_id}):")
    print(f"  - DAC评分: {dac_score:.4f}")
    print(f"  - 是否合规: {dac_details['is_compliant']}")
    print(f"  - 违规次数: {dac_details['total_violation_time']}")
    
    # 显示分段信息（如果可用）
    if use_segmented and 'segments_info' in dac_details:
        segments_info = dac_details['segments_info']
        total_segments = dac_details.get('total_segments', len(segments_info))
        print(f"  - 连续有效段数: {total_segments}")
        for segment in segments_info:
            print(f"    段{segment['segment_idx']}: 时间步{segment['start_idx']}-{segment['end_idx']} "
                  f"(长度{segment['length']}, DAC={segment['dac_score']:.3f}, "
                  f"合规{'是' if segment['is_compliant'] else '否'})")
    
    if not dac_details['is_compliant']:
        print(f"  - 违规时间点: {dac_details.get('violation_times', 'N/A')}")
        if len(dac_details.get('violation_times', [])) > 0:
            print(f"  - 前几个违规时间: {dac_details['violation_times'][:5]}")  # 只显示前5个



def main():
    pkl_file_path = "/cpfs01/shared/opendrivelab/sii/luyuhang/SceneGen/scripts/generation_general/output/2021.05.25.14.16.10_veh-35_01100_01664-4a919f7ea2f65200-intent_attack_we.pkl"
    scenario_id = None
    
    print("=== 示例1: 传统方式计算ego vehicle指标 ===")
    results = calculate_metrics_from_pkl(pkl_file_path, scenario_id)
    print_metrics_results(results)
    
    print("\n" + "="*60)
    print("=== 示例2: 使用agent token为ego计算指标 ===")
    agent_results = calculate_metrics_for_agent_from_pkl(pkl_file_path, agent_token='ego', scenario_id=scenario_id)
    print_agent_metrics_results(agent_results)
    
    print("\n" + "="*60)
    print("=== 示例3: 为其他agent计算指标 ===")
    # 首先获取可用的agents
    scenario_dict = load_scenario_description(pkl_file_path)
    if scenario_id is None:
        scenario_id = list(scenario_dict.keys())[0]
    
    available_agents = get_available_agents(scenario_dict[scenario_id])
    print(f"场景中可用的agents: {available_agents}")
    
    # 选择第一个非ego的agent进行测试
    other_agents = [agent_id for agent_id in available_agents.keys() if agent_id != 'ego']
    if other_agents:
        test_agent = other_agents[0]
        print(f"\n测试agent: {test_agent} (类型: {available_agents[test_agent]})")
        
        try:
            other_agent_results = calculate_metrics_for_agent_from_pkl(
                pkl_file_path, 
                agent_token=test_agent, 
                scenario_id=scenario_id
            )
            print_agent_metrics_results(other_agent_results)
        except Exception as e:
            print(f"计算agent {test_agent}的指标时出错: {e}")
    else:
        print("该场景中没有其他agents可供測試")

    # print("\n" + "="*60)
    # print("=== 示例4: 使用自定义参数计算指标 ===")
    # custom_params = {
    #     'stopped_speed_threshold': 0.1,
    #     'agent_types': ['vehicle', 'truck', 'bus']
    # }
    
    # custom_results = calculate_metrics_for_agent_from_pkl(
    #     pkl_file_path, 
    #     agent_token='ego',
    #     scenario_id=scenario_id, 
    #     custom_params=custom_params
    # )
    # print("使用自定义参数的结果:")
    # print(f"  - NC评分: {custom_results['results']['NC'][0]:.4f}")
    # print(f"  - DAC评分: {custom_results['results']['DAC'][0]:.4f}")

    # 批量计算 (注释掉以避免输出过多)
    # print("\n" + "="*60)
    # print("=== 批量计算 ===")
    # batch_results = batch_calculate_metrics(pkl_file_path)
    # print(f"成功计算了 {len(batch_results)} 个scenario的指标:")
    # for scenario_id, result in batch_results.items():
    #     nc_score = result['results']['NC'][0]
    #     dac_score = result['results']['DAC'][0]
    #     print(f"  - {scenario_id}: NC={nc_score:.4f}, DAC={dac_score:.4f}")

if __name__ == "__main__":
    main() 