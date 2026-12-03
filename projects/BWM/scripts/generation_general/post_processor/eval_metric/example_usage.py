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
    # Select the scenario to evaluate.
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
    
    # Compute metrics.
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
    Load a scenario from a pickle file and compute metrics for the requested agent.
    
    Args:
        pkl_file_path: Path to the pickle file.
        agent_token: Target agent ID or token. None or 'ego' selects the ego vehicle.
        scenario_id: ID of the scenario to evaluate. None selects the first scenario.
        custom_params: Custom metric parameters.
        
    Returns:
        Dict: Dictionary containing metric results.
    """
    # Load scenario description data.
    scenario_dict = load_scenario_description(pkl_file_path)

    # Select the scenario to evaluate.
    if scenario_id is None:
        scenario_id = list(scenario_dict.keys())[0]
        # print(f"No scenario_id specified, using first scenario: {scenario_id}")
    elif scenario_id not in scenario_dict:
        available_ids = list(scenario_dict.keys())
        raise ValueError(f"Scenario {scenario_id} not found. Available scenarios: {available_ids}")
    
    scenario_description = scenario_dict[scenario_id]
    
    # Get all available agents.
    available_agents = get_available_agents(scenario_description)
    print(f"Available agents in scenario: {available_agents}")
    
    # Convert the data and select the target agent using agent_token.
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
    
    # Compute metrics.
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
    Load a scenario from a pickle file and compute metrics.
    
    Args:
        pkl_file_path: Path to the pickle file.
        scenario_id: ID of the scenario to evaluate. None selects the first scenario.
        custom_params: Custom metric parameters.
        
    Returns:
        Dict: Dictionary containing metric results.
    """
    # Load scenario description data.
    scenario_dict = load_scenario_description(pkl_file_path)


    # Select the scenario to evaluate.
    if scenario_id is None:
        scenario_id = list(scenario_dict.keys())[0]
        # print(f"No scenario_id specified, using first scenario: {scenario_id}")
    elif scenario_id not in scenario_dict:
        available_ids = list(scenario_dict.keys())
        raise ValueError(f"Scenario {scenario_id} not found. Available scenarios: {available_ids}")
    
    scenario_description = scenario_dict[scenario_id]
    
    # Convert the data format.
    print(f"Converting scenario data for: {scenario_id}")
    try:
        ego_trajectory, object_tracks, map_info = convert_scenario_data(scenario_description)
        print(f"Successfully converted scenario data:")
        print(f"  - Ego trajectory: {len(ego_trajectory.positions)} timesteps")
        print(f"  - Object tracks: {len(object_tracks)} objects")
        print(f"  - Map info: {len(map_info.drivable_areas)} drivable areas, {len(map_info.centerlines)} centerlines")
    except Exception as e:
        raise ValueError(f"Failed to convert scenario data: {e}")
    
    # Compute metrics.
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
    # Select the scenario to evaluate.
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
        print(f"❌ Trajectory conversion failed: {e}")
        raise ValueError(f"Failed to convert scenario data: {e}")

    # Check for an agent trajectory with no valid timesteps.
    valid_points_count = np.sum(target_agent.valid_mask)
    total_points = len(target_agent.valid_mask)
    
    if valid_points_count == 0:
        print(f"❌ Warning: Agent {agent_token} has no valid trajectory points")
        # Return the default failure result.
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
        # Also return a low score when there are too few trajectory points.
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
        # Compute metrics for the valid trajectory.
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
    Compute metrics for multiple scenarios in a batch.
    
    Args:
        pkl_file_path: Path to the pickle file.
        custom_params: Custom metric parameters.
        
    Returns:
        Dict: Metric results for all scenarios.
    """
    # Load all scenarios.
    scenario_dict = load_scenario_description(pkl_file_path)
    
    print(f"Batch processing {len(scenario_dict)} scenarios...")
    
    # Convert the data in a batch.
    converted_data = convert_multi_scenario_data(scenario_dict)
    print(f"Successfully converted {len(converted_data)} scenarios")
    
    # Compute metrics in a batch.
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
    """Print metric results (backward-compatible interface)."""
    scenario_id = results['scenario_id']
    metrics = results['results']
    info = results['scenario_info']
    
    print(f"\n=== Scenario metric results: {scenario_id} ===")
    print(f"Scenario information:")
    print(f"  - Ego trajectory timesteps: {info.get('ego_timesteps', info.get('agent_timesteps', 'N/A'))}")
    print(f"  - Other objects: {info.get('num_objects', info.get('num_other_objects', 'N/A'))}")
    print(f"  - Drivable areas: {info['num_drivable_areas']}")
    print(f"  - Centerlines: {info['num_centerlines']}")
    
    nc_score, nc_details = metrics['NC']
    dac_score, dac_details = metrics['DAC']
    
    print(f"\nNC metric results:")
    print(f"  - NC score: {nc_score:.4f}")
    print(f"  - Has collision: {nc_details['has_collision']}")
    if nc_details['has_collision']:
        print(f"  - Collision time: {nc_details['collision_time']}")
        print(f"  - Collided object ID: {nc_details['collided_object_id']}")
        print(f"  - Collision type: {nc_details['collision_type']}")
        print(f"  - Total collisions: {len(nc_details['collision_info'])}")

    print(f"\nDAC metric results:")
    print(f"  - DAC score: {dac_score:.4f}")
    print(f"  - Is compliant: {dac_details['is_compliant']}")
    print(f"  - Violation count: {dac_details['total_violation_time']}")
    if not dac_details['is_compliant']:
        print(f"  - Violation timesteps: {dac_details.get('violation_times', 'N/A')}")


def print_agent_metrics_results(results: Dict[str, Any]):
    """Print metric results for the requested agent."""
    scenario_id = results['scenario_id']
    agent_id = results['target_agent_id']
    agent_type = results['target_agent_type']
    metrics = results['results']
    info = results['scenario_info']
    use_segmented = results.get('use_segmented', False)
    
    print(f"\n=== Agent metric results: {scenario_id} ===")
    print(f"Target agent information:")
    print(f"  - Agent ID: {agent_id}")
    print(f"  - Agent type: {agent_type}")
    print(f"  - Trajectory timesteps: {info['agent_timesteps']}")
    print(f"  - Valid timesteps: {info['valid_timesteps']}")
    print(f"  - Validity ratio: {info['valid_ratio']:.3f}")
    print(f"  - Other objects: {info['num_other_objects']}")
    print(f"  - Drivable areas: {info['num_drivable_areas']}")
    print(f"  - Centerlines: {info['num_centerlines']}")
    print(f"  - Available agents: {info['available_agents']}")
    print(f"  - Calculation method: {'segmented' if use_segmented else 'global'}")
    
    nc_score, nc_details = metrics['NC']
    dac_score, dac_details = metrics['DAC']
    
    print(f"\nNC metric results (Agent {agent_id}):")
    print(f"  - NC score: {nc_score:.4f}")
    print(f"  - Has collision: {nc_details['has_collision']}")
    
    # Display segment information when available.
    if use_segmented and 'segments_info' in nc_details:
        segments_info = nc_details['segments_info']
        total_segments = nc_details.get('total_segments', len(segments_info))
        print(f"  - Contiguous valid segments: {total_segments}")
        for segment in segments_info:
            print(f"    Segment {segment['segment_idx']}: timesteps {segment['start_idx']}-{segment['end_idx']} "
                  f"(length {segment['length']}, NC={segment['nc_score']:.3f}, "
                  f"collision: {'yes' if segment['has_collision'] else 'no'})")
    
    if nc_details['has_collision']:
        print(f"  - Collision time: {nc_details['collision_time']}")
        print(f"  - Collided object ID: {nc_details['collided_object_id']}")
        print(f"  - Collision type: {nc_details['collision_type']}")
        print(f"  - Total collisions: {len(nc_details['collision_info'])}")
        # Display details of all collisions.
        for i, collision in enumerate(nc_details['collision_info']):
            segment_info = f" (segment {collision['segment_idx']})" if 'segment_idx' in collision else ""
            print(f"    Collision {i+1}: time {collision['time']}{segment_info}, "
                  f"with object {collision['object_id']} ({collision['object_type']})")
    
    print(f"\nDAC metric results (Agent {agent_id}):")
    print(f"  - DAC score: {dac_score:.4f}")
    print(f"  - Is compliant: {dac_details['is_compliant']}")
    print(f"  - Violation count: {dac_details['total_violation_time']}")
    
    # Display segment information when available.
    if use_segmented and 'segments_info' in dac_details:
        segments_info = dac_details['segments_info']
        total_segments = dac_details.get('total_segments', len(segments_info))
        print(f"  - Contiguous valid segments: {total_segments}")
        for segment in segments_info:
            print(f"    Segment {segment['segment_idx']}: timesteps {segment['start_idx']}-{segment['end_idx']} "
                  f"(length {segment['length']}, DAC={segment['dac_score']:.3f}, "
                  f"compliant: {'yes' if segment['is_compliant'] else 'no'})")
    
    if not dac_details['is_compliant']:
        print(f"  - Violation timesteps: {dac_details.get('violation_times', 'N/A')}")
        if len(dac_details.get('violation_times', [])) > 0:
            print(f"  - First violation timesteps: {dac_details['violation_times'][:5]}")  # Show only the first five.
