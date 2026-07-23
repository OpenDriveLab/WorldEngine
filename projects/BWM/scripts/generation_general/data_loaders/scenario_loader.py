"""
Scenario-based data loading functionality.
"""
import sys
from typing import List
from omegaconf import DictConfig
from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder
from nuplan.planning.script.builders.scenario_filter_builder import build_scenario_filter
from nuplan.planning.scenario_builder.abstract_scenario_builder import AbstractScenarioBuilder
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder

from nuplan_extent.planning.training.preprocessing.feature_builders.horizon_vector_feature_builder_v2 import (
    HorizonVectorFeatureBuilderV2,
)

from processors.feature_processor import compute_features
from processors.data_converter import SceneTensorWrapper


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


def get_features_from_scenario(builder: AbstractFeatureBuilder, scenario: AbstractScenario) -> SceneTensorWrapper:   
    """
    Extract features from a nuPlan scenario.
    
    Args:
        builder: Feature builder
        scenario: AbstractScenario object
        
    Returns:
        SceneTensorWrapper containing the extracted features
    """
    vector_data = HorizonVectorFeatureBuilderV2.get_features_from_scenario(builder, scenario, iteration=0)
    return compute_features(builder, vector_data) 