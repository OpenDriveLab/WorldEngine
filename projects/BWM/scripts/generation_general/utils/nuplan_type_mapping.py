"""
Category mapping from nuplan track objects to world engine.
"""


import logging

from utils.type import WorldEngineObjectType

from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
NuPlanEgoType = TrackedObjectType.EGO


def get_traffic_obj_type(nuplan_type):
    if nuplan_type == TrackedObjectType.VEHICLE:
        return "VEHICLE"
    elif nuplan_type == TrackedObjectType.TRAFFIC_CONE:
        return "TRAFFIC_CONE"
    elif nuplan_type == TrackedObjectType.PEDESTRIAN:
        return "PEDESTRIAN"
    elif nuplan_type == TrackedObjectType.BICYCLE:
        return "CYCLIST"
    elif nuplan_type == TrackedObjectType.BARRIER:
        return "TRAFFIC_BARRIER"
    elif nuplan_type == TrackedObjectType.EGO:
        raise ValueError("Ego should not be in detected resukts")
    else:
        return None


def set_light_status(status):
    if status == TrafficLightStatusType.GREEN:
        return "TRAFFIC_LIGHT_GREEN"
    elif status == TrafficLightStatusType.RED:
        return "TRAFFIC_LIGHT_RED"
    elif status == TrafficLightStatusType.YELLOW:
        return "TRAFFIC_LIGHT_YELLOW"
    elif status == TrafficLightStatusType.UNKNOWN:
        return "TRAFFIC_LIGHT_UNKNOWN"