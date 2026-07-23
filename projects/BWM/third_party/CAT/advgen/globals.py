from typing import Optional

from advgen.structs import *

interactive_single_traj_waymo_pred: Optional[WaymoPred] = None

autoreg_1_waymo_pred: Optional[WaymoPred] = None

huawei_use_nms_waymo_pred: Optional[WaymoPred] = None

interactive_relations = None

sun_1_pred_relations = {}

relation_pred = None

influencer_pred = None

direct_relation = None

all_relevant_agent_ids = None

waymo_autoreg_pred = WaymoAutoregPred()

temp = {}