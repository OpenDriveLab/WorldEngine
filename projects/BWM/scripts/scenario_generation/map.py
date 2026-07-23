import os 
import numpy as np
import pickle as pkl
from tqdm import tqdm
from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan.database.nuplan_db.nuplan_scenario_queries import get_images_from_lidar_tokens
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import CameraChannel

from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.utils import get_row_with_value
from enum import IntEnum
from multiprocessing import Pool, Manager

# 意图
class Intention(IntEnum):

    LANE_FOLLOW = 0
    LEFT_TURN = 1
    RIGHT_TURN = 2
    
    LEFT_LANE_CHANGE = 3
    RIGHT_LANE_CHANGE = 4

    LEFT_BRANCH = 5
    RIGHT_BRANCH = 6
    U_TURN = 7

    CONFUSED = 8

    # PARKING = 8
    # STOPING = 9
    # STARTING = 10

# Map数据集
NUPLAN_MAP_VERSION = "nuplan-maps-v1.0"
NUPLAN_MAPS_ROOT = f"/cpfs01/user/zhouyunsong/zhouys/Datasets/nuPlan/nuplan/maps"

# Sensor数据集
NUPLAN_DATA_ROOT = "/cpfs01/user/zhouyunsong/zhouys/Datasets/nuPlan/nuplan/nuplan-v1.1"
NUPLAN_DB_PATH = f"{NUPLAN_DATA_ROOT}/splits/trainval"# trainval数据集
# NUPLAN_SENSOR_ROOT = f"{NUPLAN_DATA_ROOT}/splits/trainval_sensor"# 包含sensor的数据集
NUPLAN_MINI_ROOT = f"{NUPLAN_DATA_ROOT}/splits/mini"
NUPLAN_SENSOR_ROOT = NUPLAN_DB_PATH
# 得到路径下所有文件的地址
SAVE_PATH = "/cpfs01/user/zhouyunsong/zhouys/Datasets/hdd/zhouyunsong/nuplan/map-info"


import os
def get_all_files(root):
    all_files = []
    for root, dirs, files in os.walk(root):
        for file in files:
            all_files.append(os.path.join(root, file))
    return all_files

# # 指定文件夹下的db文件
# db_filepathes = get_all_files(NUPLAN_SENSOR_ROOT)# 对应navsim和openscene

# # 记录下包含sensor的数据集的db文件名
# db_sensor_filepathes= get_all_files(NUPLAN_SENSOR_ROOT)
# db_sensor_logfiles = [os.path.splitext(os.path.basename(file))[0] for file in db_sensor_filepathes] #1310个

# load NuPlanDB

## 选择一个城市

CITY = "us-nv-las-vegas-strip"
CITY = "us-ma-boston"
CITY = "sg-one-north"
CITY = "us-pa-pittsburgh-hazelwood"

# ## 方法1 遍历所有db文件，选出城市
# log_dbs = []
# print("1. start loading NuPlanDB")

# for path in tqdm(db_filepathes):
#     try:
#         log_db = NuPlanDB(NUPLAN_DATA_ROOT, path, None, verbose=True)
#         log_dbs.append(log_db)

#         with open(f"{SAVE_PATH}/map_2_log_dbs2/{log_db.map_name}.txt", 'a') as file:
#             file.write(f"{path}\n")
#     except Exception as e:
#         print(path)

# log_dbs_city = [log_db for log_db in log_dbs if log_db.map_name == CITY]


## 方法2 加载预先计算好的城市文件
print("1. start loading NuPlanDB")

# def load_nuplan_db(line):
#     try:
#         logdb = NuPlanDB(NUPLAN_DATA_ROOT, line, None, verbose=True)
#         return [logdb.map_name, logdb, line]
#     except Exception as e:
#         print(line)
#         return []

def load_nuplan_db(line):
    
    logdb = NuPlanDB(NUPLAN_DATA_ROOT, line.strip(), None, verbose=True)
    return logdb


# with open(f"./map_2_log_dbs/{CITY}.txt", 'r') as file:
#     log_dbs_city = [NuPlanDB(NUPLAN_DATA_ROOT, line.strip(), None, verbose=True) for line in tqdm(file)]

# with open(f"{SAVE_PATH}/map_2_log_dbs/{CITY}.txt", 'r') as file:
#     lines = file.readlines()
# lines = db_filepathes

# with Pool() as pool:
#     log_dbs_city = list(tqdm(pool.imap(load_nuplan_db, lines), total=len(lines)))

# log_dbs_city_all = {}
# log_dbs_city_all["us-nv-las-vegas-strip"] =[]
# log_dbs_city_all["us-ma-boston"] =[]
# log_dbs_city_all["sg-one-north"] =[]
# log_dbs_city_all["us-pa-pittsburgh-hazelwood"] =[]

# for log_dbs in log_dbs_city:
#     if not log_dbs == []:
#         log_dbs_city_all[log_dbs[0]].append(log_dbs[1])
#         with open(f"{SAVE_PATH}/map_2_log_dbs2/{log_dbs[0]}.txt", 'a') as file:
#             file.write(f"{log_dbs[2]}\n")
print("1.5 loading NuPlanDB done!")

for CITY in ["us-ma-boston", "sg-one-north", "us-pa-pittsburgh-hazelwood","us-nv-las-vegas-strip"]:

    # # log_dbs_city = log_dbs_city_all[CITY]

    with open(f"{SAVE_PATH}/map_2_log_dbs2/{CITY}.txt", 'r') as file:
        lines = file.readlines()
    with Pool() as pool:
        log_dbs_city = list(tqdm(pool.imap(load_nuplan_db, lines), total=len(lines)))

    
    print(f"City: {CITY}, Number of logs: {len(log_dbs_city)}")


    # 得到城市的所有lidar_pc和log
    log_token2pcs = {}
    log_token2log = {}
    for log_db in log_dbs_city:
        log_token2pcs[log_db.log.token] = log_db.lidar_pc # 按照时间升序 50ms==20hz
        log_token2log[log_db.log.token] = log_db.log


    # 得到城市的所有地图patch
    MAP_APIS_DICT = {
    "us-pa-pittsburgh-hazelwood" : get_maps_api(NUPLAN_MAPS_ROOT, NUPLAN_MAP_VERSION, "us-pa-pittsburgh-hazelwood"),
    "sg-one-north" : get_maps_api(NUPLAN_MAPS_ROOT, NUPLAN_MAP_VERSION, "sg-one-north"), 
    "us-ma-boston" : get_maps_api(NUPLAN_MAPS_ROOT, NUPLAN_MAP_VERSION, "us-ma-boston"), 
    "us-nv-las-vegas-strip" : get_maps_api(NUPLAN_MAPS_ROOT, NUPLAN_MAP_VERSION, "us-nv-las-vegas-strip")
    }

    map_db = MAP_APIS_DICT[CITY]

    # x = log_dbs_city[0].lidar_pc[0].ego_pose.x
    # y = log_dbs_city[0].lidar_pc[0].ego_pose.y

    # ego_pose_xy = Point2D(x, y)    
    # layers = map_db.get_available_map_objects()
    # patch = map_db.get_proximal_map_objects(ego_pose_xy,200000000,layers)

    # ## 1.判断roadblock_connector是否在路口

    # roadblock_cons= patch[SemanticMapLayer.ROADBLOCK_CONNECTOR]
    # roadblock_cons_inter = []
    # roadblock_cons_follow = []
    # for con in roadblock_cons:
    #     outrb_in = con.outgoing_edges[0].incoming_edges
    #     inrb_out = con.incoming_edges[0].outgoing_edges
    #     if len(inrb_out)>1:
    #         # TODO 多出单入定义分支
    #         is_inter = False
    #         for rb in inrb_out:
    #             if len(rb.outgoing_edges[0].incoming_edges)>1:
    #                 roadblock_cons_inter.append(con)
    #                 is_inter = True
    #                 break
    #         if not is_inter:
    #             roadblock_cons_follow.append(con) 

    #     elif len(outrb_in)>1:
    #         # TODO 多入单出是定义合流
    #         is_inter = False
    #         for rb in outrb_in:
    #             if len(rb.incoming_edges[0].outgoing_edges)>1:
    #                 roadblock_cons_inter.append(con)
    #                 is_inter = True
    #                 break
    #         if not is_inter:
    #             roadblock_cons_follow.append(con)         
    #     else:# 道路拓展 也为分支
    #         roadblock_cons_follow.append(con)        

    # ## 2.判断当前最近的Map元素是哪个

    # ### 根据roadblock_con给lane_con分类
    # lane_con_inter_fid = []
    # lane_con_follow_fid = []
    # for con in roadblock_cons_inter:
    #     lane_con_fid = [lane.id for lane in con.interior_edges]
    #     lane_con_inter_fid+=lane_con_fid
    # for con in roadblock_cons_follow:
    #     lane_con_fid = [lane.id for lane in con.interior_edges]
    #     lane_con_follow_fid+=lane_con_fid


    # ### 传感器对齐 from openscene
    # print("2. start sensor time aligning")
    # def get_closest_start_idx(log, lidar_pcs):
    #     return 0
    #     # log_name = log.logfile
    #     # log_file = os.path.join(NUPLAN_DB_PATH, log_name + '.db')
    #     # # print(log_file)
    #     # # Find the first valid point clouds, with all 8 cameras available.
    #     # for start_idx in range(0, len(lidar_pcs)):
    #     #     retrieved_images = get_images_from_lidar_tokens(
    #     #         log_file, [lidar_pcs[start_idx].token], [str(channel.value) for channel in CameraChannel]
    #     #     )
    #     #     if len(list(retrieved_images)) == 8:
    #     #         break

    #     # # Find the true LiDAR start_idx with the minimum timestamp difference with CAM_F0.
    #     # retrieved_images = get_images_from_lidar_tokens(
    #     #     log_file, [lidar_pcs[start_idx].token], ['CAM_F0']
    #     # )
    #     # diff_0 = abs(next(retrieved_images).timestamp - lidar_pcs[start_idx].timestamp)

    #     # retrieved_images = get_images_from_lidar_tokens(
    #     #     log_file, [lidar_pcs[start_idx + 1].token], ['CAM_F0']
    #     # )
    #     # diff_1 = abs(next(retrieved_images).timestamp - lidar_pcs[start_idx + 1].timestamp)

    #     # start_idx = start_idx if diff_0 < diff_1 else start_idx + 1
    #     # return start_idx

    # def process_log_pose(args):
    #     log_token,lidar_pcs = args
    #     #确定 start_idx 若包含sensors需要对齐
    #     start_idx = 0
    #     log = log_token2log[log_token]
    #     if log.logfile in db_sensor_logfiles:
    #         start_idx = get_closest_start_idx(log, lidar_pcs)

    #     n = len(lidar_pcs[start_idx::10])
    #     ego2poses_xy = np.empty((n, 2))  # 预先分配大小为 (n, 2) 的数组
    #     ego2pctokens = ["_"]*n
    #     idx = 0
    #     for i, pc in enumerate(lidar_pcs[start_idx::10]):
    #         ego2poses_xy[idx] = [pc.ego_pose.x, pc.ego_pose.y]
    #         ego2pctokens[idx] = pc.token
    #         idx += 1
    #     return log_token, ego2poses_xy, ego2pctokens

    log_ego2poses_xy_city = {}
    log_ego2pctokens_city = {}
    if os.path.exists(f"{SAVE_PATH}/OpenScene/ego2pose/{CITY}.pkl") and os.path.exists(f"{SAVE_PATH}/OpenScene/ego2pctoken/{CITY}.pkl"):
        log_ego2poses_xy_city = pkl.load(open(f"{SAVE_PATH}/OpenScene/ego2pose/{CITY}.pkl", "rb"))
        log_ego2pctokens_city = pkl.load(open(f"{SAVE_PATH}/OpenScene/ego2pctoken/{CITY}.pkl", "rb"))
    else:
        # 创建进程池，处理每个log_token
        with Pool() as pool:
            results = list(tqdm(pool.imap(process_log_pose, log_token2pcs.items()), 
                                total=len(log_token2pcs)))
        for log_token, ego2poses_xy, ego2pctokens in results:
            log_ego2poses_xy_city[log_token] = ego2poses_xy
            log_ego2pctokens_city[log_token] = ego2pctokens

        pkl.dump(log_ego2poses_xy_city, open(f"{SAVE_PATH}/OpenScene/ego2pose/{CITY}.pkl", "wb"))
        pkl.dump(log_ego2pctokens_city, open(f"{SAVE_PATH}/OpenScene/ego2pctoken/{CITY}.pkl", "wb"))



    # print("3. start finding nearest map object")

    # # TODO 
    # # 2.增加timestamp
    # def process_log_token(args):
    #     log_token, ego_poses_xy = args
    #     ego2nearest = [None] * len(ego_poses_xy)
        
    #     for i in range(len(ego_poses_xy)):
    #         point = Point2D(ego_poses_xy[i, 0], ego_poses_xy[i, 1])
    #         # baseline 包含了lane和lane_con的中心线
    #         fid, dis = map_db.get_distance_to_nearest_map_object(
    #             point, SemanticMapLayer.BASELINE_PATHS)
    #         # all所有返回的是pd.series不是float
    #         line = get_row_with_value(baseline_db, "fid", fid)
    #         lane_fid, lane_connector_fid = line["lane_fid"], line["lane_connector_fid"]

    #         # 1. near connect
    #         if np.isnan(lane_fid) and not np.isnan(lane_connector_fid):
    #             # float to str
    #             lane_connector_fid = str(int(lane_connector_fid))
    #             if lane_connector_fid in lane_con_inter_fid:
    #                 item = dict(ego_xy=ego_poses_xy[i],
    #                             fid=lane_connector_fid,
    #                             dis=dis,
    #                             maplayer=SemanticMapLayer.LANE_CONNECTOR_INTER)
    #                 ego2nearest[i] = item
    #             else:
    #                 item = dict(ego_xy=ego_poses_xy[i],
    #                             fid=lane_connector_fid,
    #                             dis=dis,
    #                             maplayer=SemanticMapLayer.LANE_CONNECTOR_FOLLOW)
    #                 ego2nearest[i] = item
    #         # 2.near lane
    #         elif not np.isnan(lane_fid) and np.isnan(lane_connector_fid):
    #             # float to str
    #             lane_fid = str(int(lane_fid))
    #             item = dict(ego_xy=ego_poses_xy[i],
    #                         fid=lane_fid,
    #                         dis=dis,
    #                         maplayer=SemanticMapLayer.LANE)
    #             ego2nearest[i] = item
    #         else:
    #             print("only one lane should be nearest")
        
    #     return log_token, ego2nearest
        
    # log_ego2nearest = {}
    # filepath = f"{SAVE_PATH}/OpenScene/ego2near/{CITY}.pkl"
    # baseline_db = map_db._get_vector_map_layer(SemanticMapLayer.BASELINE_PATHS)
    # if os.path.exists(filepath):
    #     with open(filepath, 'rb') as file:  # 'rb' 表示以二进制模式读取文件
    #         log_ego2nearest = pkl.load(file)
    # else:
    #     manager = Manager()
    #     log_ego2nearest = manager.dict()  # 用于多进程共享结果的字典

    #     # 创建进程池，处理每个log_token
    #     with Pool() as pool:
    #         results = list(tqdm(pool.imap(process_log_token, log_ego2poses_xy_city.items()), 
    #                             total=len(log_ego2poses_xy_city)))
    #     # 将结果写入共享字典
    #     for log_token, ego2nearest in results:
    #         log_ego2nearest[log_token] = ego2nearest

    #     with open(filepath, 'wb') as f:
    #         pkl.dump(dict(log_ego2nearest), f)

    filepath = f"{SAVE_PATH}/OpenScene/ego2near/{CITY}.pkl"
    with open(filepath, 'rb') as f:
        log_ego2nearest = pkl.load(f)


    ### 按照SemanticMapLayer分类给轨迹切片
    log_map2trajs = {}
    for log_token,ego2nearest in log_ego2nearest.items():
        log_map2trajs[log_token] = []
        map2trajs = {}
        for i in range(len(ego2nearest)):
            if not map2trajs:
                map2trajs["maplayer"]=ego2nearest[i]["maplayer"]
                map2trajs["trajs"] = [ego2nearest[i]]
            else:
                if map2trajs["maplayer"] == ego2nearest[i]["maplayer"]:
                    map2trajs["trajs"].append(ego2nearest[i])
                else:
                    log_map2trajs[log_token].append(map2trajs)
                    map2trajs = {}
                    map2trajs["maplayer"]=ego2nearest[i]["maplayer"]
                    map2trajs["trajs"] = [ego2nearest[i]]
            if i == len(ego2nearest)-1:# 最后一段
                log_map2trajs[log_token].append(map2trajs)


    ## 3. NOTE 判断意图
    print("4. start classifying intention")
    log_ego2intention = {}
    for log_token, map2trajs in tqdm(log_map2trajs.items()):

        ego2intention = np.full(len(log_ego2nearest[log_token]), -1)

        idx_all = 0
        for i_traj in range(len(map2trajs)):
            map, trajs = map2trajs[i_traj]["maplayer"], map2trajs[i_traj]["trajs"]
            length = len(trajs)
            # ego2intention[idx_all] = Intention.LANE_FOLLOW  # 初始化

            # 1. LANE 只考虑变道
            if map ==  SemanticMapLayer.LANE:  
                # 0~last-1
                for i_pt in range(0, length-1):
                    fid_now, fid_next = trajs[i_pt]["fid"], trajs[i_pt+1]["fid"]
                    # print(fid_now,fid_next)
                    if fid_now != fid_next: #可能变道

                        lane_now = map_db.get_map_object(fid_now, SemanticMapLayer.LANE)
                        lane_next = map_db.get_map_object(fid_next, SemanticMapLayer.LANE)

                        # 检查是否跨过了细小的road_block_con，导致内部road_block不同
                        if not lane_next.is_same_roadblock(lane_now):
                            ego2intention[idx_all] = Intention.LANE_FOLLOW
                        else:
                            if lane_next.is_left_of(lane_now): # 左变道
                                ego2intention[idx_all] = Intention.LEFT_LANE_CHANGE
                            else:
                                ego2intention[idx_all] = Intention.RIGHT_LANE_CHANGE
                    else: #没有变道
                        ego2intention[idx_all] = Intention.LANE_FOLLOW

                    idx_all += 1 # 全局轨迹跟踪

                # last 最后一个点的下一个
                if i_traj<len(map2trajs)-1 and map2trajs[i_traj+1]["maplayer"] == SemanticMapLayer.LANE_CONNECTOR_FOLLOW:
                    fid_now, fid_next = trajs[length-1]["fid"], map2trajs[i_traj+1]["trajs"][0]["fid"]
                    lane_con = map_db.get_map_object(fid_next, SemanticMapLayer.LANE_CONNECTOR)
                    fid_lanein = lane_con.incoming_edges[0].id
                    # print(fid_now,fid_lanein)

                    if fid_now != fid_lanein: #可能变道
                        lane_now = map_db.get_map_object(fid_now, SemanticMapLayer.LANE)
                        lane_income = map_db.get_map_object(fid_lanein, SemanticMapLayer.LANE)

                        # 检查逆行 不计算
                        if not lane_income.is_same_roadblock(lane_now):
                            ego2intention[idx_all] = Intention.LANE_FOLLOW
                        else:
                            if lane_income.is_left_of(lane_now):
                                ego2intention[idx_all] = Intention.LEFT_LANE_CHANGE
                            else:
                                ego2intention[idx_all] = Intention.RIGHT_LANE_CHANGE
                    else: #没有变道
                        ego2intention[idx_all] = Intention.LANE_FOLLOW
                else:
                    ego2intention[idx_all] = Intention.LANE_FOLLOW

                idx_all += 1 # 全局轨迹跟踪

            elif map == SemanticMapLayer.LANE_CONNECTOR_INTER:
                if length < 2: # 轨迹太短
                    ego2intention[idx_all:idx_all+length] = Intention.LANE_FOLLOW
                    idx_all += length         
                else:
                    # 拼接前一段和后一段的轨迹点 提高鲁棒性
                    if i_traj > 1:
                        len_traj_in = len(map2trajs[i_traj-1]["trajs"])
                        len_concat1 = 2 if len_traj_in >2 else len_traj_in
                    else:
                        len_concat1 = 0
                    if i_traj<len(map2trajs)-1:
                        len_traj_out = len(map2trajs[i_traj+1]["trajs"])
                        len_concat2 = 2 if len_traj_out >2 else len_traj_out
                    else:
                        len_concat2 = 0
                    traj_xy = np.empty((length+len_concat1+len_concat2, 2))

                    for i_pt in range(0,len_concat1):
                        traj_xy[i_pt] = map2trajs[i_traj-1]["trajs"][-len_concat1+i_pt]["ego_xy"]
                    for i_pt in range(0, length):
                        traj_xy[len_concat1+i_pt] = trajs[i_pt]["ego_xy"]
                    for i_pt in range(0,len_concat2):
                        traj_xy[length+len_concat1+i_pt] = map2trajs[i_traj+1]["trajs"][i_pt]["ego_xy"]

                    # 累加计算到每一个点的轨迹距离
                    traj_dis = np.zeros(length+len_concat1+len_concat2)
                    traj_dis[1:] = np.linalg.norm(traj_xy[1:] - traj_xy[:-1], axis=1)
                    traj_dis = np.cumsum(traj_dis)
                    # 找到最中间的点
                    half_dis = traj_dis[-1] / 2
                    diff_dis = np.abs(traj_dis - half_dis)
                    idx_middle = np.argmin(diff_dis)
                    # 计算v2和v1的夹角度数
                    v1 = traj_xy[idx_middle] - traj_xy[0]
                    v2 = traj_xy[-1] - traj_xy[idx_middle]
                    angle = np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))) * 180 / np.pi
                    direction = np.cross(v1, v2)
                    # print(length,angle,direction)
                    if angle < 20:
                        ego2intention[idx_all:idx_all+length] = Intention.LANE_FOLLOW
                    elif angle < 90 :# 20~90 普通转弯
                        if direction > 0:
                            ego2intention[idx_all:idx_all+length] = Intention.LEFT_TURN
                        else:
                            ego2intention[idx_all:idx_all+length] = Intention.RIGHT_TURN
                    else: # 90~180 判断U_TURN
                        if direction > 0:
                            if map_db.map_name != "sg-one-north": # 左舵
                                ego2intention[idx_all:idx_all+length] = Intention.U_TURN
                            else:
                                ego2intention[idx_all:idx_all+length] = Intention.LEFT_TURN
                        else:
                            if map_db.map_name == "sg-one-north": # 右舵
                                ego2intention[idx_all:idx_all+length] = Intention.U_TURN
                            else:
                                ego2intention[idx_all:idx_all+length] = Intention.RIGHT_TURN
                    idx_all += length # 全局轨迹跟踪

            elif map == SemanticMapLayer.LANE_CONNECTOR_FOLLOW:
                start_pt = trajs[0]
                end_pt = trajs[-1]
                start_lane_con = map_db.get_map_object(start_pt["fid"], SemanticMapLayer.LANE_CONNECTOR)
                end_lane_con = map_db.get_map_object(end_pt["fid"], SemanticMapLayer.LANE_CONNECTOR)

                outend_in = end_lane_con.outgoing_edges[0].incoming_edges
                instart_out = start_lane_con.incoming_edges[0].outgoing_edges
                # 防止逆行
                outend_in_id = [edge.id for edge in outend_in]
                instart_out_id = [edge.id for edge in instart_out]

                # 如果end_rbcon不在start_rbcon的可能解内，则判断两段轨迹合并在一起，
                start_rb_con = map_db.get_map_object(start_lane_con.get_roadblock_id(), SemanticMapLayer.ROADBLOCK_CONNECTOR)

                outrb_in = start_rb_con.outgoing_edges[0].incoming_edges
                inrb_out = start_rb_con.incoming_edges[0].outgoing_edges
                outrb_in_id = [edge.id for edge in outrb_in]
                inrb_out_id = [edge.id for edge in inrb_out]

                candi_rbcon_ids = set(outrb_in_id).union(set(inrb_out_id))

                if end_lane_con.get_roadblock_id() not in candi_rbcon_ids:
                    ego2intention[idx_all:idx_all+length] = Intention.LANE_FOLLOW
                    idx_all+=length
                    continue

                # 防止合流的时候判断道路模糊
                true_end_lane_id = None
                if end_pt["fid"] in instart_out_id:
                    true_end_lane_id = end_pt["fid"]
                elif any(id in instart_out_id for id in outend_in_id):
                    for id in outend_in_id:
                        if id in instart_out_id:
                            true_end_lane_id = id
                            break
                # 1.判断分道branch
                # 1.入口多个车道 2.出道包含在入道中      
                if len(instart_out)>1 and true_end_lane_id:
                    # 判断分道的临近关系
                    # 判断分道的临近关系
                    refer_lane = start_lane_con.incoming_edges[0].baseline_path._polyline
                    refer_len = 5 if len(refer_lane.xy[0])>=5 else len(refer_lane.xy[0])
                    refer_vec = np.array([refer_lane.xy[0][-1]-refer_lane.xy[0][-refer_len],refer_lane.xy[1][-1]-refer_lane.xy[1][-refer_len]])
                    candi_vecs = []

                    for edge in instart_out:
                        # 防止过长
                        # if len(edge.baseline_path._polyline.xy[0])>refer_len1:
                            refer_len2=max(len(edge.baseline_path._polyline.xy[0])//2,5) if len(edge.baseline_path._polyline.xy[0])>=5 else len(edge.baseline_path._polyline.xy[0])
                            candi_vecs.append(np.array([edge.baseline_path._polyline.xy[0][refer_len2]-edge.baseline_path._polyline.xy[0][0],edge.baseline_path._polyline.xy[1][refer_len2]-edge.baseline_path._polyline.xy[1][0]]))
                    angles = [np.arccos(np.dot(refer_vec, vec) / (np.linalg.norm(refer_vec) * np.linalg.norm(vec))) * 180 / np.pi for vec in candi_vecs]
                    directions  = [np.cross(refer_vec, vec) for vec in candi_vecs]

                    # 最小角度即keep lane
                    idx_min = np.argmin(angles)
                    ang2dir_center = np.sign(directions[idx_min])*angles[idx_min]

                    if instart_out_id[idx_min]==true_end_lane_id:
                        ego2intention[idx_all:idx_all+length-1] = Intention.LANE_FOLLOW
                    else:# 正为逆时针（左
                        # true_end_lane  = map_db.get_map_object(true_end_lane_id, SemanticMapLayer.LANE_CONNECTOR)
                        # follow_lane = map_db.get_map_object(instart_out_id[idx_min], SemanticMapLayer.LANE_CONNECTOR)
                        idx_end = instart_out_id.index(true_end_lane_id)
                        ang2dir_end = np.sign(directions[idx_end])*angles[idx_end]
                        if ang2dir_end > ang2dir_center:
                            # 判断是否位于一个roadblock_con
                            # if true_end_lane.get_roadblock_id() != follow_lane.get_roadblock_id():
                            ego2intention[idx_all:idx_all+length-1] = Intention.LEFT_BRANCH
                            # else:
                            #     ego2intention[idx_all:idx_all+length-1] = Intention.LEFT_LANE_CHANGE
                        else:
                            # if true_end_lane.get_roadblock_id() != follow_lane.get_roadblock_id():
                            ego2intention[idx_all:idx_all+length-1] = Intention.RIGHT_BRANCH
                            # else: # 虚假的分道
                            #     ego2intention[idx_all:idx_all+length-1] = Intention.RIGHT_LANE_CHANGE

                    idx_all+=length-1  # 全局轨迹跟踪

                # 2.判断变道 
                # 出道不包含在入道中 connector内只考虑一次变道  
                elif not true_end_lane_id:
                    ego2intention[idx_all:idx_all+length-1] = Intention.LANE_FOLLOW
                    # 两条线中点连线的向量和入道的向量叉乘，判断线段的左右   
                    # TODO 方法2:利用outgoing_lane的左右关系代替 （一个roadblock_con只出一个roadblock）
                    start_path = start_lane_con.baseline_path._polyline
                    end_path = end_lane_con.baseline_path._polyline
                    # print(start_path.xy,len(start_path.xy[0]))
                    loc_start_path,loc_end_path = len(start_path.xy[0])//2, len(end_path.xy[0])//2
                    start_center_pt = np.array([start_path.xy[0][loc_start_path],start_path.xy[1][loc_start_path]]) 
                    end_center_pt =  np.array([end_path.xy[0][loc_end_path],end_path.xy[1][loc_end_path]]) 
                    
                    center_vec = end_center_pt-start_center_pt
                    start_vec = np.array([start_path.xy[0][-1]-start_path.xy[0][0],start_path.xy[1][-1]-start_path.xy[1][0]])

                    direction = np.cross(start_vec,center_vec)
                    if start_lane_con.get_roadblock_id() != end_lane_con.get_roadblock_id():
                        pass
                        if direction > 0:
                            ego2intention[idx_all:idx_all+length-1] = Intention.LEFT_BRANCH
                        else:
                            ego2intention[idx_all:idx_all+length-1] = Intention.RIGHT_BRANCH
                    else:
                        for i_pt in range(0, length-1):
                            fid_now, fid_next = trajs[i_pt]["fid"], trajs[i_pt+1]["fid"]
                            if fid_next == end_pt["fid"]:
                                # ego2intention[idx_all+i_pt] = Intention.LANE_FOLLOW
                                ego2intention[idx_all+i_pt] = Intention.LEFT_LANE_CHANGE if direction>0 else Intention.RIGHT_LANE_CHANGE
                                break
                    idx_all+=length-1 # 全局轨迹跟踪  
                # 3.正常直行
                else:
                    ego2intention[idx_all:idx_all+length-1] = Intention.LANE_FOLLOW
                    idx_all+=length-1  # 全局轨迹跟踪

                # 出口处判断变道
                # 利用lane_con对接的lane的左右关系    
                if i_traj<len(map2trajs)-1 and map2trajs[i_traj+1]["maplayer"] == SemanticMapLayer.LANE:
                    fid_next = map2trajs[i_traj+1]["trajs"][0]["fid"]
                    lane_next = map_db.get_map_object(fid_next, SemanticMapLayer.LANE)
                    lane_pre = end_lane_con.outgoing_edges[0]
                    # print(fid_now,fid_lanein)

                    if lane_pre.id != lane_next.id: #可能变道
                        # 检查逆行 不计算
                        if not lane_pre.is_same_roadblock(lane_next):
                            ego2intention[idx_all] = Intention.LANE_FOLLOW
                        else:
                            if lane_next.is_left_of(lane_pre):
                                ego2intention[idx_all] = Intention.LEFT_LANE_CHANGE
                            else:
                                ego2intention[idx_all] = Intention.RIGHT_LANE_CHANGE
                    else: #没有变道
                        ego2intention[idx_all] = Intention.LANE_FOLLOW
                else:
                    ego2intention[idx_all] = Intention.LANE_FOLLOW
                idx_all += 1 # 全局轨迹跟踪 
        log_ego2intention[log_token] = ego2intention 

    ### 后处理1 延长变道
    track_len = 8
    # 检查判断为lane_change的点，前后各检查8个判断为lane_follow的点，如果dis大于0.1m则也判断为lane_change
    # connect内部 单点变道 也要考虑
    CHANGE = [Intention.LEFT_LANE_CHANGE,Intention.RIGHT_LANE_CHANGE]
    for log_token,ego2intention in log_ego2intention.items():
        ego2nearest = log_ego2nearest[log_token]
        i_traj=1
        while i_traj<len(ego2intention-1):
            if ego2intention[i_traj] in CHANGE\
                and (ego2intention[i_traj-1] not in CHANGE \
                or ego2intention[i_traj+1] not in CHANGE):
                dis_track = []
                n_forword,n_back = 0,0
                for i in range(1,track_len+1):
                    if i_traj-i>=0:
                        if ego2intention[i_traj-i] == Intention.LANE_FOLLOW:
                            dis = ego2nearest[i_traj-i]["dis"]
                            dis_track.append(dis)
                            if dis<0.5: # 车宽2m 结束变道
                                break
                            else:
                                n_back+=1
                        else:
                            break
                for j in range(1,track_len+1):
                    if i_traj+j<len(ego2intention) :
                        if ego2intention[i_traj+j] == Intention.LANE_FOLLOW:
                            dis = ego2nearest[i_traj+j]["dis"]
                            dis_track.append(dis)
                            if dis<0.5: # 车宽2m 结束变道
                                break
                            else:
                                n_forword+=1
                        else:
                            break
                # # 判断是否长时间压边线 不判断为变道

                if all(dis > 1 for dis in dis_track): # 长时间距离中心线大于1m
                    ego2intention[i_traj] = Intention.LANE_FOLLOW
                else:
                # 正常变道
                    ego2intention[i_traj+1:i_traj+n_forword+1] =  ego2intention[i_traj]
                    ego2intention[i_traj-n_back:i_traj] =  ego2intention[i_traj]

                i_traj += 1+ n_forword
            else:
                i_traj+=1

    pkl.dump(log_ego2intention, open(f"{SAVE_PATH}/OpenScene/ego2intention_v1.2/{CITY}.pkl", 'wb')) 


    ### 后处理2 得到未来8s轨迹的总意图

    traj_len = 21 # 8s
    log_traj2intention = {}
    traj2intent = {}
    for log_token, ego2intention in log_ego2intention.items():
        traj2intention = [0]*len(ego2intention)
        for i_pt in range(0,len(ego2intention)):
            # 轨迹长度不足 不统计
            if i_pt+traj_len -1  >= len(ego2intention):
                traj_intention = Intention(ego2intention[i_pt])
            # 轨迹长度足够 统计
            else:          
                mix_intentions = [Intention(ego2intention[i_pt+j]) for j in range(traj_len)]
                # 选出mix_intention中除了LANE_FOLLOW外包含最多的intention类别，并统计位置和数量
                intention_count = {}
                for intention in mix_intentions:
                    if intention not in intention_count:
                        intention_count[intention] = 1
                    else:
                        intention_count[intention] += 1
                intention_count.pop(Intention.LANE_FOLLOW) if Intention.LANE_FOLLOW in intention_count else None

                if len(intention_count) == 0:
                    traj_intention = Intention.LANE_FOLLOW  
                else:
                    traj_intention_cadi = max(intention_count, key=intention_count.get)
                    # 统计其在mix_intentions的位置
                    traj_intention_indexs = [i for i, intention in enumerate(mix_intentions) if intention == traj_intention_cadi]
                    # import pdb; pdb.set_trace()
                    if len(traj_intention_indexs) == traj_len:
                        traj_intention = Intention.CONFUSED
                        print("confused! 1")
                    elif 0 in traj_intention_indexs or 20 in traj_intention_indexs:
                        traj_intention = Intention.CONFUSED
                        print("confused! 2")
                    elif traj_intention_indexs[0] > 10 or traj_intention_indexs[0] <= 4:
                        traj_intention = Intention.CONFUSED
                        print("confused! 3")
                    else:
                        traj_intention = traj_intention_cadi
                    # # 数量少 且位于两头 忽略
                    # #### 改1.2
                    # if len(traj_intention_indexs) <=traj_len/4:
                    # #### 改1.2
                    #     if all(idx < traj_len/4 for idx in traj_intention_indexs) or all(idx > traj_len/4*3-1 for idx in traj_intention_indexs):
                    #         traj_intention = Intention.LANE_FOLLOW 
                    #     else:
                    #         traj_intention = traj_intention_cadi
                    # else:
                    #     traj_intention = traj_intention_cadi
            # 转为one-hot
            intention_array = np.zeros(9,dtype=int)
            intention_array[traj_intention.value] = 1
            traj2intention[i_pt] = intention_array 
            
        log_traj2intention[log_token] = traj2intention


    # 按照openscene格式保存
    logfile_token2intentions = {}

    for log_token, traj2intention in log_traj2intention.items():
        logfile = log_token2log[log_token].logfile
        # print(log_token) 
        token2intentions = {}
        for i, intention in enumerate(traj2intention):
            token = log_ego2pctokens_city[log_token][i]
            token2intentions[token] = intention

        logfile_token2intentions[logfile] = token2intentions
        pkl.dump(token2intentions, open(f"{SAVE_PATH}/OpenScene/token2intention_v1.2/{logfile}.pkl", 'wb'))

    # 统计轨迹采样点上的意图
    from collections import Counter
    intention_count = Counter()
    for _,ego2intention in log_ego2intention.items():
        intention_count.update(ego2intention)
    print(intention_count)