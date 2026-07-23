"""
直接从数据库可视化原始场景数据，生成GIF或视频文件。
此脚本独立运行，不依赖于SceneGen的处理流程。
"""
import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import imageio
from tqdm import tqdm
import math

from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan.database.nuplan_db_orm.lidar_pc import LidarPc
from nuplan.database.nuplan_db_orm.camera import Camera
from nuplan.database.nuplan_db_orm.ego_pose import EgoPose

def quaternion_to_yaw(q):
    """
    将四元数转换为偏航角（绕z轴的旋转）
    参数:
        q: 四元数对象
    返回:
        float: 偏航角，单位为弧度
    """
    # 提取四元数的分量
    w, x, y, z = q.w, q.x, q.y, q.z
    
    # 计算yaw角
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    
    # 返回弧度
    return math.atan2(siny_cosp, cosy_cosp)

def get_agent_data_from_lidarpc(lidar_pc, future_horizon=20, past_horizon=0):
    """
    从LidarPc提取agent数据，包括过去和未来的帧
    
    参数:
        lidar_pc: 当前帧的LidarPc对象
        future_horizon: 向未来提取的帧数
        past_horizon: 向过去提取的帧数
    
    返回:
        dict: 包含场景数据的字典
    """
    # 初始化返回数据结构
    scene_data = {
        "frames": []
    }
    
    # 提取所有帧
    frames_to_process = []
    
    # 处理过去的帧
    past_frames = []
    current_pc = lidar_pc
    for i in range(past_horizon):
        try:
            prev_pc = current_pc.prev
            if prev_pc is None:
                break
            past_frames.insert(0, prev_pc)  # 按时间顺序插入
            current_pc = prev_pc
        except Exception as e:
            print(f"获取过去帧 {i} 失败: {e}")
            break
    
    # 处理未来的帧
    future_frames = []
    current_pc = lidar_pc
    for i in range(future_horizon):
        try:
            next_pc = current_pc.next
            if next_pc is None:
                break
            future_frames.append(next_pc)  # 按时间顺序添加
            current_pc = next_pc
        except Exception as e:
            print(f"获取未来帧 {i} 失败: {e}")
            break
    
    # 合并所有帧
    all_frames = past_frames + [lidar_pc] + future_frames
    
    # 为每一帧提取数据
    for i, frame_pc in enumerate(all_frames):
        frame_data = {}
        frame_data["frame_idx"] = i - len(past_frames)  # 相对于当前帧的索引
        frame_data["token"] = frame_pc.token
        frame_data["timestamp"] = frame_pc.timestamp
        
        # 提取Ego位置
        ego_pose = frame_pc.ego_pose
        # 使用辅助函数计算yaw角度
        yaw = quaternion_to_yaw(ego_pose.quaternion)
        frame_data["ego_pose"] = [ego_pose.x, ego_pose.y, yaw]
        frame_data["ego_velocity"] = [ego_pose.vx, ego_pose.vy]
        
        # 提取所有lidar_box
        all_boxes = list(frame_pc.lidar_boxes)
        
        # 打印当前帧检测到的box数量
        print(f"帧 {i}: 检测到 {len(all_boxes)} 个目标")
        
        # 提取车辆
        vehicles = []
        for agent in all_boxes:
            if agent.category.name == 'vehicle':
                vehicle_data = {
                    "track_id": agent.track_token,
                    "center": [agent.x, agent.y, agent.z],
                    "box": [agent.length, agent.width, agent.height],
                    "heading": agent.yaw,
                    "velocity": [agent.vx, agent.vy, agent.vz]
                }
                vehicles.append(vehicle_data)
        frame_data["vehicles"] = vehicles
        print(f"  - 车辆: {len(vehicles)} 个")
        
        # 提取行人
        pedestrians = []
        for agent in all_boxes:
            if agent.category.name == 'pedestrian':
                ped_data = {
                    "track_id": agent.track_token,
                    "center": [agent.x, agent.y, agent.z],
                    "box": [agent.length, agent.width, agent.height],
                    "heading": agent.yaw,
                    "velocity": [agent.vx, agent.vy, agent.vz]
                }
                pedestrians.append(ped_data)
        frame_data["pedestrians"] = pedestrians
        print(f"  - 行人: {len(pedestrians)} 个")
        
        # 提取自行车
        bicycles = []
        for agent in all_boxes:
            if agent.category.name == 'bicycle':
                bicycle_data = {
                    "track_id": agent.track_token,
                    "center": [agent.x, agent.y, agent.z],
                    "box": [agent.length, agent.width, agent.height],
                    "heading": agent.yaw,
                    "velocity": [agent.vx, agent.vy, agent.vz]
                }
                bicycles.append(bicycle_data)
        frame_data["bicycles"] = bicycles
        print(f"  - 自行车: {len(bicycles)} 个")
        
        # 检查其他类型
        other_categories = set([box.category.name for box in all_boxes 
                               if box.category.name not in ['vehicle', 'pedestrian', 'bicycle']])
        if other_categories:
            print(f"  - 其他类型: {other_categories}")
        
        # 添加其他目标
        others = []
        for agent in all_boxes:
            if agent.category.name not in ['vehicle', 'pedestrian', 'bicycle']:
                other_data = {
                    "track_id": agent.track_token,
                    "center": [agent.x, agent.y, agent.z],
                    "box": [agent.length, agent.width, agent.height],
                    "heading": agent.yaw,
                    "velocity": [agent.vx, agent.vy, agent.vz],
                    "category": agent.category.name
                }
                others.append(other_data)
        frame_data["others"] = others
        
        scene_data["frames"].append(frame_data)
    
    return scene_data

def visualize_scene(scene_data, output_path="database_scene.gif", fps=2, dpi=100, add_track_ids=True):
    """
    可视化场景数据，生成GIF或视频
    
    参数:
        scene_data: 从get_agent_data_from_lidarpc获取的场景数据
        output_path: 输出文件路径
        fps: 帧率
        dpi: 图像分辨率
        add_track_ids: 是否显示车辆ID
    """
    # 确保导入imageio
    import imageio
    
    frames = scene_data["frames"]
    
    # 计算全局绘图范围
    all_x = []
    all_y = []
    
    for frame in frames:
        # Ego位置
        ego_pose = frame["ego_pose"]
        all_x.append(ego_pose[0])
        all_y.append(ego_pose[1])
        
        # 所有agent位置
        for agent_type in ["vehicles", "pedestrians", "bicycles", "others"]:
            if agent_type in frame:
                for agent in frame[agent_type]:
                    # 边界框中心
                    all_x.append(agent["center"][0])
                    all_y.append(agent["center"][1])
    
    # 计算合适的可视化范围
    margin = 20  # 添加边距，单位:米
    x_min, x_max = min(all_x) - margin, max(all_x) + margin
    y_min, y_max = min(all_y) - margin, max(all_y) + margin
    
    # 打印坐标范围
    print(f"坐标范围: x: [{x_min:.2f}, {x_max:.2f}], y: [{y_min:.2f}, {y_max:.2f}]")
    
    # 生成每一帧的图像
    gif_frames = []
    
    for idx, frame in enumerate(tqdm(frames, desc="生成帧")):
        fig, ax = plt.subplots(figsize=(12, 12), dpi=dpi)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        
        # 显示帧索引和时间戳
        frame_idx = frame["frame_idx"]
        timestamp = frame.get("timestamp", "Unknown")
        ax.set_title(f"Frame {frame_idx} (Timestamp: {timestamp})")
        
        # 绘制Ego车辆
        ego_pose = frame["ego_pose"]
        ego_x, ego_y, ego_heading = ego_pose
        ego_velocity = frame.get("ego_velocity", [0, 0])
        
        # 默认Ego车辆尺寸
        ego_length = 4.0
        ego_width = 2.0
        
        # 计算边界框左下角坐标
        half_length = ego_length / 2.0
        half_width = ego_width / 2.0
        ego_bl_x = ego_x - (half_length * np.cos(ego_heading) - half_width * np.sin(ego_heading))
        ego_bl_y = ego_y - (half_length * np.sin(ego_heading) + half_width * np.cos(ego_heading))
        
        # 绘制Ego车辆
        rect_ego = patches.Rectangle(
            (ego_bl_x, ego_bl_y), 
            ego_length, ego_width, 
            angle=np.degrees(ego_heading), 
            edgecolor="blue", 
            facecolor="lightskyblue", 
            alpha=0.7,
            label="Ego"
        )
        ax.add_patch(rect_ego)
        
        # 绘制Ego速度向量
        speed = np.linalg.norm(ego_velocity)
        if speed > 0.1:  # 只在速度大于阈值时绘制箭头
            ax.arrow(
                ego_x, ego_y, 
                ego_velocity[0], ego_velocity[1],
                head_width=0.8, 
                head_length=0.8, 
                fc="blue", 
                ec="blue", 
                alpha=0.7
            )
        
        # 绘制其他车辆
        agent_colors = {
            "vehicles": ("red", "lightcoral"),
            "pedestrians": ("green", "lightgreen"),
            "bicycles": ("orange", "lightsalmon"),
            "others": ("purple", "lavender")
        }
        
        # 处理所有agent类型
        for agent_type in ["vehicles", "pedestrians", "bicycles", "others"]:
            if agent_type in frame:
                edge_color, face_color = agent_colors[agent_type]
                
                for agent in frame[agent_type]:
                    center = agent["center"]
                    box = agent["box"]
                    heading = agent["heading"]
                    track_id = agent.get("track_id", "Unknown")
                    
                    # 提取尺寸 (默认box格式: [l, w, h])
                    length, width = box[0], box[1]
                    
                    # 跳过尺寸为0的box
                    if length < 0.1 or width < 0.1:
                        continue
                    
                    # 计算边界框左下角
                    half_l = length / 2.0
                    half_w = width / 2.0
                    bl_x = center[0] - (half_l * np.cos(heading) - half_w * np.sin(heading))
                    bl_y = center[1] - (half_l * np.sin(heading) + half_w * np.cos(heading))
                    
                    # 绘制边界框
                    rect = patches.Rectangle(
                        (bl_x, bl_y), 
                        length, width, 
                        angle=np.degrees(heading),
                        edgecolor=edge_color, 
                        facecolor=face_color, 
                        alpha=0.5
                    )
                    ax.add_patch(rect)
                    
                    # 绘制速度向量(如果有)
                    if "velocity" in agent:
                        velocity = agent["velocity"]
                        speed = np.linalg.norm(velocity[:2])  # 只使用x,y速度分量
                        
                        if speed > 0.1:  # 只在速度大于阈值时绘制箭头
                            ax.arrow(
                                center[0], center[1], 
                                velocity[0], velocity[1],
                                head_width=0.6, 
                                head_length=0.6, 
                                fc=edge_color, 
                                ec=edge_color, 
                                alpha=0.7
                            )
                    
                    # 添加ID标签
                    if add_track_ids:
                        ax.text(
                            center[0], center[1], 
                            f"{track_id}", 
                            color="black",
                            fontsize=8, 
                            ha="center", 
                            va="center",
                            bbox=dict(facecolor="white", alpha=0.5, boxstyle="round,pad=0.1")
                        )
        
        # 添加图例
        legend_elements = [
            patches.Patch(edgecolor="blue", facecolor="lightskyblue", alpha=0.7, label="Ego"),
            patches.Patch(edgecolor="red", facecolor="lightcoral", alpha=0.5, label="Vehicle"),
            patches.Patch(edgecolor="green", facecolor="lightgreen", alpha=0.5, label="Pedestrian"),
            patches.Patch(edgecolor="orange", facecolor="lightsalmon", alpha=0.5, label="Bicycle"),
            patches.Patch(edgecolor="purple", facecolor="lavender", alpha=0.5, label="Other")
        ]
        ax.legend(handles=legend_elements, loc="upper right")
        
        # 显示坐标轴标签
        ax.set_xlabel("X (meters)")
        ax.set_ylabel("Y (meters)")
        
        # 显示网格线
        ax.grid(True, linestyle="--", alpha=0.6)
        
        # 将图形转换为图像
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        gif_frames.append(image)
        
        plt.close(fig)
    
    # 生成GIF或视频
    if output_path.endswith((".gif", ".GIF")):
        import imageio  # 再次导入确保可见
        imageio.mimsave(output_path, gif_frames, fps=fps)
    else:
        # 如果不是.gif，默认保存为.mp4
        if not output_path.endswith((".mp4", ".MP4")):
            output_path += ".mp4"
        try:
            import imageio.plugins.ffmpeg
            writer = imageio.get_writer(output_path, fps=fps)
            for frame in gif_frames:
                writer.append_data(frame)
            writer.close()
        except Exception as e:
            print(f"生成视频失败: {e}，改为保存GIF")
            import imageio  # 再次导入确保可见
            imageio.mimsave(output_path.replace(".mp4", ".gif"), gif_frames, fps=fps)

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="从NuPlan数据库可视化场景数据")
    parser.add_argument("--data_root", type=str, required=True, help="NuPlan数据根目录")
    parser.add_argument("--log_name", type=str, required=True, help="Log名称")
    parser.add_argument("--lidarpc_token", type=str, required=True, help="起始LidarPC token")
    parser.add_argument("--output_path", type=str, default="database_scene.gif", help="输出文件路径")
    parser.add_argument("--fps", type=int, default=2, help="输出帧率")
    parser.add_argument("--future_horizon", type=int, default=20, help="向未来提取的帧数")
    parser.add_argument("--past_horizon", type=int, default=0, help="向过去提取的帧数")
    parser.add_argument("--dpi", type=int, default=100, help="图像DPI")
    parser.add_argument("--show_ids", action="store_true", help="显示跟踪ID")
    
    args = parser.parse_args()
    
    # 加载数据库
    log_db = NuPlanDB(data_root=args.data_root, load_path=args.log_name)
    
    # 获取指定的LidarPC
    lidar_pc = log_db.lidar_pc[args.lidarpc_token]
    
    # 提取场景数据
    scene_data = get_agent_data_from_lidarpc(
        lidar_pc, 
        future_horizon=args.future_horizon,
        past_horizon=args.past_horizon
    )
    
    # 可视化场景
    visualize_scene(
        scene_data, 
        output_path=args.output_path,
        fps=args.fps,
        dpi=args.dpi,
        add_track_ids=args.show_ids
    )
    
    print(f"场景可视化已保存到: {args.output_path}")

if __name__ == "__main__":
    main() 