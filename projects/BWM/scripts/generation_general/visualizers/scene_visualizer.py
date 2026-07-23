"""
Scene visualization functionality for scene tensors and scene templates.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import imageio
import os

from nuplan_extent.planning.training.preprocessing.features.scene_tensor import decode_scene_tensor


def visualize_scene_tensor(scene_tensor, output_dir=None, output_filename="original_scene.gif", fps=2):
    """
    Visualize vehicle bounding boxes in the scene and generate GIF animation.
    
    Args:
        scene_tensor: SceneTensor object containing:
            - tensor: shape (NA, 21, 8), vehicle states across 21 timesteps,
                    dimensions: x, y, cos(yaw), sin(yaw), vx, vy, length, width
            - validity: shape (NA, 21), indicates if each vehicle is valid at each timestep
            - road_graph and road_graph_validity can be extended as needed (not processed here)
        output_dir: Output directory path, if None, use current working directory
        output_filename: Output GIF filename, default "original_scene.gif"
        fps: GIF animation frame rate, default 2 frames per second
    """
    
    # Construct full output path
    if output_dir is None:
        output_path = output_filename
    else:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, output_filename)
    
    # Get vehicle states and validity information
    tensor = scene_tensor.tensor      # shape: (NA, 21, 8) - normalized data
    validity = scene_tensor.validity  # shape: (NA, 21)
    
    # Denormalize to get real local coordinates
    tensor = decode_scene_tensor(tensor)
    
    num_vehicles, num_timesteps, _ = tensor.shape

    # Calculate coordinate range for all valid vehicles to ensure consistent axes across frames
    valid_mask = validity >= 0.5  # Validity mask, using 0.5 as threshold
    
    all_x = tensor[:, :, 0]
    all_y = tensor[:, :, 1]
    
    # Only take coordinates of valid positions
    valid_x = all_x[valid_mask]
    valid_y = all_y[valid_mask]
    
    if len(valid_x) > 0 and len(valid_y) > 0:
        margin = 10  # Reserve boundary
        x_min, x_max = np.min(valid_x) - margin, np.max(valid_x) + margin
        y_min, y_max = np.min(valid_y) - margin, np.max(valid_y) + margin
    else:
        # If no valid data, use default range
        x_min, x_max, y_min, y_max = -50, 50, -50, 50
 
    frames = []  # Store each frame image

    for t in range(num_timesteps):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal')
        ax.set_title(f"Time step {t}")
        
        # Iterate through each vehicle
        for i in range(num_vehicles):
            # Skip if vehicle is invalid at current timestep
            if validity[i, t] < 0.5:
                continue

            # Extract vehicle state information
            x = tensor[i, t, 0]
            y = tensor[i, t, 1]
            cos_yaw = tensor[i, t, 2]
            sin_yaw = tensor[i, t, 3]
            # vx and vy not used for drawing here
            length = tensor[i, t, 6]
            width = tensor[i, t, 7]
            # Calculate yaw angle (vehicle heading) in radians
            yaw = np.arctan2(sin_yaw, cos_yaw)
            yaw_deg = np.degrees(yaw)

            # Calculate bbox drawing parameters:
            # matplotlib.patches.Rectangle requires bottom-left corner coordinates,
            # while vehicle state gives (x, y) as center point, so conversion is needed:
            half_length = length / 2
            half_width = width / 2
            # According to rotated rectangle formula:
            # bottom_left = center - [half_length*cos(yaw) - half_width*sin(yaw), half_length*sin(yaw) + half_width*cos(yaw)]
            bottom_left_x = x - (half_length * np.cos(yaw) - half_width * np.sin(yaw))
            bottom_left_y = y - (half_length * np.sin(yaw) + half_width * np.cos(yaw))
            
            # Create rectangle patch representing vehicle bbox (no fill, only border)
            rect = patches.Rectangle(
                (bottom_left_x, bottom_left_y), 
                length, width, 
                angle=yaw_deg, 
                edgecolor='red', 
                facecolor='none', 
                lw=2
            )
            ax.add_patch(rect)
            # Draw vehicle center point for easy observation of vehicle position
            ax.plot(x, y, 'bo')
        
        # Convert current plot to image frame
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(image)
        plt.close(fig)
    
    # Generate GIF animation using imageio
    imageio.mimsave(output_path, frames, fps=fps)


def visualize_scene_tensor_global(scene_tensor, local_to_global, center, global_offset, output_dir=None, output_filename="original_scene_global.gif", fps=2):
    """
    Convert decoded scene_tensor from local to global coordinate system for visualization and generate GIF animation.

    Args:
        scene_tensor: Decoded SceneTensor object containing:
            - tensor: numpy array, shape (NA, 21, 8), vehicle states across 21 timesteps,
                      dimensions: x, y, cos(yaw), sin(yaw), vx, vy, length, width
            - validity: numpy array, shape (NA, 21), indicates if vehicle is valid at each timestep
        local_to_global: 3×3 numpy array, homogeneous transformation matrix from local to global coordinates
        center: Global coordinate system center reference object, must contain heading attribute (in radians) for vehicle orientation adjustment
        global_offset: numpy array, shape (2,), x, y offset in global coordinate system
        output_dir: Output directory path, if None, use current working directory
        output_filename: Output GIF filename, default "scene_global.gif"
        fps: GIF frame rate, default 2 frames per second
    """

    # Construct full output path
    if output_dir is None:
        output_path = output_filename
    else:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, output_filename)

    # Get original tensor and validity information (tensor data is in local coordinates)
    tensor = decode_scene_tensor(scene_tensor.tensor)      # shape: (NA, 21, 8)
    validity = scene_tensor.validity  # shape: (NA, 21)
    num_vehicles, num_timesteps, _ = tensor.shape

    # Coordinate transformation
    # 1. Position transformation: apply homogeneous coordinate transformation to x,y in tensor (shape: (NA, T, 2))
    xy_local = tensor[:, :, 0:2]  # local coordinates (x, y)
    ones = np.ones((num_vehicles, num_timesteps, 1))
    xy_local_h = np.concatenate([xy_local, ones], axis=-1)  # (NA, T, 3)
    # Use np.einsum to apply local_to_global transformation to each point
    xy_global_h = np.einsum('ij,ntj->nti', local_to_global, xy_local_h)
    xy_global = xy_global_h[:, :, :2]  # Extract transformed (x, y)
    # Add global offset
    xy_global = xy_global + global_offset  # broadcast offset (2,)

    # 2. Orientation transformation: local yaw needs to add center.heading
    local_yaw = np.arctan2(tensor[:, :, 3], tensor[:, :, 2])  # shape: (NA, T)
    global_yaw = local_yaw + center.heading
    global_cos = np.cos(global_yaw)
    global_sin = np.sin(global_yaw)

    # 3. Velocity transformation (optional): only transform rotation part (ignore translation)
    local_vel = tensor[:, :, 4:6]  # (NA, T, 2)
    # Rotation matrix given by center.heading
    ch = center.heading
    rot = np.array([[np.cos(ch), -np.sin(ch)],
                    [np.sin(ch),  np.cos(ch)]])
    global_vel = np.einsum('ij,ntj->nti', rot, local_vel)

    # Construct transformed global_tensor
    global_tensor = tensor.copy()
    global_tensor[:, :, 0:2] = xy_global     # Update center position
    global_tensor[:, :, 2] = global_cos      # Update cos(yaw)
    global_tensor[:, :, 3] = global_sin      # Update sin(yaw)
    global_tensor[:, :, 4:6] = global_vel     # Update velocity

    # Visualization
    # Calculate drawing range based on global data
    all_x = global_tensor[:, :, 0]
    all_y = global_tensor[:, :, 1]
    margin = 10
    x_min, x_max = np.min(all_x) - margin, np.max(all_x) + margin
    y_min, y_max = np.min(all_y) - margin, np.max(all_y) + margin

    frames = []

    for t in range(num_timesteps):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal')
        ax.set_title(f"Global Time step {t}")

        for i in range(num_vehicles):
            if validity[i, t] < 0.5:
                continue
            # Extract transformed global vehicle state
            x = global_tensor[i, t, 0]
            y = global_tensor[i, t, 1]
            cos_yaw = global_tensor[i, t, 2]
            sin_yaw = global_tensor[i, t, 3]
            length = global_tensor[i, t, 6]
            width = global_tensor[i, t, 7]
            yaw = np.arctan2(sin_yaw, cos_yaw)
            yaw_deg = np.degrees(yaw)

            half_length = length / 2
            half_width = width / 2
            # Calculate bottom-left corner coordinates (since Rectangle uses bottom-left as anchor point)
            bottom_left_x = x - (half_length * np.cos(yaw) - half_width * np.sin(yaw))
            bottom_left_y = y - (half_length * np.sin(yaw) + half_width * np.cos(yaw))
            
            # Set colors based on vehicle type: ego (index 0) vs other vehicles
            if i == 0:  # Ego vehicle
                edge_color = 'blue'  # Special color for ego vehicle
                center_color = 'go'   # blue dot for ego center
            else:  # Other vehicles
                edge_color = 'red'    # Red for other vehicles
                center_color = 'ro'   # Red dot for other vehicle centers
            
            rect = patches.Rectangle(
                (bottom_left_x, bottom_left_y), 
                length, width, 
                angle=yaw_deg, 
                edgecolor=edge_color, 
                facecolor='none', 
                lw=2
            )
            ax.add_patch(rect)
            ax.plot(x, y, center_color)  # Draw vehicle center with appropriate color

        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(image)
        plt.close(fig)

    imageio.mimsave(output_path, frames, fps=fps)


def visualize_scene_template(scene_template, output_dir=None, output_filename="scene_template.gif", fps=2):
    """
    Visualize scenes in scene_template as GIF animation.
    
    Args:
        scene_template: Scene template dictionary containing frames and metadata
        output_dir: Output directory path, if None, use current working directory
        output_filename: Output GIF filename, default "scene_template.gif"
        fps: GIF frame rate, default 2 frames per second
    
    Input scene_template format example:
    
    scene_template = {
        "scene_metadata": {
            "log_name": "nuplan log name",
            "map_name": "nuplan map/city name, e.g. us-nv-las-vegas-strip",
            "initial_token": "The token I gave to you",
        },
        "frames": [
            {
                "token": <lidar_pc token>,
                "ego_status": {
                                    "ego_pose": np.array([x, y, heading]),  # Global coordinates, heading in radians
                "ego_velocity": np.array([vx, vy]),       # Global coordinates
                "ego_acceleration": np.array([ax, ay]),   # Global coordinates (can be set to 0)
                },
                "annotations": {
                    "boxes": np.array([   # Each row represents a target vehicle bbox, [x, y, z, l, w, h, heading]
                        [x, y, z, l, w, h, heading],
                        ...
                    ]),
                    "velocity_3d": np.array([   # Each row corresponds to a target vehicle velocity, [vx, vy, vz] (vz set to 0)
                        [vx, vy, vz],
                        ...
                    ]),
                    "names": [ "vehicle", ... ],
                    "track_tokens": [ token, ... ]
                }
            },
            ...
        ]
    }
    
    All coordinate information is in global coordinate system.
    """
    
    # Construct full output path
    if output_dir is None:
        output_path = output_filename
    else:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, output_filename)
    
    frames = scene_template["frames"]

    # Calculate global drawing range (extract x,y range from ego and all vehicle bboxes)
    all_x = []
    all_y = []
    for frame in frames:
        # Ego position
        ego_pose = frame["ego_status"]["ego_pose"]
        all_x.append(ego_pose[0])
        all_y.append(ego_pose[1])
        # Target vehicle bboxes for each frame
        boxes = frame["annotations"]["boxes"]
        if boxes.size > 0:
            # boxes is 2D array (N,7), take columns 0 and 1
            all_x.extend(boxes[:, 0])
            all_y.extend(boxes[:, 1])
    margin = 10
    x_min = min(all_x) - margin
    x_max = max(all_x) + margin
    y_min = min(all_y) - margin
    y_max = max(all_y) + margin

    gif_frames = []
    for idx, frame in enumerate(frames):
        fig, ax = plt.subplots(figsize=(8,8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_title(f"Frame {idx}")

        # Draw ego vehicle
        ego_status = frame["ego_status"]
        ego_pose = ego_status["ego_pose"]  # [x, y, heading]
        ego_x, ego_y, ego_heading = ego_pose
        ego_vel = ego_status["ego_velocity"]
        
        # Assume ego vehicle size is unknown, use default size (4,2) m to draw ego vehicle
        ego_length = 4.0
        ego_width = 2.0
        half_length = ego_length / 2.0
        half_width = ego_width / 2.0
        # Calculate bottom-left corner coordinates based on center coordinates and rotation angle
        ego_bl_x = ego_x - (half_length * np.cos(ego_heading) - half_width * np.sin(ego_heading))
        ego_bl_y = ego_y - (half_length * np.sin(ego_heading) + half_width * np.cos(ego_heading))
        rect_ego = patches.Rectangle((ego_bl_x, ego_bl_y), ego_length, ego_width, 
                                     angle=np.degrees(ego_heading), 
                                     edgecolor="blue", facecolor="none", lw=2, label="ego")
        ax.add_patch(rect_ego)
        ax.plot(ego_x, ego_y, "bo")  # Ego center point

        # Draw ego velocity vector (as arrow)
        ax.arrow(ego_x, ego_y, ego_vel[0], ego_vel[1],
                 head_width=0.5, head_length=0.5, fc="blue", ec="blue")

        # Draw other vehicles
        ann = frame["annotations"]
        boxes = ann["boxes"]
        velocities = ann["velocity_3d"]
        # Draw bbox for each target vehicle
        if boxes.size > 0:
            for i in range(boxes.shape[0]):
                x, y, z, l, w, h, heading = boxes[i]
                half_l = l / 2.0
                half_w = w / 2.0
                # Calculate bottom-left corner
                bl_x = x - (half_l * np.cos(heading) - half_w * np.sin(heading))
                bl_y = y - (half_l * np.sin(heading) + half_w * np.cos(heading))
                rect = patches.Rectangle((bl_x, bl_y), l, w, 
                                         angle=np.degrees(heading),
                                         edgecolor="red", facecolor="none", lw=2)
                ax.add_patch(rect)
                ax.plot(x, y, "ro")
                # Draw velocity vector (red arrow)
                vx, vy, vz = velocities[i]
                ax.arrow(x, y, vx, vy, head_width=0.5, head_length=0.5, fc="red", ec="red")
        
        # Draw current frame's lidar_pc token as title supplement (optional)
        ax.text(x_min + 5, y_max - 5, f"Token: {frame['token']}", color="black", fontsize=12)
        
        # Convert current frame to image
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        gif_frames.append(image)
        plt.close(fig)
    
    # Generate GIF animation
    imageio.mimsave(output_path, gif_frames, fps=fps)


def visualize_scenario_description(scenario_description, output_dir=None, output_filename="scenario_description.gif", fps=2):
    """
    Visualize scenario description as GIF animation.
    
    Args:
        scenario_description: Scenario description dictionary containing object tracks and metadata
        output_dir: Output directory path, if None, use current working directory
        output_filename: Output GIF filename, default "scenario_description.gif"
        fps: GIF frame rate, default 2 frames per second
    
    Input scenario_description format:
    {
        "scenario_id": {
            "id": str,
            "log_length": int,
            "metadata": {
                "nuplan_lidar_pc_tokens": [str, ...],
                "total_frames": int,
                ...
            },
            "object_track": {
                "ego": {
                    "type": "VEHICLE",
                    "state": {
                        "position": np.array([[x,y,z], ...]),     # Shape: (total_frames, 3)
                        "heading": np.array([h, ...]),            # Shape: (total_frames,)
                        "velocity": np.array([[vx,vy], ...]),     # Shape: (total_frames, 2)
                        "valid": np.array([1.0, ...]),            # Shape: (total_frames,)
                        "length": np.array([l, ...]),             # Shape: (total_frames,)
                        "width": np.array([w, ...]),              # Shape: (total_frames,)
                        "height": np.array([h, ...]),             # Shape: (total_frames,)
                    },
                    "metadata": {
                        "type": "VEHICLE",
                        "track_length": total_frames,
                        "object_id": "ego",
                        "nuplan_type": "ego"
                    }
                },
                # ... other agents with same structure
            },
            ...
        }
    }
    """
    
    # Extract scenario data (assume scenario_description is a dict with one key - scenario_id)
    scenario_id = list(scenario_description.keys())[0]
    scenario_data = scenario_description[scenario_id]
    
    # Construct full output path
    if output_dir is None:
        output_path = output_filename
    else:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, output_filename)
    
    # Get basic info
    total_frames = scenario_data["metadata"]["total_frames"]
    lidar_tokens = scenario_data["metadata"]["nuplan_lidar_pc_tokens"]
    object_tracks = scenario_data["object_track"]
    
    # Calculate global drawing range from all tracks
    all_x = []
    all_y = []
    
    for track_id, track_data in object_tracks.items():
        state = track_data["state"]
        valid = state["valid"]
        positions = state["position"]
        
        # Only use valid positions
        valid_mask = valid >= 0.5
        if np.any(valid_mask):
            valid_positions = positions[valid_mask]
            all_x.extend(valid_positions[:, 0])
            all_y.extend(valid_positions[:, 1])
    
    if len(all_x) > 0 and len(all_y) > 0:
        margin = 10
        x_min = min(all_x) - margin
        x_max = max(all_x) + margin
        y_min = min(all_y) - margin
        y_max = max(all_y) + margin
    else:
        # Default range if no valid data
        x_min, x_max, y_min, y_max = -50, 50, -50, 50

    gif_frames = []
    
    # Generate frames
    for frame_idx in range(total_frames):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_title(f"Frame {frame_idx}")

        # Draw each track for current frame
        for track_id, track_data in object_tracks.items():
            state = track_data["state"]
            
            # Check if track is valid at current frame
            if frame_idx >= len(state["valid"]) or state["valid"][frame_idx] < 0.5:
                continue
            
            # Get track info for current frame
            position = state["position"][frame_idx]  # [x, y, z]
            heading = state["heading"][frame_idx]
            velocity = state["velocity"][frame_idx]  # [vx, vy]
            
            # Get vehicle dimensions
            if "length" in state and frame_idx < len(state["length"]):
                length = state["length"][frame_idx]
                if hasattr(length, '__len__') and len(length) > 0:
                    length = length[0]  # Extract from array if needed
            else:
                length = 4.0  # Default length
                
            if "width" in state and frame_idx < len(state["width"]):
                width = state["width"][frame_idx]
                if hasattr(width, '__len__') and len(width) > 0:
                    width = width[0]  # Extract from array if needed
            else:
                width = 2.0  # Default width
            
            x, y = position[0], position[1]
            
            # Set colors based on track type
            if track_id == "ego":
                color = "blue"
                label = "ego"
            else:
                color = "red"
                label = "other"
            
            # Draw vehicle bounding box
            half_length = length / 2.0
            half_width = width / 2.0
            
            # Calculate bottom-left corner coordinates
            bl_x = x - (half_length * np.cos(heading) - half_width * np.sin(heading))
            bl_y = y - (half_length * np.sin(heading) + half_width * np.cos(heading))
            
            rect = patches.Rectangle((bl_x, bl_y), length, width, 
                                   angle=np.degrees(heading), 
                                   edgecolor=color, facecolor="none", lw=2)
            ax.add_patch(rect)
            
            # Draw center point
            ax.plot(x, y, color[0] + "o")  # 'bo' for blue, 'ro' for red
            
            # Draw velocity vector as arrow
            if len(velocity) >= 2:
                ax.arrow(x, y, velocity[0], velocity[1],
                        head_width=0.5, head_length=0.5, fc=color, ec=color)
        
        # Add frame info
        if frame_idx < len(lidar_tokens):
            ax.text(x_min + 5, y_max - 5, f"Token: {lidar_tokens[frame_idx]}", 
                   color="black", fontsize=10)
        
        # Convert current frame to image
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        gif_frames.append(image)
        plt.close(fig)
    
    # Generate GIF animation
    imageio.mimsave(output_path, gif_frames, fps=fps)