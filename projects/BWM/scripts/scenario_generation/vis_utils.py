import cv2
from matplotlib import pyplot as plt
import numpy as np

from nuplan_extent.planning.training.callbacks.utils.visualization_utils import (
    draw_bev_bboxes,
)
from nuplan_extent.planning.training.preprocessing.feature_builders.nexus_feature_builder import (
    SceneTensor,
    unnormalize_roadgraph,
)


def visualize_roadgraph(
    scene_tensor: SceneTensor, canvas: np.ndarray, pixel_size: float, canvas_size: int
):
    if len(scene_tensor.road_graph.shape) == 4:
        assert (
            scene_tensor.road_graph.shape[0] == 1
        ), "We assume we only have one sample to visualize"
    else:
        assert len(scene_tensor.road_graph.shape) == 3
        scene_tensor.road_graph = scene_tensor.road_graph.unsqueeze(0)
        scene_tensor.road_graph_validity = scene_tensor.road_graph_validity.unsqueeze(0)

    batch_idx = 0
    rg = scene_tensor.road_graph
    rg = unnormalize_roadgraph(rg.cpu())
    rgv = scene_tensor.road_graph_validity.cpu()
    rg_pixels = rg[..., :2] / pixel_size + canvas_size / 2

    rg_pixels_valid = rgv[..., :2]  # b, n_lanes, n_points, n_dim

    for line_idx in range(len(rg_pixels[batch_idx])):
        if not rg_pixels_valid[batch_idx, line_idx].any():
            continue

        points = rg_pixels[
            batch_idx,
            line_idx,
            rg_pixels_valid[batch_idx, line_idx].all(axis=-1),
        ].numpy()

        canvas = cv2.polylines(
            canvas,
            [points.astype(np.int32)],
            isClosed=False,
            color=(255, 255, 255),
            thickness=1,
        )

    return canvas


def visualize_agents(
    scene_tensor: SceneTensor, canvas: np.ndarray, pixel_size: float, canvas_size: int
):
    if len(scene_tensor.tensor.shape) == 4:
        assert (
            scene_tensor.tensor.shape[0] == 1
        ), "We assume we only have one sample to visualize"
    else:
        assert len(scene_tensor.tensor.shape) == 3
        scene_tensor.tensor = scene_tensor.tensor.unsqueeze(0)
        scene_tensor.validity = scene_tensor.validity.unsqueeze(0)

    valid_mask = scene_tensor.validity
    st = decode_scene_tensor(scene_tensor.tensor.cpu().numpy())
    batch_idx = 0
    _, n_agents, n_timestamps = scene_tensor.validity.shape
    colors = plt.cm.rainbow(np.linspace(0, 1, 12))

    print(n_agents)
    for agent_idx in range(n_agents):
        # get color from the colormap
        color = colors[int(agent_idx) % len(colors)]
        for t_ in range(n_timestamps):
            if not valid_mask[batch_idx, agent_idx, t_]:
                continue

            x, y = st[batch_idx, agent_idx, t_, :2] / pixel_size + canvas_size / 2
            l, w = st[batch_idx, agent_idx, t_, [4, 5]] / pixel_size

            cosh = st[batch_idx, agent_idx, t_, 2]
            sinh = st[batch_idx, agent_idx, t_, 3]
            heading = np.arctan2(sinh, cosh)
            is_ego = agent_idx == 0

            canvas = draw_bev_bboxes(
                [
                    x,
                    y,
                    w,
                    l,
                    heading + np.pi / 2,
                ],  # plotting func has bad wierd coordinate system
                canvas,
                color=color * 255,
                fill=is_ego,
                l_shift=-1.461 if is_ego else 0.0,
            )

    return canvas
