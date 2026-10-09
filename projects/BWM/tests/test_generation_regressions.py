"""Exercise scene changes, sampled goals, and incomplete tracks on CPU."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "projects/BWM"))
    monkeypatch.syspath_prepend(str(root / "projects/BWM/scripts/generation_general"))
    return SimpleNamespace(
        generator=importlib.import_module("processors.scene_generator_v2"),
        features=importlib.import_module(
            "nuplan_extent.planning.training.preprocessing.features.scene_tensor"
        ),
        diffusion=importlib.import_module(
            "nuplan_extent.planning.training.modeling.models.diffusion.scenediffusion_with_opt"
        ),
    )


def make_trajectories(n_agents=2):
    trajectory = torch.zeros(n_agents, 21, 8)
    trajectory[..., 2] = 1
    trajectory[..., 4] = 10
    trajectory[..., 6:] = torch.tensor([4.5, 2.0])
    trajectory[..., 0] = torch.arange(21) * 5.0
    return trajectory


@pytest.mark.parametrize("second_scene", ["translated_and_rotated", "empty_map", "larger_batch"])
def test_routes_follow_each_sample_input(modules, monkeypatch, second_scene):
    monkeypatch.delenv("EXTRAPOLATE", raising=False)
    monkeypatch.delenv("GT_REPLACE", raising=False)
    diffuser = modules.diffusion.simpleDiffusion(torch.nn.Identity(), steps=3)
    route_builds = []
    solve_routes = []
    compute_routes = diffuser.compute_routes_tensor

    def count_route_builds(features):
        route_builds.append(features)
        compute_routes(features)

    def solve(z_t, **kwargs):
        solve_routes.append(diffuser.routes_tensor.clone())
        return z_t

    def sampling_step(features, scene_tensor, z_t, keep_mask, *args, **kwargs):
        result = diffuser.optimization_constrain(
            features, scene_tensor.clone(), keep_mask, features.validity,
            optimization=True, forward_simulation=False,
        )
        return result, result, result

    # Keep the real sample loop and route builder; omit neural inference and IPOPT.
    monkeypatch.setattr(diffuser, "compute_routes_tensor", count_route_builds)
    monkeypatch.setattr(diffuser, "scene_nlp_optimization", solve)
    monkeypatch.setattr(diffuser, "sampler_step", sampling_step)

    def run_sample(start, end, batch=1, empty=False):
        tensor = modules.features.encode_scene_tensor(make_trajectories(1)).unsqueeze(0).repeat(batch, 1, 1, 1)
        road = torch.zeros(batch, 1, 21, 7)
        for axis in range(2):
            road[:, 0, :, axis] = torch.linspace(start[axis], end[axis], 21) / 104.0
        road[..., 2] = 1
        road_validity = torch.zeros_like(road) if empty else torch.ones_like(road)
        features = modules.features.SceneTensor(tensor, torch.ones(batch, 1, 21), road, road_validity)
        diffuser.sample(features, tensor, features.validity, torch.ones_like(tensor), None)

    run_sample((0, 0), (10, 0))
    assert len(route_builds) == 1
    torch.testing.assert_close(diffuser.routes_tensor[0, 0, -1, :2], torch.tensor([10.0, 0.0]))

    empty = second_scene == "empty_map"
    batch = 2 if second_scene == "larger_batch" else 1
    run_sample((20, 0), (20, 10), batch=batch, empty=empty)
    assert len(route_builds) == 2
    assert len(solve_routes) > len(route_builds)  # Reuse routes within each sample.
    assert diffuser.routes_tensor.shape[0] == batch
    if empty:
        assert not diffuser.routes_mask.any()
    else:
        for b in range(batch):
            assert diffuser.routes_mask[b, 0]
            torch.testing.assert_close(diffuser.routes_tensor[b, 0, 0, :2], torch.tensor([20.0, 0.0]))
            torch.testing.assert_close(diffuser.routes_tensor[b, 0, -1, :2], torch.tensor([20.0, 10.0]))


@pytest.mark.parametrize(
    "points, tangent",
    [
        ([(100, 0), (120, 5), (140, 5)], (20, 5)),
        ([(0, 0), (100, 0), (120, 10)], (20, 10)),
        ([(0, -10), (80, -10), (100, 0)], (20, 10)),
    ],
    ids=["first_point", "interior_point", "last_point"],
)
def test_goal_is_the_selected_sector_point(modules, points, tangent):
    trajectory = make_trajectories()
    trajectory[0, :, 0] = -100  # Keep ego's endpoint outside the goal sector.
    road = torch.zeros(1, len(points) * 2, 7)
    road[0, :, :2] = torch.tensor(points).repeat_interleave(2, dim=0) / 104.0
    encoded = modules.features.encode_scene_tensor(trajectory)
    goal, valid = modules.generator.get_goal_point(encoded, road, torch.ones(2, 21))
    actual = modules.features.decode_scene_tensor(goal)

    # At frame 4 the car is at x=20 m, moving east at 10 m/s. Only x=100
    # falls in the 7-9 second sector, regardless of its index in the polyline.
    assert valid == 1
    torch.testing.assert_close(actual[:2], torch.tensor([100.0, 0.0]))
    direction = torch.tensor(tangent, dtype=torch.float32)
    direction /= direction.norm()
    torch.testing.assert_close(actual[2:4], direction)
    torch.testing.assert_close(actual[4:6], 10 * direction)
    torch.testing.assert_close(actual[6:], trajectory[1, 4, 6:])


@pytest.mark.parametrize("empty_map", [False, True])
def test_goal_fallback_preserves_last_valid_state(modules, empty_map):
    trajectory = make_trajectories()
    trajectory[1, 11:] = 0
    validity = torch.ones(2, 21)
    validity[1, 11:] = 0
    road = torch.zeros(1, 21, 7)
    if not empty_map:
        road[..., 0] = -100 / 104.0
    goal, valid = modules.generator.get_goal_point(
        modules.features.encode_scene_tensor(trajectory), road, validity,
    )
    assert valid == 0
    torch.testing.assert_close(modules.features.decode_scene_tensor(goal), trajectory[1, 10])


@pytest.mark.parametrize("has_complete_car", [False, True])
def test_missing_final_frame_remains_invalid_and_in_log_replay(modules, has_complete_car):
    trajectory = make_trajectories(3 if has_complete_car else 2)
    trajectory[1, :, 0] += 10
    trajectory[1, 11:] = 0
    if has_complete_car:
        trajectory[2, :, 0] += 5
    validity = torch.ones(trajectory.shape[:2])
    validity[1, 11:] = 0
    features = modules.features.SceneTensor(
        modules.features.encode_scene_tensor(trajectory), validity,
        torch.zeros(1, 21, 7), torch.zeros(1, 21, 7),
    )
    wrapper = SimpleNamespace(
        scene_tensor=features,
        idx2token=["ego", "disappearing-car"] + (["complete-car"] if has_complete_car else []),
        agent_type=["vehicle"] * len(trajectory),
    )
    original_tensor = features.tensor.clone()
    original_validity = validity.clone()
    info = modules.generator.create_goal_conditional_copy_mask(wrapper)

    torch.testing.assert_close(features.validity, original_validity)
    torch.testing.assert_close(features.tensor[1], original_tensor[1])
    assert info["scenario_valid"] == has_complete_car
    if has_complete_car:
        assert info["attack_agent_token"] == "complete-car"
        assert info["task_mask"][1].all()
        for agent in (0, 2):
            assert info["task_mask"][agent, :5].all()
            assert not info["task_mask"][agent, 5:-1].any()
            assert info["task_mask"][agent, -1].all()
            torch.testing.assert_close(features.tensor[agent, :-1], original_tensor[agent, :-1])
            torch.testing.assert_close(features.tensor[agent, -1, 2:], original_tensor[agent, -1, 2:])
            assert not torch.equal(features.tensor[agent, -1, :2], original_tensor[agent, -1, :2])
    else:
        assert info["attack_agent_token"] is None
        torch.testing.assert_close(features.tensor, original_tensor)
