# Behavior World Model Usage Guide

Behavior World Model (BWM) expands selected nuPlan scenes into behaviorally
varied scenarios for SimEngine. The public BWM module is inference-only:
users load the provided checkpoint, generate validated scenario candidates,
and explicitly publish them in the SimEngine scenario format.

Run all commands below from the WorldEngine repository root.

## Prerequisites

Create the `bwm` environment by following the
[Installation Guide](installation.md#environment-3-behavior-world-model-bwm).
Then activate it:

```bash
conda activate bwm
```

BWM uses data shared with the other WorldEngine modules. The default
configuration expects:

```text
data/
├── alg_engine/
│   └── ckpts/
│       └── nuplan.ckpt
├── raw/
│   ├── nuplan/
│   │   └── dataset/
│   │       ├── maps/
│   │       └── nuplan-v1.1/
│   │           ├── trainval/
│   │           └── sensor_blobs/
│   └── openscene-v1.1/
│       └── meta_datas/
│           ├── trainval/
│           └── test/
└── sim_engine/
    └── assets/
        └── navtrain/
            └── assets/
                └── <log-name>-<lidar-token>/
                    └── video_scene_dict.pkl
```

See [Data Organization](data_organization.md) for the complete repository
layout. If your data lives elsewhere, override the corresponding paths in
your BWM scenario YAML. Relative paths are resolved against the WorldEngine
repository root.

## Configuration Model

BWM uses two configuration layers:

1. `projects/BWM/configs/default.yaml` owns model, runtime, data, staging, and
   publication defaults.
2. A file under `projects/BWM/configs/scenarios/` identifies one generation
   job and references an AlgEngine SceneFilter YAML.

The SceneFilter remains the single source of truth for scene membership. It
provides `log_names` and/or `tokens`; do not duplicate those lists in the BWM
scenario YAML.

Base-scene selection applies these rules:

| SceneFilter selection | Eligible scenes |
|-----------------------|-----------------|
| Both `log_names` and `tokens` | The log and token must each belong to their respective list. |
| Only `log_names` | Scenes belonging to those logs. |
| Only `tokens` | Scenes with those tokens. |
| Either list explicitly set to `[]` | No scenes. |
| Both fields omitted or `null` | Configuration error. |

An omitted or `null` field imposes no restriction on that field. The lists
are independent allowlists, not pairs matched by list position. A selected
scene must have `<log-name>-<lidar-token>/video_scene_dict.pkl` under
`digitaltwin_data_root`; scenes without this asset are skipped. Existing
canonical staging outputs are also skipped during generation.

The included scenario config is:

```yaml
# projects/BWM/configs/scenarios/navtrain_50pct_ep_1pct.yaml
scenario_name: navtrain_50pct_ep_1pct
data_type: navtrain_ep_per1
scene_filter_path: projects/AlgEngine/configs/navsim_splits/navtrain_split/e2e_vadv2_50pct_rare/navtrain_50pct_ep_1pct.yaml
```

To create a new generation job, add a similarly small file:

```yaml
# projects/BWM/configs/scenarios/my_scenario.yaml
scenario_name: my_scenario
data_type: navtrain
scene_filter_path: projects/AlgEngine/configs/path/to/my_scene_filter.yaml
```

Use a safe, unique `scenario_name`. It becomes both the staging directory
name and the published SimEngine scenario directory name.

Common paths that may be overridden are:

```yaml
checkpoint: data/alg_engine/ckpts/nuplan.ckpt
digitaltwin_data_root: data/sim_engine/assets/navtrain/assets
openscene_data_root: data/raw/openscene-v1.1

scenario_builder:
  data_root: data/raw/nuplan/dataset/nuplan-v1.1/trainval
  map_root: data/raw/nuplan/dataset/maps
  sensor_root: data/raw/nuplan/dataset/nuplan-v1.1/sensor_blobs
```

## Validate Before Generation

Always validate a new config first:

```bash
scripts/run_bwm.sh validate \
  --config projects/BWM/configs/scenarios/my_scenario.yaml
```

Validation composes both configuration layers, loads the referenced
SceneFilter, anchors repository-relative paths, checks required runtime
inputs, and reports the selected log/token counts. A valid configuration
ends with:

```text
runtime_unset: none
```

Validation does not load the model or generate files.

## Generate Scenarios

Start generation with the same config:

```bash
scripts/run_bwm.sh generate \
  --config projects/BWM/configs/scenarios/my_scenario.yaml
```

The default staging layout is:

```text
projects/BWM/outputs/
└── my_scenario/
    └── <source>/
        ├── <source>.pkl
        └── generated visualizations
```

Each canonical source file must use the exact
`<source>/<source>.pkl` layout. Visualizations and other files in the source
directory are not publication inputs.

Generation applies several quality gates before accepting a candidate,
including agent temporal validity, dynamic-vehicle movement and proximity,
trajectory validity, no-collision (NC), and drivable-area compliance (DAC).
Only accepted scenarios are written to the canonical source pickle.
See [BWM Scene Quality Filtering](bwm_scene_filtering.md) for the detailed
stage-by-stage rules and current thresholds.

## Publish for SimEngine

Generation and publication are separate operations. Publish only after
reviewing the staging output:

```bash
scripts/run_bwm.sh publish \
  --config projects/BWM/configs/scenarios/my_scenario.yaml
```

The publisher discovers immediate canonical source files, validates their
pickle mappings and required SimEngine fields, rejects duplicate scenario
IDs, and writes:

```text
data/sim_engine/scenarios/augmented/
└── my_scenario/
    └── all_scenarios.pkl
```

Publication is atomic and refuses to replace an existing
`all_scenarios.pkl` by default. To intentionally replace it:

```bash
scripts/run_bwm.sh publish \
  --config projects/BWM/configs/scenarios/my_scenario.yaml \
  --overwrite
```

The destination pickle is a mapping from scenario ID to scenario
description. It can be loaded with standard Python:

```python
import pickle
from pathlib import Path

path = Path(
    "data/sim_engine/scenarios/augmented/"
    "my_scenario/all_scenarios.pkl"
)
with path.open("rb") as stream:
    scenarios = pickle.load(stream)

print(f"Loaded {len(scenarios)} BWM scenarios")
```

## Output Contract

Every published scenario contains the fields required by SimEngine:

```text
id, name, token, dataset, map, log_length, sample_rate, base_timestamp,
metadata, cameras, lidar, object_track, sdc_id, map_features,
dynamic_map_states
```

The top-level mapping key must match the scenario's `id` and `name`. BWM
outputs use the dataset identifier `bwm.nuplan`.

DAC uses the complete nuPlan `DRIVABLE_AREA` stored as GeoJSON in
`metadata.drivable_area`, including road segments, intersections, generic
drivable areas, and car parks. It includes whole polygons intersecting the
500 m query window around the scene origin and preserves polygon holes.
The geometry uses global coordinates; the metric converter applies
`metadata.old_origin_in_current_coordinate` to align it with local tracks.
The existing lane topology in `map_features` remains unchanged. Empty or
invalid native geometry raises an error during export or evaluation.

Older scene PKLs without this metadata still use the legacy lane-polygon
fallback, which can omit valid areas such as parts of intersections.
Regenerate them under a new `scenario_name` and then publish to use the
corrected DAC geometry. Generation skips existing canonical source files;
republishing alone does not recompute their trajectories or metadata.

## Troubleshooting

### Missing layered runtime paths

Run `validate` and inspect every reported path. The default checkpoint,
NuPlan, OpenScene, and DigitalTwin inputs must exist before generation.

### No canonical staging source files found

Confirm that generation produced:

```text
projects/BWM/outputs/<scenario_name>/<source>/<source>.pkl
```

The publisher intentionally ignores arbitrary nested or differently named
pickle files.

### Published scenario file already exists

The publisher does not silently overwrite SimEngine inputs. Review the
existing file, then pass `--overwrite` only if replacement is intentional.

### Duplicate scenario ID

Two staging source files own the same scenario ID. Fix the generation output
or scenario naming; the publisher will not choose one silently.

### CUDA out of memory

Generation catches CUDA OOM per task and stops that task early. Free GPU
memory and retry; do not publish a partial staging directory until its
contents have been reviewed.
