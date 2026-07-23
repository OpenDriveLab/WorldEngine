# SceneGen

## Getting Started

- [Installation](docs/install.md)
- [Prepare Dataset](docs/prepare_dataset.md)
- [Train and Eval](docs/train_eval.md)

## FAQs and Issues

- `Yunsong:` I modified the `run_training.py` within `third_party/nuplan_devkit` to freeze parameters apart from *Diffusion-Forcing*, you may need to modify the codes if you want to do so.

- `Yuhang:` Using "post-optimization" requires installing some packages that are not compatible with the original Nexus environment. requirements_nexus.txt is the environment I configured for normal use for reference

- `Yuhang:` You can generate new adversarial scenarios by running "./scripts/generation_general/pipeline_w/wo_opt.py"

  