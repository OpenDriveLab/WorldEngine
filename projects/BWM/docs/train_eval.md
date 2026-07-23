# Training and Evaluation Guide


## set dataset parameters before training or evaluation
set dataset parameters in `nuplan_extent/planning/script/config/common_cfg/gump.yaml`
To train on Nuplan dataset:
```yaml
    dataset: 'nuplan'
    num_past_steps: 12
    past_time_horizon: 6.0 # training
```
to run simulation on Nuplan Dataset
```yaml
    dataset: 'nuplan'
    num_past_steps: 2
    past_time_horizon: 1.0 # simulation
```


## Version 1.1

### Training

To train on the Nuplan Dataset version 1.1, execute the following command:

```bash
sh scripts/training/train_nuplan_model_1_1.sh
```

## Evaluation (not assessed yet)


## Checkpoints

We provide several checkpoints for model reproduction. To use a checkpoint, download it and replace the checkpoint path in the bash script:

```bash
+checkpoint.ckpt_path=PATH_TO_CHECKPOINT \
+checkpoint.strict=True \
```

### Checkpoint List
We provided the following CKPT:
| Model         | Version | Dataset | Config                                                                                      | Checkpoint                                                                                   |
|---------------|---------|---------|---------------------------------------------------------------------------------------------|---------------------------------------------------------------------------                                                                                     |
| Llama3-Small  | v1.1    | NuPlan  | [config](../nuplan_extent/planning/script/config/common/model/gump_nuplan_lamma_sm_v1_1.yaml)| [Google Cloud](https://storage.googleapis.com/93935945854-us-central1-blueprint-config/epoch_llama_sm.ckpt) |

## TensorBoard Visualization

The visualization is automatically handled by TensorBoard. To visualize your training progress, use the following command:

```bash
tensorboard --logdir='${SAVE_DIR}/${EXPERIMENT}'
```
