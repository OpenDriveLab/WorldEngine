# BWM 场景质量过滤机制 / Scene Quality Filtering Mechanism

> 本文档描述 `pipeline_w_opt.py` 生成路径上，对扩散模型产生的候选场景所施加的多级级联过滤规则。  
> This document describes the multi-stage cascaded filtering rules applied to candidate scenes produced by the diffusion model in `pipeline_w_opt.py`.

For the end-to-end public workflow, see the
[BWM Usage Guide](bwm_usage.md).

---

## 中文版

在对抗场景生成流程中，本系统采用多级级联过滤策略，对每一轮扩散模型推理产生的候选场景进行严格筛选，确保最终保留的场景同时满足物理可信性与行为合理性约束。各过滤阶段按执行顺序如下所述。

### 过滤流程总览

```
特征提取
  └─ [Stage 1] Agent 有效帧数过滤
       └─ 场景张量构建
            └─ [Stage 2] 动态车辆筛选
                 └─ [Stage 3] 空间邻近度过滤
                      └─ scenario_valid 门控（空集则跳过推理）
                           └─ 扩散模型推理
                                └─ [Stage 4] 轨迹有效点数检查
                                     └─ [Stage 5] NC 无碰撞约束
                                          └─ [Stage 6] DAC 可驾驶区域合规约束
                                               └─ [Stage 7] 最终通过门控 → 写入输出
```

---

### Stage 1：Agent 时序有效性预过滤

**代码位置：** `processors/feature_processor.py`，`compute_features()`

在特征提取阶段，对所有交通参与者（车辆、行人、骑行者）执行时序有效性检查：

$$
\text{valid\_frames} < 5 \implies \text{从 scene\_tensor 中剔除该 agent}
$$

若某智能体在观测窗口内的有效帧数少于 5 帧，则将其从场景张量中剔除，避免稀疏轨迹对生成模型造成干扰。

---

### Stage 2：动态车辆筛选

**代码位置：** `utils/nuplan_utils.py`，`is_vehicle_moving()`

以自车第 5 帧时刻为参考，将候选受控车辆的累积位移阈值设为 $d_{\text{min}} = 3.0\,\text{m}$：

$$
d_{\text{cum}} = \sum_{t} \| \mathbf{p}_{t+1} - \mathbf{p}_{t} \|_2 > 3.0\,\text{m}
$$

仅累积位移超过阈值的车辆才被纳入攻击车辆候选集，以排除静止或近静止障碍物作为被控对象的情形。若无任何车辆通过此筛选，则对应 task 将 `scenario_valid` 置为 `False`。

---

### Stage 3：空间邻近度过滤

**代码位置：** `processors/scene_generator_v2.py`，`filter_nearby_vehicles()`

在自车坐标系下，对候选受控车辆施加双轴距离约束：

$$
|\langle \mathbf{r},\, \hat{\mathbf{e}}_{\text{right}} \rangle| \leq 5.0\,\text{m} \quad \text{且} \quad |\langle \mathbf{r},\, \hat{\mathbf{e}}_{\text{fwd}} \rangle| \leq 15.0\,\text{m}
$$

其中 $\mathbf{r}$ 为自车到候选车辆的相对位移向量，$\hat{\mathbf{e}}_{\text{right}}$ 和 $\hat{\mathbf{e}}_{\text{fwd}}$ 分别为自车横向和纵向单位向量。

| 参数 | 阈值 |
|------|------|
| 横向距离 $\Delta_{\text{lat}}$ | $\leq 5.0\,\text{m}$ |
| 纵向距离 $\Delta_{\text{lon}}$ | $\leq 15.0\,\text{m}$ |

若经过滤后候选集为空，则将本次生成标记为 `scenario_valid=False`，**直接跳过模型推理**，不产生输出。

---

### Stage 4：轨迹有效点数检查

**代码位置：** `post_processor/eval_metric/example_usage.py`，`calculate_metrics_for_agent_from_sd()`

在进行指标计算前，先检查预测轨迹的有效点数：

| 有效点数 | 处理方式 |
|----------|----------|
| $= 0$ | NC、DAC 强制赋值 $0.0$，不进行后续计算 |
| $\in [1, 2]$ | NC、DAC 设为 $0.1$，记录警告，不进行后续计算 |
| $\geq 3$ | 正常进入 NC / DAC 计算流程 |

有效点数为 0 的轨迹会在最终门控中被过滤。当前实现中，1–2 个
有效点得到的 $0.1$ 满足 Stage 7 的 `> 0` 数值门槛，因此不会仅因
点数不足而被自动过滤；这是当前代码行为，并非 `>= 3` 的硬门槛。

---

### Stage 5：无碰撞约束（No Collision, NC）

**代码位置：** `post_processor/eval_metric/standalone_metrics.py`，`StandaloneMetricsCalculator`

#### 5.1 轨迹分段

首先提取长度不低于 3 帧的连续有效轨迹段：

$$
\text{segments} = \{ s \mid \text{len}(s) \geq 3 \}
$$

若不存在任何有效段，则 $\text{NC} = 0.0$。

#### 5.2 碰撞检测

对每一有效时间步，以旋转矩形边界框（Oriented Bounding Box, OBB）检测与其他智能体的几何相交：

$$
\mathcal{P}_t^{\text{ego}} \cap \mathcal{P}_t^{\text{obj}} \neq \emptyset \implies \text{碰撞}
$$

#### 5.3 碰撞责任认定

| 碰撞类型 | 认定条件 | 是否有责 |
|----------|----------|----------|
| 主动追尾（ACTIVE_FRONT_COLLISION） | 被碰对象在自车前方 | ✅ 有责 |
| 撞静止目标（STOPPED_TRACK_COLLISION） | 被碰对象速度 $< 0.005\,\text{m/s}$ | ✅ 有责 |
| 侧向被动接触（ACTIVE_LATERAL_COLLISION） | 被碰对象在自车侧后方 | ❌ 无责 |

#### 5.4 NC 评分规则

$$
\text{NC} = \begin{cases} 0.0 & \text{与机动车或骑行者发生有责碰撞} \\ 0.5 & \text{与其他类型目标发生有责碰撞} \\ 1.0 & \text{无有责碰撞} \end{cases}
$$

多轨迹段取最小值：

$$
\text{NC}_{\text{final}} = \min_s \text{NC}_s
$$

---

### Stage 6：可驾驶区域合规约束（Drivable Area Compliance, DAC）

**代码位置：** `post_processor/eval_metric/standalone_metrics.py`，`StandaloneMetricsCalculator`

对每一有效时间步，计算智能体边界框多边形 $\mathcal{P}_t$ 与可驾驶区域联合多边形 $\mathcal{D}$ 的重叠比率：

$$
r_{\text{overlap}} = \frac{\text{Area}(\mathcal{P}_t \cap \mathcal{D})}{\text{Area}(\mathcal{P}_t)}
$$

| 重叠比率 | DAC 得分 |
|----------|----------|
| $r_{\text{overlap}} = 0$（完全驶出路面） | $0.0$ |
| $0 < r_{\text{overlap}} < 0.8$（超过 20% 超出路面） | $r_{\text{overlap}}$ |
| $r_{\text{overlap}} \geq 0.8$ | 合规，不扣分 |

> **特殊情况：** 若地图中可驾驶区域信息为空，则 DAC 默认为 $1.0$（假设全部合规）。

多轨迹段取最小值：

$$
\text{DAC}_{\text{final}} = \min_s \text{DAC}_s
$$

---

### Stage 7：最终通过门控

**代码位置：** `pipeline_w_opt.py`，`metric_check()`

综合 NC 和 DAC 两项指标，仅当**自车与攻击车辆均满足**以下条件时，候选场景方可被接受并写入输出：

$$
\text{NC} > 0 \quad \text{且} \quad \text{DAC} > 0
$$

判断按智能体顺序**串行执行，且具备早停机制**：任一智能体不满足条件即触发早停，整个候选场景被丢弃，`success_counter` 不增加。

通过的场景将在每个 agent 的 `metadata` 中写入 `metric_check_passed=True`。

---

### 各 Stage 汇总

| Stage | 代码位置 | 规则名称 | 判断条件 | 失败结果 |
|-------|----------|----------|----------|----------|
| 1 | `feature_processor.py` | Agent 有效帧数 | `valid_frames < 5` | Agent 不进入 scene\_tensor |
| 2 | `nuplan_utils.py` | 动态车辆判断 | 累积位移 $\leq 3.0\,\text{m}$ | 不作为攻击车辆候选 |
| 3 | `scene_generator_v2.py` | 空间邻近度 | 横向 $> 5\,\text{m}$ 或纵向 $> 15\,\text{m}$ | 不进入候选集；集合为空则跳过推理 |
| 4 | `example_usage.py` | 轨迹有效点数 | 点数 $= 0$ → score=0；点数 $< 3$ → score=0.1 | 0 点时丢弃；1–2 点记录警告但可通过数值门槛 |
| 5 | `standalone_metrics.py` | NC 无碰撞约束 | 有责碰撞机动车 → NC=0；其他 → NC=0.5 | NC $\leq 0$ 则场景丢弃 |
| 6 | `standalone_metrics.py` | DAC 可驾驶区域合规 | 完全驶出 → DAC=0；重叠率 $< 0.8$ → DAC=overlap | DAC $\leq 0$ 则场景丢弃 |
| 7 | `pipeline_w_opt.py` | 最终通过门控 | NC $> 0$ 且 DAC $> 0$，早停机制 | 整个场景丢弃，不保存 |

---

---

## English Version

In the adversarial scene generation pipeline, a multi-stage cascaded filtering strategy is employed to rigorously validate each candidate scene produced by the diffusion model, ensuring that only physically plausible and behaviorally coherent scenarios are retained.

### Filtering Pipeline Overview

```
Feature Extraction
  └─ [Stage 1] Agent Temporal Validity Pre-filtering
       └─ Scene Tensor Construction
            └─ [Stage 2] Dynamic Vehicle Selection
                 └─ [Stage 3] Spatial Proximity Filtering
                      └─ scenario_valid Gate (skip inference if empty)
                           └─ Diffusion Model Inference
                                └─ [Stage 4] Trajectory Valid Point Check
                                     └─ [Stage 5] No Collision (NC)
                                          └─ [Stage 6] Drivable Area Compliance (DAC)
                                               └─ [Stage 7] Final Acceptance Gate → Write Output
```

---

### Stage 1: Agent Temporal Validity Pre-filtering

**Location:** `processors/feature_processor.py`, `compute_features()`

During feature extraction, a temporal validity check is applied to all traffic participants (vehicles, pedestrians, cyclists):

$$
\text{valid\_frames} < 5 \implies \text{exclude agent from scene\_tensor}
$$

Agents with fewer than 5 valid frames within the observation window are excluded from the scene tensor, preventing sparse trajectories from degrading the generative model's input quality.

---

### Stage 2: Dynamic Vehicle Selection

**Location:** `utils/nuplan_utils.py`, `is_vehicle_moving()`

Using the ego vehicle's pose at the 5th frame as reference, candidate controlled vehicles must exceed a minimum cumulative displacement threshold of $d_{\text{min}} = 3.0\,\text{m}$:

$$
d_{\text{cum}} = \sum_{t} \| \mathbf{p}_{t+1} - \mathbf{p}_{t} \|_2 > 3.0\,\text{m}
$$

Only vehicles surpassing this threshold are admitted to the attack vehicle candidate set, thereby excluding stationary or near-stationary obstacles. If no vehicle passes this filter, the corresponding task sets `scenario_valid=False`.

---

### Stage 3: Spatial Proximity Filtering

**Location:** `processors/scene_generator_v2.py`, `filter_nearby_vehicles()`

In the ego-centric coordinate frame, candidate controlled vehicles must satisfy a dual-axis distance constraint:

$$
|\langle \mathbf{r},\, \hat{\mathbf{e}}_{\text{right}} \rangle| \leq 5.0\,\text{m} \quad \text{and} \quad |\langle \mathbf{r},\, \hat{\mathbf{e}}_{\text{fwd}} \rangle| \leq 15.0\,\text{m}
$$

where $\mathbf{r}$ is the relative displacement vector from the ego vehicle to the candidate.

| Parameter | Threshold |
|-----------|-----------|
| Lateral distance $\Delta_{\text{lat}}$ | $\leq 5.0\,\text{m}$ |
| Longitudinal distance $\Delta_{\text{lon}}$ | $\leq 15.0\,\text{m}$ |

If the candidate set is empty after filtering, the generation attempt is flagged as `scenario_valid=False`, **bypassing model inference entirely**.

---

### Stage 4: Trajectory Valid Point Check

**Location:** `post_processor/eval_metric/example_usage.py`, `calculate_metrics_for_agent_from_sd()`

Prior to metric computation, the number of valid trajectory points is checked:

| Valid Point Count | Handling |
|-------------------|----------|
| $= 0$ | NC and DAC forced to $0.0$; no further computation |
| $\in [1, 2]$ | NC and DAC set to $0.1$ with a warning; no further computation |
| $\geq 3$ | Proceeds to NC / DAC computation |

Trajectories with zero valid points are rejected by the final gate. In the
current implementation, a 1–2 point trajectory receives $0.1$, which satisfies
the Stage 7 `> 0` numeric threshold, so insufficient point count alone does
not reject it. This documents current behavior rather than a `>= 3` hard gate.

---

### Stage 5: No Collision Constraint (NC)

**Location:** `post_processor/eval_metric/standalone_metrics.py`, `StandaloneMetricsCalculator`

#### 5.1 Trajectory Segmentation

Continuous valid trajectory segments of length $\geq 3$ are first extracted:

$$
\text{segments} = \{ s \mid \text{len}(s) \geq 3 \}
$$

If no valid segment exists, $\text{NC} = 0.0$.

#### 5.2 Collision Detection

At each valid timestep, geometric intersection is tested using Oriented Bounding Box (OBB) representations:

$$
\mathcal{P}_t^{\text{ego}} \cap \mathcal{P}_t^{\text{obj}} \neq \emptyset \implies \text{collision}
$$

#### 5.3 Fault Attribution

| Collision Type | Condition | At-Fault |
|----------------|-----------|----------|
| Active front collision | Object is ahead of ego | ✅ Yes |
| Stopped track collision | Object speed $< 0.005\,\text{m/s}$ | ✅ Yes |
| Active lateral collision | Object is to the side/rear | ❌ No |

#### 5.4 NC Scoring

$$
\text{NC} = \begin{cases} 0.0 & \text{at-fault collision with vehicle or cyclist} \\ 0.5 & \text{at-fault collision with other agent types} \\ 1.0 & \text{no at-fault collision} \end{cases}
$$

Aggregated across segments:

$$
\text{NC}_{\text{final}} = \min_s \text{NC}_s
$$

---

### Stage 6: Drivable Area Compliance (DAC)

**Location:** `post_processor/eval_metric/standalone_metrics.py`, `StandaloneMetricsCalculator`

At each valid timestep, the overlap ratio between the agent's bounding box polygon $\mathcal{P}_t$ and the union of drivable area polygons $\mathcal{D}$ is computed:

$$
r_{\text{overlap}} = \frac{\text{Area}(\mathcal{P}_t \cap \mathcal{D})}{\text{Area}(\mathcal{P}_t)}
$$

| Overlap Ratio | DAC Score |
|---------------|-----------|
| $r_{\text{overlap}} = 0$ (completely off-road) | $0.0$ |
| $0 < r_{\text{overlap}} < 0.8$ ($> 20\%$ outside drivable area) | $r_{\text{overlap}}$ |
| $r_{\text{overlap}} \geq 0.8$ | Compliant; no penalty |

> **Special case:** If drivable area map data is unavailable, DAC defaults to $1.0$ (assumed compliant).

Aggregated across segments:

$$
\text{DAC}_{\text{final}} = \min_s \text{DAC}_s
$$

---

### Stage 7: Final Acceptance Gate

**Location:** `pipeline_w_opt.py`, `metric_check()`

A candidate scenario is accepted and persisted to disk if and only if **both the ego vehicle and the attack agent** satisfy:

$$
\text{NC} > 0 \quad \text{and} \quad \text{DAC} > 0
$$

The check is executed **sequentially per agent with early termination**: the moment any agent fails either criterion, the entire candidate scenario is discarded without evaluating the remaining agents. Accepted scenarios have `metric_check_passed=True` written into each agent's metadata.

---

### Summary Table

| Stage | Location | Rule | Condition | On Failure |
|-------|----------|------|-----------|------------|
| 1 | `feature_processor.py` | Agent temporal validity | `valid_frames < 5` | Agent excluded from scene tensor |
| 2 | `nuplan_utils.py` | Dynamic vehicle selection | Cumulative displacement $\leq 3.0\,\text{m}$ | Excluded from attack candidates |
| 3 | `scene_generator_v2.py` | Spatial proximity | Lateral $> 5\,\text{m}$ or longitudinal $> 15\,\text{m}$ | Excluded; empty set skips inference |
| 4 | `example_usage.py` | Valid trajectory points | Count $= 0$ → score=0; Count $< 3$ → score=0.1 | Rejected at 0; 1–2 points warn but can pass the numeric gate |
| 5 | `standalone_metrics.py` | No Collision (NC) | At-fault collision with vehicle → NC=0; other → NC=0.5 | NC $\leq 0$: scenario discarded |
| 6 | `standalone_metrics.py` | Drivable Area Compliance (DAC) | Fully off-road → DAC=0; overlap $< 0.8$ → DAC=overlap | DAC $\leq 0$: scenario discarded |
| 7 | `pipeline_w_opt.py` | Final acceptance gate | NC $> 0$ and DAC $> 0$, with early termination | Entire scenario discarded |
