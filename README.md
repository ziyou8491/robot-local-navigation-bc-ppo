# 基于 Behavior Cloning 与 PPO 的移动机器人避障导航策略学习

本项目是一个面向移动机器人/扫地机器人场景的轻量级学习项目，用于验证模仿学习与强化学习在局部避障和导航任务中的基本流程。

当前有两个版本v1和v2，v1主要是无目标的简单避障，v2则是加入了目标导航。重点不是完整导航、SLAM 或覆盖清扫，而是实现一个从仿真环境、专家数据生成、策略训练到评估可视化的最小闭环。

```text
2D 仿真环境
    ↓
规则专家策略
    ↓
专家示范数据
    ↓
Behavior Cloning 训练
    ↓
PPO baseline
    ↓
评估与轨迹可视化
```


---

## 1. 项目核心

v2版本中，机器人在二维连续空间中运动，环境中随机分布圆形障碍物。机器人每一步根据局部观测选择离散动作，目标是在 episode 内尽量避免碰撞并移动到目标区域。

### Observation Space

```text
[
  front_distance,
  left_distance,
  right_distance,
  sin(theta),
  cos(theta),
  goal_dist, 
  sin(goal_angle_error), 
  cos(goal_angle_error),
]
```

其中前三项为归一化后的局部障碍物距离，sin(theta)和cos(theta)则表示机器人朝向，最后三项表示与目标的距离和方向差。

### Action Space

```text
0: forward
1: turn left
2: turn right
3: backward
```

### Methods

本项目实现了三类策略：

- **Rule-based Expert**：基于局部距离阈值的规则专家，用于生成示范数据；
- **Behavior Cloning**：将专家示范数据作为监督学习数据，训练 MLP policy；
- **PPO**：使用 Stable-Baselines3 训练强化学习 baseline。


---

## 2. 环境配置

本项目使用 Python 3.10。

```bash
conda create -n robot_il python=3.10 -y
conda activate robot_il
```

如果需要 GPU 版本 PyTorch，可安装 CUDA 12.1 对应版本（由于网络很小所以目前速度差别不大，耗时主要在env模拟使用CPU）：

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

安装其他依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 示例：

```text
numpy==2.2.6
matplotlib==3.10.9
pandas==2.3.3
tqdm==4.67.3
gymnasium==1.2.3
stable-baselines3==2.8.0
rich
```

---

## 3. 使用方法（v2）

进入环境目录：

```bash
cd v2_goal_navigation
```

### 4.1 收集专家数据

```bash
python collect_goal_expert_data.py
```

### 4.2 训练 Behavior Cloning

```bash
python train_goal_bc.py
```

### 4.3 训练 PPO

```bash
python train_goal_ppo.py
```

### 4.4 评估策略

```bash
python evaluate_goal.py
```

### 4.5 可视化轨迹

```bash
python visualize_goal.py
```

---

## 5. 当前结果

在 v1 版本中，Rule-based Expert 和 Behavior Cloning 策略 以及PPO均可以在测试环境中实现基本无碰撞运行。由于BC原本就是学习Expert的obs和action的映射，因此在Expert比较简单或者BC网络相对强的时候，二者表现很类似，PPO则因为与环境交互以及优化reward而表现不一样。Expert和BC容易因为障碍物而反复地左右转，PPO则是因为给了前进更多的reward而倾向于走出了一条长路径。更详细的分析在v2的环境目标下更有区别。

评估结果和轨迹图保存在：

```text
results/
```

<img src="results/trajectory_expert.png" width="180">
<img src="results/trajectory_bc.png" width="180">
<img src="results/trajectory_ppo.png" width="180">

在v2版本中，加入导航目标后三者的表现更有差异化。当Expert使用很简单的逻辑（当前左右有障碍物则触发转向，再朝目标方向前进），容易被障碍物“吸住”在附近区域反复左右转。与此同时PPO则是可以有更高的成功率到达目标区域。
| Policy | Success Rate | Final Goal Dist | Mean Collisions | Mean Reward | Mean Steps | Forward Ratio | Near-obstacle Count | Inference Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rule_expert | 0.200 | 2.832 | 0.000 | -30.511 | 247.2 | 0.073 | 169.9 | 0.0014 ms |
| behavior_cloning | 0.200 | 2.991 | 0.000 | -19.653 | 247.2 | 0.069 | 121.0 | 0.1245 ms |
| ppo | 0.700 | 1.002 | 0.000 | 21.495 | 126.7 | 0.301 | 2.4 | 0.3402 ms |

<img src="results/goal_trajectory_expert.png" width="180">
<img src="results/goal_trajectory_bc.png" width="180">
<img src="results/goal_trajectory_ppo.png" width="180">

在调整了expert的策略之后（避障的时候不只是转向还多出来向前移动一段距离用来逃脱障碍物区域），expert以及重新训练的BC都表现不一样了。Expert的成功率有了显著提高，同时也带动了BC提高成功率，但是Expert相比之前多了避障模式的内部状态并没有被BC的网络作为obs捕捉，因此同样的数据量和网络配置不足以让BC学好，这也体现了BC受专家数据限制上限的特点。

| Policy | Success Rate | Final Goal Dist | Mean Collisions | Mean Reward | Mean Steps | Forward Ratio | Near-obstacle Count | Inference Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rule_expert | 0.800 | 1.623 | 0.000 | 18.602 | 130.8 | 0.866 | 35.9 | 0.0024 ms |
| behavior_cloning | 0.350 | 4.376 | 0.000 | -1.551 | 238.6 | 0.648 | 63.6 | 0.1401 ms |
| ppo | 0.700 | 1.002 | 0.000 | 21.495 | 126.7 | 0.301 | 2.4 | 0.3676 ms |

<img src="results/goal_trajectory_expert_advance.png" width="180">
<img src="results/goal_trajectory_bc_advance.png" width="180">
<img src="results/goal_trajectory_ppo.png" width="180">


---

## 6. 后续计划

下一版本计划接入ROS2作为策略部署到更复杂的仿真环境中完成闭环。本项目并非着重优化网络，而且不同的仿真环境中expert的设置比较customized，因此提升BC的效果来接近expert仅作为可选。



