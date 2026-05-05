# 基于 Behavior Cloning 与 PPO 的移动机器人局部避障策略学习

本项目是一个面向移动机器人/扫地机器人场景的轻量级学习项目，用于验证模仿学习与强化学习在局部避障任务中的基本流程。

当前版本为 **v1 baseline**，重点不是完整导航、SLAM 或覆盖清扫，而是实现一个从仿真环境、专家数据生成、策略训练到评估可视化的最小闭环。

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

后续版本将加入目标点导航、成功率、到达步数、路径长度等指标，使任务更接近真实移动机器人场景。

---

## 1. 项目核心

当前版本中，机器人在二维连续空间中运动，环境中随机分布圆形障碍物。机器人每一步根据局部观测选择离散动作，目标是在 episode 内尽量避免碰撞并保持运动。

### Observation Space

```text
[
  front_distance,
  left_distance,
  right_distance,
  sin(theta),
  cos(theta)
]
```

其中前三项为归一化后的局部障碍物距离，后两项表示机器人朝向。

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

## 2. 项目结构

```text
robot_il_rl_project/
├── simple_env/
│   ├── grid_cleaner_env.py
│   ├── expert_policy.py
│   ├── collect_expert_data.py
│   ├── train_bc.py
│   ├── train_ppo.py
│   ├── evaluate.py
│   └── visualize.py
│
├── data/
├── models/
├── results/
├── requirements.txt
└── README.md
```

---

## 3. 环境配置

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

## 4. 使用方法

进入环境目录：

```bash
cd simple_env
```

### 4.1 收集专家数据

```bash
python collect_expert_data.py
```

### 4.2 训练 Behavior Cloning

```bash
python train_bc.py
```

### 4.3 训练 PPO

```bash
python train_ppo.py
```

### 4.4 评估策略

```bash
python evaluate.py
```

### 4.5 可视化轨迹

```bash
python visualize.py
```

---

## 5. 当前结果

当前 v1 版本中，Rule-based Expert 和 Behavior Cloning 策略均可以在测试环境中实现基本无碰撞运行。Behavior Cloning 能够学习到专家的局部避障决策，但在部分场景下可能表现得更保守，平均 reward 可能低于规则专家。

评估结果和轨迹图保存在：

```text
results/
```

可视化结果包括：

```text
trajectory_expert.png
trajectory_bc.png
trajectory_ppo.png
```

![Rule Expert Trajectory](results/trajectory_expert.png)

![Behavior Cloning Trajectory](results/trajectory_bc.png)

![PPO Trajectory](results/trajectory_ppo.png)

---

## 6. 后续计划

下一版本计划加入目标点导航任务，使机器人不仅需要避障，还需要尽快到达指定 waypoint。



