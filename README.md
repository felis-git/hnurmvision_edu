# 跃鹿战队算法组二阶段培训与考核

本仓库是面向学员的自瞄教学骨架。

## 目录结构

```text
hnurmvision-training/
├── CMakeLists.txt              # 培训主程序构建配置
├── README.md
├── configs/
│   └── simulation.yaml         # 显示、发射许可、相机内参和坐标变换
├── include/
│   ├── lessons.hpp             # 第二至第五讲函数声明
│   ├── tracking_state.hpp      # 第四讲跨帧状态
│   └── types.hpp               # 各讲之间传递的数据类型
├── io/
│   ├── config.cpp/.hpp         # YAML 读取和校验
│   └── io_context.hpp          # 第二讲 IO 状态与四个操作声明
├── lessons/
│   ├── lesson02_io.cpp         # 第二讲：仿真 IO
│   ├── lesson03_detection.cpp  # 第三讲：装甲板检测
│   ├── lesson04_tracking.cpp   # 第四讲：位姿与跟踪
│   └── lesson05_aiming.cpp     # 第五讲：弹道与瞄准
├── src/
│   └── main.cpp                # 单线程顺序主循环
├── scripts/                    # 构建和启动入口
├── docs/                       # 课程讲义和仿真环境简介
└── simulation/
    ├── simulator/              # Bevy 仿真器源码、资产和 config.toml
    ├── ros2/                   # 仿真通信使用的 hnurm_interfaces
    └── tools/                  # 场地生成辅助工具
```

## 编译

### 环境要求

- Ubuntu 22.04
- ROS2 Humble、colcon、ament_cmake
- CMake、支持 C++17 的编译器
- OpenCV、Eigen3、yaml-cpp
- Rustup 和 Rust 1.95.0（只在编译仿真器时需要）

所有命令都在仓库根目录执行。首次使用时先编译主程序及 ROS2 消息，再编译仿真器。

### 1. 编译培训主程序

```bash
./scripts/build_training.sh
```

该脚本依次完成：

1. 编译 `simulation/ros2/hnurm_interfaces`；
2. 配置根目录 CMake 工程；
3. 生成 `build/training`。

### 2. 编译仿真器

```bash
./scripts/build_simulator.sh
```

该脚本会生成教学场地、以 ROS2 特性编译 Bevy 仿真器，并生成：

```text
simulation/simulator/bin/daedalus
```

首次编译时间较长。修改仿真器 Rust 源码、资产生成逻辑或 ROS2 接口后需要重新执行；只修改
`lessons/`、`io/` 或 `src/` 时，重新执行 `build_training.sh`。

## 运行指南

运行时需要两个终端，并且两个终端都位于仓库根目录。

### 终端 1：启动仿真器

```bash
./scripts/run_simulator.sh
```

看到仿真窗口和训练场地后，再启动培训程序。脚本会自动配置 ROS2 环境、
`ROS_DOMAIN_ID=89`、动态库路径和仿真资产路径。

### 终端 2：启动培训程序

```bash
./scripts/run_training.sh
```

该脚本使用 `configs/simulation.yaml` 启动 `build/training`。初始骨架等待输入，按 Ctrl+C 退出；此时没有图像窗口和 ROS2 通信。


### 退出

- 完成第二讲并显示图像后，在培训图像窗口按 `q` 或 `Esc`；
- 或在对应终端按 `Ctrl+C`；
- 建议先退出培训程序，再关闭仿真器。

### 常用配置

运行配置位于 `configs/simulation.yaml`；学员还需要完成 `lessons/` 和 IO 骨架：

- `display`：是否显示培训图像窗口；
- `allow_fire`：是否允许最终发射，默认 `false`；
- 相机内参、畸变参数和相机到云台的坐标变换。

仿真场景和靶车由 `simulation/simulator/config.toml` 配置。`[training] enabled=true` 时生成
教学观察车和训练靶，设为 `false` 时回到手动场景。

成熟旋转可通过原 0.6 秒高比例停止窗口退出，也可通过目标装甲板位置静止
证据退出：最近 0.5 秒内累计 3 个有效静止段，或最近 1 秒内累计 4 个有效
静止段。位置路径会锁定当前 PnP 目标，目标缺失时等待，并过滤单帧位置
跳变；后者记录为 `reason=position_stopped`。

首次进入 `unknown` 时会清除历史目标位置、速度、PnP、装甲板锁定、旋转
模型和运动证据，并从新的可信观测重新建立状态；当前云台姿态、IMU 输入
和自车速度不会被重置。

旋转候选允许旧的 `static/trans` 状态正常切换。旧模式开始切换时暂停候选
证据累计；切换进入 `unknown` 后清除候选，并从新的可信观测重新开始候选。
`unknown` 确认进入 `static/trans` 时保留当前候选，不再重置候选证据。
成熟阶段退出后直接进入 `unknown`，不会先切到其他运动状态。

`trans` 状态下检测到明确旋转证据或已有旋转候选时保持 `trans`，不再进入
`unknown`；候选成熟后直接切换为 `rot`，候选超时则继续保留 `trans`。

候选中心连续性通常要求 `0.65`；当候选运行至少 0.6 秒，且相位比例和
平移动态比例都不低于 0.90 时，可放宽到 `0.60`，以减少高质量候选超时。

候选阶段的相位比例只统计可评价帧。相位窗口因换板、采样间隔或异常帧
重建时，暂停评分帧累计；连续 2 帧恢复有效旋转后才继续统计。恢复期间
允许候选无旋转证据时间从 `0.20 s` 延长到 `0.30 s`。
