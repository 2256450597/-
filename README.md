# 面向弱光与遮挡环境的轻量级时序跌倒检测软件 V1.0

## 项目概述

本软件是一款专为复杂室内监控场景设计的智能安全软件，采用轻量化神经网络与 GRU 算法，通过深度可分离卷积减少参数，精准建模长时序，在边缘设备上实现低延迟、高并发的实时跌倒检测与预警。

### 核心功能

| 模块 | 功能描述 |
|------|---------|
| **环境自适应校准** | 3D光源调试板、预设场景模式、动态光照补偿 |
| **实时姿态分析** | 视频流关键点检测、骨骼渲染、检测反馈日志 |
| **时序跌倒识别** | 多特征融合、ST-GCN推理、抗遮挡算法 |
| **分级报警响应** | 自定义规则、多级通知、应急预案 |
| **时序模型工坊** | CSV/ARFF数据上传、网络选型、训练评估部署 |

### 技术特点

- **轻量化神经网络 + GRU**：精准建模长时序依赖
- **深度可分离卷积**：大幅减少模型参数量
- **环境自适应**：动态补偿光照波动与局部遮挡
- **边缘计算优化**：支持 PK3588 等边缘设备
- **模块化微服务架构**：松耦合、高内聚

## 项目结构

```
fall-detection-system/
├── cmd/
│   └── server/
│       └── main.go              # 主服务入口，HTTP/WebSocket API
├── internal/
│   ├── models/
│   │   └── types.go             # 共享数据类型定义
│   ├── enhancement/
│   │   └── enhancer.go          # 图像增强 (Retinex/CLAHE/降噪)
│   ├── keypoint/
│   │   └── detector.go          # 关键点检测 (遮挡补全/TCN+Attention)
│   ├── detection/
│   │   ├── fall_detector.go     # 跌倒识别 (时序特征/自适应分类)
│   │   └── stgcn.go             # ST-GCN 图卷积网络
│   ├── environment/
│   │   └── adapter.go           # 环境自适应 (复杂度评估/参数优化)
│   ├── inference/
│   │   └── scheduler.go         # 推理调度 (资源感知/帧采样)
│   ├── tracking/
│   │   └── tracker.go           # 多假设跟踪 (Kalman/匈牙利算法)
│   ├── feature/
│   │   └── extractor.go         # 特征提取 (滑动窗口/自动标注)
│   └── training/
│       └── pipeline.go          # 训练管道 (难例挖掘/EWC增量学习)
├── web/
│   └── static/
│       └── index.html           # Web监控界面
├── go.mod
└── README.md
```

## 核心算法

### 1. 自适应图像增强 (`internal/enhancement/enhancer.go`)
- **Retinex 单尺度增强**：对数域分离光照与反射分量
- **CLAHE**：限制对比度自适应直方图均衡化
- **多帧时域融合降噪**：Wiener-like 像素收缩
- **动态策略选择**：根据照度等级（mild/moderate/severe）选择增强强度

### 2. 遮挡感知关键点补全 (`internal/keypoint/detector.go`)
- **运动学链约束**：基于骨骼拓扑关系传播置信度
- **卡尔曼滤波预测**：利用时序速度信息预测遮挡点位置
- **TCN+Attention 轨迹预测**：时序卷积与多头注意力融合
- **置信度衰减模型**：父节点置信度传播与时间恢复

### 3. 时序跌倒识别 (`internal/detection/fall_detector.go`)
- **多维度特征提取**：躯干角度、身体蜷缩度、支撑多边形面积
- **时序运动特征**：质心垂直速度、头部水平加速度
- **神经网络+规则融合**：70%神经网络 + 30%规则权重
- **自适应阈值**：敏感度动态调整检测阈值

### 4. ST-GCN 图卷积网络 (`internal/detection/stgcn.go`)
- **时空图构建**：空间边（骨骼连接）+ 时间边（帧间同关节）
- **深度可分离卷积**：大幅减少计算量
- **多模态特征融合**：关节角度 + 运动速度 + 重心轨迹

### 5. 环境自适应 (`internal/environment/adapter.go`)
- **复杂度指数计算**：光照(0.4) + 均匀性(0.2) + 遮挡(0.3) + 运动(0.1)
- **参数动态调节**：窗口大小、增强强度、阈值、容忍度
- **实时遮挡检测**：背景建模 + 前景累积 + 形态学平滑

### 6. 资源感知推理调度 (`internal/inference/scheduler.go`)
- **三档模型选择**：lite / balanced / accurate
- **动态帧采样**：根据 CPU 使用率和目标 FPS 自适应跳帧
- **资源状态评估**：low / normal / high 三档

## 快速启动

### 环境要求
- Go 1.14+
- 内存: 4GB DDR4+
- 显卡: AMD Radeon RX 550+

### 编译运行
```bash
cd fall-detection-system
go mod tidy
go build -o fall-detection ./cmd/server/
./fall-detection
```

### API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/status` | 获取系统状态 |
| POST | `/api/v1/monitoring/start` | 启动监控 |
| POST | `/api/v1/monitoring/stop` | 停止监控 |
| POST | `/api/v1/process/frame` | 处理单帧图像 |
| POST | `/api/v1/process/sequence` | 处理帧序列 |
| POST | `/api/v1/calibrate` | 环境校准 |
| POST | `/api/v1/simulate/fall` | 模拟跌倒事件 |
| POST | `/api/v1/simulate/walk` | 模拟行走 |
| POST | `/api/v1/simulate/occlusion` | 模拟遮挡 |
| GET | `/api/v1/events` | 获取事件列表 |
| GET | `/api/v1/alerts/rules` | 获取告警规则 |
| POST | `/api/v1/training/start` | 启动模型训练 |
| WS | `/ws` | WebSocket 实时推送 |

## 源程序量

总计: **26,602 行** Go 代码

## 适用场景

- 居家养老跌倒监测
- 医院病房安全监护
- 康复中心运动分析
- 智慧康养社区
