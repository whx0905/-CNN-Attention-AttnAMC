# 📡 Lightweight-AMC-PyTorch: CNN-Attention 自动调制识别与基准评测框架

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)

> **面向复杂电磁环境的轻量化 MAC 算法：基于 1D-CNN 与 Self-Attention 的空时特征融合架构**

本项目基于 PyTorch 实现，针对复杂信道环境下的无线电自动调制识别（Automatic Modulation Classification, AMC / MAC）任务，提出了一种融合局部感知（1D-CNN）与全局自注意力（Multi-Head Self-Attention）的创新轻量化网络架构。

此外，本项目提供了一个**开箱即用的多架构 AMC 算法对标评测框架**。内置并严格对齐了 `CNN1D`、`CNN-LSTM` 和 `ResNet1D` 三大经典深度学习通信基线模型，支持一键自动化训练与测试，非常适合用于学术复现与二次开发。

---

## ✨ 核心特性 (Key Features)

* 🧠 **创新空时联合架构**：摒弃了传统的纯 CNN 或 LSTM 设计，利用 1D-CNN 提取高频局部包络特征，利用 Self-Attention 建立长程序列的全局依赖，有效解决了长基带信号的梯度消失问题。
* 🚀 **极速内存加载 (In-Memory I/O)**：针对 HDF5 海量小数据随机读取导致的 I/O 瓶颈，底层 `dataset.py` 彻底重构了数据流。支持训练前全量数据（~2.5GB）的极速内存映射，使 GPU 算力 100% 释放。
* 🤖 **一键自动化评测基准**：内置高度解耦的多配置文件（YAML）架构与 `run_all.bat` 批处理脚本，支持无人值守状态下自动跑完所有基准模型的训练、验证与评估流程。
* 📈 **学术级可视化 (Publication-Ready Plots)**：提供专业的 MATLAB 评估渲染脚本，一键生成带有信噪比-准确率（SNR-Accuracy）S型曲线、归一化混淆矩阵的高清对标图表。

---

## 🏆 性能基准 (Benchmarks)

在 RadioML 2018.01A 数据集（24分类，覆盖 -20dB~+30dB SNR）的独立测试集上，在严格控制变量（相同数据集拆分、相同超参数）下，各模型表现如下：


| 模型架构 (Model)         | 网络特性                    | 总体准确率 (Overall Acc) | 高信噪比 (8~30dB) 平均准确率 |
| :----------------------- | :-------------------------- | :----------------------- | :--------------------------- |
| **CNN1D**                | 浅层局部感知（下限基准）    | 32.7%                    | ~50.0%                       |
| **CNN-LSTM**             | 经典时序网络                | 56.1%                    | ~85.0%                       |
| **ResNet1D**             | 深层残差网络（重型基准）    | 59.0%                    | ~92.0%                       |
| **CNN-Attention (Ours)** | **1D-CNN + Self-Attention** | **57.8%**                | **91.5%**                    |

> **结论**：本项目的 CNN-Attention 模型完爆了纯卷积网络（提升 25.1%），越级超越了 LSTM 时序网络，并以极轻量化的结构（浅层CNN+单层Attention）达到了媲美几十层重型 ResNet 的理论上限。

---

## 📂 目录结构 (Repository Structure)

```text
Lightweight-AMC-PyTorch/
│
├── configs/                     # 高度解耦的模型独立配置文件
│   ├── cnn_attention.yaml       # 👑 创新模型配置
│   ├── cnn1d.yaml               # 基线 1 配置
│   ├── cnn_lstm.yaml            # 基线 2 配置
│   └── resnet1d.yaml            # 基线 3 配置
│
├── data/
│   └── raw/                     # 存放瘦身后的 HDF5 数据集
│
├── experiments/                 # 训练日志、模型权重与报告自动输出目录
│
├── src/
│   ├── models/                  # PyTorch 模型库
│   │   ├── cnn_attention.py     # 创新架构源码
│   │   ├── cnn1d.py             # 经典 CNN 基线源码
│   │   ├── cnn_lstm.py          # 经典时序网络基线源码
│   │   ├── resnet1d.py          # 重型残差网络基线源码
│   │   └── factory.py           # 模型工厂 (根据 config 动态调度)
│   │
│   ├── dataset.py               # 核心数据引擎 (含 In-Memory 极速加载)
│   └── utils.py     
│
├── 1_shrink_dataset.py          # 数据集极速分块瘦身脚本
├── train.py                     # 模型训练主脚本
├── evaluate.py                  # 测试集推理与指标生成脚本
├── run_all.bat                  # 🤖 全自动多模型基准测试批处理脚本
└── plot_current_experiment.m    # MATLAB 学术图表一键渲染脚本
```
