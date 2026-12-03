# KPQ · YOLOv8 模型压缩与边缘部署

在 VisDrone2019-DET 航拍数据上比较知识蒸馏、结构化剪枝与 INT8 量化。用 RTX 4060 Laptop 训练和测试模型，再到 **RK3588 单核 NPU** 实测，记录精度、模型大小和端到端速度的变化。

[实验报告](docs/experiment_report.md) · [复现指南](docs/reproduce.md) · [完整结果](results/summary_report.md) · [下载发布版](https://github.com/cajs99999-dotcom/KPQ/releases/latest)

![RK3588 单核上四种代表配置的端到端帧率、检测精度和模型体积对照](docs/assets/rk3588-overview.png)

## 板端实测

| 配置 | mAP@0.5 | mAP@0.5:0.95 | 端到端 FPS | .rknn 体积 |
| :-- | --: | --: | --: | --: |
| YOLOv8s FP16 · 浮点基准 | 36.43% | 21.13% | 7.88 | 22.85 MiB |
| **YOLOv8s INT8 · 精度与速度折中** | **35.95%** | **20.79%** | **20.14** | **11.83 MiB** |
| YOLOv8s 剪枝微调 + INT8 | 28.62% | 15.78% | 25.47 | 6.89 MiB |
| YOLOv8s 蒸馏 + 剪枝微调 + INT8 | 28.68% | 15.80% | 25.12 | 6.89 MiB |

- **先做 INT8 的收益最明确。**普通 YOLOv8s 上板后，INT8 相比 FP16 将模型推理调用从 114.81 ms 降到 39.84 ms，端到端帧率约为原来的 **2.55 倍**，mAP@0.5 下降 **0.48 个百分点**。
- **继续剪枝能缩到 7 MiB 以内。**两种剪枝 INT8 配置都超过 25 FPS，相比普通学生 INT8，mAP@0.5 下降约 7.3 个百分点。
- **这一轮蒸馏未观察到总体提点。**PC 上普通学生与蒸馏学生的 mAP@0.5 为 36.44% 和 36.34%。两种剪枝 INT8 的板端差距仅为 0.06 个百分点，尚无多种子复验支持稳定收益。

板端数据为 `NPU_CORE_0` 在 `640×640` 输入下的测量。精度覆盖 548 张验证图，速度按内存中的验证样本计时，包含预处理、推理和后处理。PC 的 ONNX Runtime INT8 结果来自 **CPU**。当前精度采用项目统一的 COCO 风格评测，VisDrone 忽略区域的处理与官方评测存在差异。

## 实验怎么做

以 **YOLOv8l** 为教师、**YOLOv8s** 为学生。使用 6,471 张图训练，从训练集固定抽取 200 张图做 INT8 校准。保留普通学生、蒸馏学生、剪枝未微调、剪枝微调和组合模型，分别评估压缩前后的变化。

```text
VisDrone → 教师 / 学生训练 → 蒸馏与剪枝微调
                             ↓
                    六输出 ONNX 导出
                    ├─ PC：GPU / ORT CPU 评测
                    └─ RK3588：FP16 / INT8 转换与 NPU 评测
```

## 资料与代码

| 想看什么 | 从哪里开始 |
| :-- | :-- |
| 实验设计、推理流程、问题排查 | [实验报告](docs/experiment_report.md) · [Word 版](docs/YOLOv8航拍目标检测模型压缩课程实验报告.docx) |
| 各组实测数据 | [PC CSV](results/pc_table.csv) · [RK3588 CSV](results/rk3588_table.csv) · [完整对照图](results/charts/03_rk3588_fp16_vs_int8.png) |
| 重新生成图表，或从头运行实验 | [复现指南](docs/reproduce.md) · [实验配置](config.yaml) |
| 训练、转换和评测入口 | [PC](pc/) · [RKNN 转换](rknn_convert/) · [板端评测](rk3588/) · [共享评测](common/) |

仓库提供源码、评测记录、验证标注索引和报告。完整数据集与模型文件由复现流程在本地准备。
