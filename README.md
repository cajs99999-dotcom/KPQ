# YOLOv8 蒸馏 / 剪枝 / 量化双平台对比实验工程（RTX 4060 + RK3588 NPU）

本项目实现 **YOLOv8l（教师）→ YOLOv8s（学生）** 在 **VisDrone2019-DET** 密集小目标数据集上的完整 7 组对比实验，并在 **PC 端（RTX 4060 8GB）** 和 **RK3588 开发板 NPU** 上采用**100% 统一前后处理与 COCO 评测口径**，自动输出实验报告表格与高清图表。

---

## 目录结构

```text
yolo-compression-bench/
├── config.yaml                    # 全流程统一超参（seed=42, imgsz=640, 剪枝率, 阈值等）
├── setup_env.ps1                  # Windows 一键配置 RTX 4060 CUDA 虚拟环境脚本
├── requirements-pc.txt            # PC 端依赖
├── requirements-linux-rknn.txt    # Linux 转 .rknn 依赖
├── requirements-rk3588.txt        # RK3588 板端评测依赖（零 PyTorch）
├── common/                        # PC 与 RK3588 共享模块（零 PyTorch 依赖）
│   ├── config_utils.py
│   ├── postprocess.py             # Letterbox + 6输出拆头 DFL 解码 + Class-Aware NMS
│   └── coco_eval.py               # 统一 pycocotools mAP@0.5 / mAP@0.5:0.95 / P / R
├── pc/
│   ├── 01_prepare_visdrone.py     # 下载 VisDrone、生成 val COCO GT JSON、从 train 抽 200 张校准图
│   ├── 02_train_baseline.py       # ① 教师 YOLOv8l 与 ② 普通学生对照组 YOLOv8s
│   ├── 03_train_distill.py        # ③ 特征蒸馏 YOLOv8s-KD（支持 Ultralytics Native SL2 / 自定义 CWD）
│   ├── 04_prune_and_finetune.py   # ④ 剪枝未微调 / ⑤ 剪枝微调恢复 / ⑦ 三合一剪枝前体
│   ├── 05_export_rknn_onnx.py     # 拆分 Detect 头导出 RKNN 友好 6 输出 ONNX + 数值校验
│   ├── 06_quantize_pc_onnx.py     # PC 端 ONNX Runtime 静态 INT8 量化（用同一份 200 张校准图）
│   └── 07_benchmark_pc.py         # PC 端全量评测（表 1）
├── rknn_convert/
│   ├── convert_to_rknn.py         # Linux 端批量转 FP16 / INT8 .rknn（含 Letterbox 校准对齐）
│   └── pack_for_rk3588.py         # 一键打包 PC->Linux 与 Linux->RK3588 传输文件夹
├── rk3588/
│   └── benchmark_rk3588.py        # RK3588 板端真实 NPU 测 mAP / FPS / VmHWM / CMA 内存（表 2）
└── analysis/
    └── aggregate_and_plot.py      # 自动汇总 Markdown 表格 + CSV + 300 DPI 高清对比图
```

---

## 第 0 步：在 Windows 开启 RTX 4060 GPU 环境（非常重要！）

> **注意**：检测到你的系统默认 Python 中安装的是 **CPU 版 PyTorch**，直接运行会无法使用 RTX 4060 显卡。

请打开 PowerShell 进入本项目目录，执行一键环境脚本安装 **CUDA 版 PyTorch** 和全部依赖：

```powershell
cd D:\Projects\KPQ
.\setup_env.ps1
.\.venv\Scripts\Activate.ps1
```

看到输出 `CUDA available: True` 和 `GPU: NVIDIA GeForce RTX 4060 Laptop GPU` 即准备就绪！

---

## 快速端到端冒烟验证（可选，约 2 分钟）

在花几小时正式训 VisDrone 前，可以先用极小合成数据集把整套“训练 → 蒸馏 → 剪枝微调 → 拆头导出 → INT8 量化 → 评测 → 画图”跑一遍，确认零报错：

```powershell
python pc/01_prepare_visdrone.py --smoke-test
python pc/02_train_baseline.py --data datasets/VisDrone_smoke.yaml --epochs 1 --batch 4 --imgsz 320 --workers 0 --teacher-weights yolov8n.pt --student-weights yolov8n.pt
python pc/03_train_distill.py --data datasets/VisDrone_smoke.yaml --epochs 1 --batch 4 --imgsz 320 --workers 0 --student yolov8n.pt
python pc/04_prune_and_finetune.py --source base --data datasets/VisDrone_smoke.yaml --epochs 1 --batch 4 --imgsz 320 --workers 0
python pc/04_prune_and_finetune.py --source kd   --data datasets/VisDrone_smoke.yaml --epochs 1 --batch 4 --imgsz 320 --workers 0
python pc/05_export_rknn_onnx.py --all --imgsz 320
python pc/06_quantize_pc_onnx.py --all --calib-list artifacts/calib_list_smoke.txt --imgsz 320
python pc/07_benchmark_pc.py --smoke-test --imgsz 320 --speed-iters 10 --warmup-iters 3
python analysis/aggregate_and_plot.py
```

---

## 正式 VisDrone 实验全流程（逐步执行）

### 阶段 1：准备 VisDrone2019-DET 数据集与 200 张校准集

```powershell
python pc/01_prepare_visdrone.py
```
> 若你本机已经提前下载过 VisDrone YOLO 格式数据集，可加 `--dataset-dir 你的路径` 跳过下载。

### 阶段 2：训练 ① 教师 `YOLOv8l` 与 ② 普通学生对照组 `YOLOv8s`

```powershell
# 依次训练教师与对照组学生（8GB 显存默认 batch=8, imgsz=640, epochs=60）
python pc/02_train_baseline.py --role both
```
> 若想分两次跑，可分别运行 `--role teacher` 和 `--role student`。如遇显存不足（OOM），加 `--batch 4`。

### 阶段 3：训练 ③ 知识蒸馏 `YOLOv8s-KD`

```powershell
# 默认使用 Ultralytics 8.4 原生 Neck 特征蒸馏（与对照组完全同参）
python pc/03_train_distill.py --method native

# （可选）也可以尝试自定义 CWD 通道蒸馏对比：
# python pc/03_train_distill.py --method cwd --name 03_student_kd_cwd
```

### 阶段 4：结构化通道剪枝与微调恢复（产出 ④、⑤ 以及 ⑦ 三合一前体）

```powershell
# 1) 对普通学生 ② 做 30% 通道剪枝：自动保存 ④ Pruned-Raw，并微调 30 轮得到 ⑤ Pruned-FT
python pc/04_prune_and_finetune.py --source base

# 2) 对蒸馏学生 ③ 做同样 30% 通道剪枝 + 微调：得到 ⑦ 三合一的浮点前体
python pc/04_prune_and_finetune.py --source kd
```

### 阶段 5：统一拆头导出 ONNX、PC 端 INT8 量化与 PC 全量测评（表 1）

```powershell
# 1) 导出所有实验组的 6 输出拆头 ONNX（并自动校验与 PyTorch 数值一致）
python pc/05_export_rknn_onnx.py --all

# 2) PC 端静态 INT8 量化（使用同一份 200 张 train 校准图）
python pc/06_quantize_pc_onnx.py --all

# 3) PC 端全量测评（产出 results/pc_benchmarks.json）
python pc/07_benchmark_pc.py --device cuda
```

### 阶段 6：Linux 转换 `.rknn`（FP16 + INT8）

1. 在 PC 上一键打包转换目录：
   ```powershell
   python rknn_convert/pack_for_rk3588.py --stage to-linux
   ```
2. 将 `transfer/to_linux/` 拷贝到你的 Linux 电脑/虚拟机（或直接拷到 RK3588 的 Linux 系统），安装依赖后执行批量转换：
   ```bash
   cd to_linux
   pip install -r requirements-linux-rknn.txt
   python3 rknn_convert/convert_to_rknn.py --mode both
   ```
   > 转换完成后会在 `exports/rknn/` 下生成每个模型的 `_fp16.rknn` 和 `_int8.rknn`。
   > 如果发现 VisDrone 小目标在 INT8 下掉点超过 3%，可以加 `--algorithm mmse` 重新转 INT8 对比。

### 阶段 7：RK3588 开发板真实 NPU 全量测评（表 2）

1. 在 PC 上打包板端测评包（把上一步生成的 `exports/rknn/` 拷回本机 `exports/rknn/`，或直接指定 `--rknn-dir`）：
   ```powershell
   python rknn_convert/pack_for_rk3588.py --stage to-rk3588
   ```
2. 将 `transfer/to_rk3588/` 拷到 RK3588 开发板并运行：
   ```bash
   cd to_rk3588
   pip install -r requirements-rk3588.txt
   # 确保已安装瑞芯微官方的 rknn_toolkit_lite2 wheel
   python3 rk3588/benchmark_rk3588.py \
       --rknn-dir rknn_models \
       --val-dir val_images \
       --gt-json visdrone_val_coco_gt.json \
       --core-mask NPU_CORE_0
   ```
   > 脚本会自动为每个 `.rknn` 模型启独立子进程，在真实 RK3588 单核 NPU 上跑完 548 张验证集，输出真实的 `mAP@0.5`、`mAP@0.5:0.95`、`Recall`、`NPU 纯推理 ms`、`端到端 FPS`、`VmHWM 峰值内存` 与 `CMA 增量`，写入 `results/rk3588_benchmarks.json`。

### 阶段 8：生成最终实验报告表格与高清对比图

把 RK3588 生成的 `results/rk3588_benchmarks.json` 拷回 PC 项目的 `results/` 目录，运行：

```powershell
python analysis/aggregate_and_plot.py
```

输出产物：
- `results/summary_report.md`：包含可直接放进报告的**表 1、表 2 Markdown 表格与自动提炼的关键结论**
- `results/pc_table.csv` & `results/rk3588_table.csv`：CSV 原始数据表
- `results/charts/01_pc_accuracy_vs_size.png`、`02_pc_pareto_map_fps.png`、`03_rk3588_fp16_vs_int8.png`：300 DPI 高清论文级配图

---

## 常见问题速查

| 现象 | 原因与解决方法 |
| :--- | :--- |
| 训练很慢 / `CUDA available: False` | 用到了系统自带的 CPU PyTorch，请先运行 `.\setup_env.ps1` 并激活 `.venv` |
| 训练 `YOLOv8l` 或蒸馏时报显存不足（OOM） | 8GB 显存可加 `--batch 4` 或 `--workers 2` |
| RK3588 上 INT8 掉点偏多 | 改用 `convert_to_rknn.py --algorithm mmse` 做均方误差校准；切勿绕过 `05_export_rknn_onnx.py` 直接用原生单输出 ONNX 转 RKNN |
| RK3588 端到端 FPS 提升不如纯 NPU 推理明显 | 属于正常现象（Amdahl 定律）：密集小目标在 Python 侧做后处理 NMS 有固定耗时，正好可以写进实验报告分析！ |
