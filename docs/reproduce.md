# 复现指南

本页说明如何重新生成已归档图表，以及如何运行当前代码的训练、压缩与双平台评测流程。所有命令均从仓库根目录执行；Windows 示例使用 PowerShell，板端示例使用 Bash。

## 1. 选择复现范围

| 目标 | 所需资源 | 入口 |
| --- | --- | --- |
| 根据归档 JSON 重建汇总表和三张图 | 普通电脑、Python；无需数据集、模型或 GPU | [轻量重建](#2-只从归档结果重建汇总) |
| 重新训练并评测 PC 模型 | VisDrone、预训练权重、CUDA GPU、PC 依赖 | [PC 流程](#4-pc-训练压缩与评测) |
| 重新转换并评测 RK3588 | 拆头 ONNX、校准图、Linux 转换环境、RK3588 实机 | [板端流程](#5-linux-转换与-rk3588-实测) |

仓库保留源代码、配置、实验结果和报告。完整数据集、训练权重、ONNX、RKNN、虚拟环境及跨端传输目录不随 Git 分发。克隆后可以直接重建汇总，但完整推理需要重新训练或自行准备对应权重。

## 2. 只从归档结果重建汇总

这一入口只读取两个已归档 JSON，并写出 Markdown、CSV 和图表。它不运行模型，也不重新测量精度或速度。

Windows：

```powershell
py -3.11 -m venv .venv-report
.\.venv-report\Scripts\python.exe -m pip install numpy pandas matplotlib PyYAML
.\.venv-report\Scripts\python.exe analysis/aggregate_and_plot.py --pc-json results/pc_benchmarks.json --rk3588-json results/rk3588_benchmarks.json --out-dir outputs/rebuilt-summary
```

Linux / macOS：

```bash
python3 -m venv .venv-report
.venv-report/bin/python -m pip install numpy pandas matplotlib PyYAML
.venv-report/bin/python analysis/aggregate_and_plot.py \
  --pc-json results/pc_benchmarks.json \
  --rk3588-json results/rk3588_benchmarks.json \
  --out-dir outputs/rebuilt-summary
```

输出位于 `outputs/rebuilt-summary/`，不会覆盖归档 JSON：

```text
outputs/rebuilt-summary/
├── summary_report.md
├── pc_table.csv
├── rk3588_table.csv
└── charts/
    ├── 01_pc_accuracy_vs_size.png
    ├── 02_pc_pareto_map_fps.png
    └── 03_rk3588_fp16_vs_int8.png
```

同时指定输入 JSON 和 `--out-dir` 是必要的：只设置输出目录时，脚本也会在该目录寻找输入。图表需要中文字体；Windows 可用微软雅黑，Linux 可使用 Noto Sans CJK。缺少字体影响文字显示，不改变 JSON 内的数值。

`analysis/generate_report_figures.py` 还会读取数据集、训练记录和模型，不能替代上述轻量入口。汇总脚本也不会自动重新生成 Word 课程报告。

## 3. 归档实验与当前配置的边界

归档结果来自 2026 年 12 月 2 日的一轮实验。下表根据当时保存的训练参数和 CSV 核对，训练记录本体保留在实验机器的 `runs/`，不随仓库分发。

| 阶段 | 归档运行参数 | 当前复现命令的处理 |
| --- | --- | --- |
| Teacher：YOLOv8l | 20 epochs、batch 4、640 | 显式指定 batch 4 |
| Student-Base：YOLOv8s | 20 epochs、batch 8、640 | 显式指定 20 / 8 / 640 |
| Student-KD：YOLOv8s | 20 epochs、batch 8、640 | 显式选择当前 LD 实现，见下文来源限制 |
| Base / KD 两条剪枝分支 | 30% 通道剪枝，10 epochs 微调、batch 8、lr0 0.002 | 显式覆盖配置中的 `finetune_batch: 16` |
| 共同训练设置 | seed 42、SGD、初始 lr0 0.01、AMP；`cos_lr: false` | 从 `config.yaml` 和训练器参数读取 |
| 量化校准 | 从 train 固定抽取 200 张图 | 数据准备脚本生成本机有效路径 |

**当前配置不能证明主 KD 历史训练的完整参数。** 当前 `config.yaml` 默认 `method: ld, dis_weight: 0.5`，但主 KD 的历史 `args.yaml` 没有保存自定义方法、教师路径和实际 KD 系数，训练 CSV 也没有独立 KD loss。归档 Native 对照记录了 `distill_model` 与 `dis=6.0`；主 KD 的方法身份和系数无法仅由这些记录完整重建。以下 LD 命令表示“运行当前代码的明确设置”，不承诺逐项重现归档主 KD 数值。

在当前 LD 实现中，分类蒸馏和定位蒸馏的系数分别为 `0.5 × dis_weight`。因此 `--dis-weight 0.5` 对应两项各 `0.25`，定位分布温度为 `2.0`。教师与学生读取同一批增强后的 640 图像；不能直接把教师改为 960 输入后继续使用当前逐网格 loss。

已知的研究限制也应随新实验保留记录：

- 当前 C2f 替换没有复制 BN 的 `eps`、`momentum`，因此不能把它称为已验证的严格无损替换。先修复并验证此项，再将新剪枝结果用于严格归因；修复后的结果需单独编号。
- 本轮只有一个随机种子，主 KD 的归档 mAP50 略低于 Base；不能将微小差异解释为稳定收益。
- 剪枝微调增加了训练预算。若要分离剪枝与额外训练的贡献，应补充未剪枝学生的等预算继续训练对照。

## 4. PC 训练、压缩与评测

完整重跑建议使用独立克隆目录。训练脚本默认复用固定实验名称并设置 `exist_ok=True`，直接在已有 `runs/` 上运行可能覆盖旧记录。下面使用默认配置和实验名称，以兼容后续批量导出、量化和评测；新评测 JSON 写入 `outputs/reproduced/`。

### 4.1 配置环境

Windows 环境脚本创建 `.venv`，安装 CUDA 版 PyTorch 和 PC 依赖，并输出 CUDA 检查结果：

```powershell
.\setup_env.ps1
.\.venv\Scripts\Activate.ps1
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

确认当前终端输出 `CUDA available: True` 后再启动 GPU 训练。环境脚本和 `requirements-pc.txt` 使用未完全锁定的版本范围，并不是历史环境锁文件。整理文档时 PC 环境的安装版本为：

| 包 | 本机环境快照 |
| --- | --- |
| PyTorch | `2.14.1+cu126` |
| Ultralytics | `8.4.225` |
| torch-pruning | 安装包元数据 `1.6.1` |
| ONNX | `1.23.2` |
| ONNX Runtime | `1.32.0` |

该快照用于定位兼容问题，不等同于完整历史依赖证明。当前蒸馏代码依赖 Ultralytics 的输出结构和内部训练器；升级后应先验证接口。为新实验保存实际环境：

```powershell
New-Item -ItemType Directory -Force outputs/reproduced | Out-Null
python -m pip freeze > outputs/reproduced/environment-pc.txt
Copy-Item config.yaml outputs/reproduced/config.used.yaml
git rev-parse HEAD > outputs/reproduced/source-commit.txt
```

### 4.2 准备数据与校准集

```powershell
python pc/01_prepare_visdrone.py
```

脚本调用已安装 Ultralytics 的 VisDrone 下载转换逻辑，写出本机数据配置、验证集 COCO GT 和校准清单。预期目录为：

```text
datasets/VisDrone/
├── images/train/    # 6471 张
├── images/val/      # 548 张
├── labels/train/
└── labels/val/
artifacts/
├── visdrone_val_coco_gt.json
├── calib_images/    # 200 张 train 图片
├── calib_list.txt   # 本机绝对路径
└── calib_list_rel.txt
```

已有 YOLO 格式数据可以执行 `python pc/01_prepare_visdrone.py --dataset-dir "你的数据集目录"`。同时将 `config.yaml` 的 `dataset.root` 改为该目录：后续评测和打包直接读取这个配置，而不是仅仅读取生成的 `datasets/VisDrone.yaml`。跨机器后重新生成本机校准清单，不能直接沿用原机器的绝对路径。

校准抽样为固定种子的随机抽样，不保证自动覆盖每个场景。验证集 GT 是 YOLO 标签转换后的 COCO 格式，不包含 VisDrone 原始忽略区域规则；结果用于本项目内部比较，不应直接标为 VisDrone 官方挑战赛指标。

### 4.3 训练教师与普通学生

```powershell
python pc/02_train_baseline.py --role teacher --epochs 20 --batch 4 --imgsz 640 --device 0
python pc/02_train_baseline.py --role student --epochs 20 --batch 8 --imgsz 640 --device 0
```

分别生成：

- `runs/01_teacher_yolov8l/weights/best.pt`
- `runs/02_student_base_yolov8s/weights/best.pt`

教师默认从 `yolov8l.pt`、学生默认从 `yolov8s.pt` 初始化。使用其他初始权重时可传 `--teacher-weights`、`--student-weights`。若显存不足，先确定 Base 与 KD 都能运行的共同 batch，再对齐两组配置；不要只缩小 KD 的 batch 后直接宣称严格控制变量。

### 4.4 运行当前 LD 蒸馏

```powershell
python pc/03_train_distill.py --method ld --dis-weight 0.5 --epochs 20 --batch 8 --imgsz 640 --device 0
```

默认教师为上一步的 Teacher `best.pt`，学生从 `yolov8s.pt` 初始化，输出为 `runs/03_student_kd_yolov8s/weights/best.pt`。教师在推理模式下冻结，训练结束后保存纯学生模型。

脚本还支持 `--method native` 和 `--method cwd`。它们属于不同实验，不应覆盖主 KD 目录；可用 `--name` 指定独立名称。更改名称后，批量导出和评测不会自动识别，需要显式传权重或调整对应实验映射。新运行应额外保存完整命令、教师和初始学生权重的 SHA-256，以及实际 KD 方法、权重、温度与 loss 曲线。

### 4.5 结构化剪枝与微调

```powershell
python pc/04_prune_and_finetune.py --source base --ch-sparsity 0.30 --round-to 8 --importance l1 --epochs 10 --batch 8 --lr0 0.002 --imgsz 640 --device 0
python pc/04_prune_and_finetune.py --source kd --ch-sparsity 0.30 --round-to 8 --importance l1 --epochs 10 --batch 8 --lr0 0.002 --imgsz 640 --device 0
```

输出包括 `04_student_pruned_raw`、`05_student_pruned_ft`、`07_combo_pruned_raw` 和 `07_combo_kd_pruned_ft` 四个目录。`--epochs 0` 只生成未微调权重。这里保留的是当前剪枝流程；其 C2f / BN 一致性限制见第 3 节。

### 4.6 导出、量化和 PC 评测

```powershell
python pc/05_export_rknn_onnx.py --all --imgsz 640 --opset 12
python pc/06_quantize_pc_onnx.py --all --imgsz 640 --method minmax
python pc/07_benchmark_pc.py --device cuda --imgsz 640 --warmup-iters 30 --speed-iters 200 --output outputs/reproduced/pc_benchmarks.json
```

- 拆头导出默认覆盖六个模型：Teacher、Base、KD、Pruned-Raw、Pruned-FT、Combo 浮点前体，写入 `exports/onnx/`。`07_combo_pruned_raw` 不在批量导出映射中。
- PC 静态 INT8 转换覆盖 Base、KD、Pruned-FT 和 Combo，写入 `exports/onnx_int8/`。
- PC 评测计划包含九行：其中 INT8 只评 Base 和 Combo，执行后端固定为 `CPUExecutionProvider`；它们不是 RTX 4060 的 INT8 基准。PyTorch FP32 / FP16 行才使用 CUDA。
- 脚本会跳过缺失权重，看到“完成”不等于九行齐全。检查输出 JSON 的标签与数量；重跑时使用新的输出路径，避免增量更新保留旧记录。

只检查共享数据与后处理流程时可以使用 `--device cpu`，FP16 行会跳过，速度结果不能与 GPU 归档值等同。

## 5. Linux 转换与 RK3588 实测

### 5.1 从 PC 打包转换输入

```powershell
python rknn_convert/pack_for_rk3588.py --stage to-linux
```

将生成的 `transfer/to_linux/` 整个目录复制到 Linux 转换机器。目录包含拆头 ONNX、校准图片、配置及转换所需脚本。打包会刷新其目标子目录，传输目录应作为可重新生成的工作副本使用。

以下示例延续默认 `config.yaml`。打包器目前会复制仓库根目录的 `config.yaml`；使用自定义 `--config` 时，不能假设传输包内的配置已自动同步，需核对包内相对目录和配置。

### 5.2 在 Linux 生成 RKNN

```bash
cd to_linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux-rknn.txt
python rknn_convert/convert_to_rknn.py --mode both --algorithm normal
```

`rknn-toolkit2` 需要与转换机器的架构、Python 和板端 Runtime 兼容。归档环境使用 RKNN 工具链 / Runtime `2.3.2`，依赖文件的 `>=2.2.0` 并不会锁定到这一版本；正式比较前记录实际安装版本和驱动版本。目标设备、输入尺寸与量化类型由配置读取，转换脚本没有 `--imgsz` 参数。

脚本对校准图执行 Letterbox，生成 `exports/rknn/*_fp16.rknn` 和 `*_int8.rknn`。六个 ONNX 都存在时，`--mode both` 应产生十二个 RKNN 文件。可用 `--onnx` 只转一个模型，或用 `--mode fp16` / `--mode int8` 只转一种精度。

### 5.3 打包板端验证集与模型

将转换产生的 `exports/rknn/` 复制回 PC 仓库的同名目录，再执行：

```powershell
python rknn_convert/pack_for_rk3588.py --stage to-rk3588
```

RKNN 文件在其他目录时，添加 `--rknn-dir "模型目录"`。生成的 `transfer/to_rk3588/` 应含 `rknn_models/`、548 张 `val_images/`、`visdrone_val_coco_gt.json` 和评测代码。打包警告缺文件时先补齐，不能把空模型目录视为已完成部署包。

### 5.4 RK3588 实机评测

复制整个板端包后，在 RK3588 上运行：

```bash
cd to_rk3588
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rk3588.txt
# 另行安装匹配本机 Python / aarch64 / Runtime 的 rknn-toolkit-lite2 wheel。
python rk3588/benchmark_rk3588.py \
  --rknn-dir rknn_models \
  --val-dir val_images \
  --gt-json visdrone_val_coco_gt.json \
  --core-mask NPU_CORE_0 \
  --warmup-iters 30 \
  --speed-iters 200 \
  --output results/rk3588_benchmarks.json
```

`requirements-rk3588.txt` 不安装 Lite2 本体；先确保运行环境能导入 `rknnlite.api`。脚本逐个启动独立子进程，以同一 NPU 核设置评测。失败模型会被跳过，结束后检查 JSON 是否包含预期十二行，并保留错误日志。

### 5.5 汇总本次新结果

将板端 JSON 复制到 PC 的 `outputs/reproduced/rk3588_benchmarks.json`，运行：

```powershell
python analysis/aggregate_and_plot.py --pc-json outputs/reproduced/pc_benchmarks.json --rk3588-json outputs/reproduced/rk3588_benchmarks.json --out-dir outputs/reproduced/summary
```

新结果与 `results/` 中的归档数据分别保存。比较前记录设备、依赖版本、源码提交、所有命令、配置、校准清单和模型哈希。

## 6. 读取结果时保持相同口径

- **精度**：全部 548 张验证图使用 640 Letterbox，候选阈值 `conf=0.001`、NMS IoU `0.65`、输出上限 `max_det=300`。随后使用 `pycocotools` 的 COCO 评测逻辑；模型输出上限不等于 COCO 评测器的 `maxDets` 设置。
- **P / R**：当前代码从精度阶段的预测结果中按 `conf=0.25` 筛选，以匹配 IoU `0.5` 做类别宏平均。它不是重新按测速 NMS IoU `0.45` 生成的一套部署预测。
- **速度**：batch 1、预热 30 次、计时 200 帧；使用 `conf=0.25`、NMS IoU `0.45`。分别记录推理调用耗时与包含前后处理的端到端耗时。频率、温度、驱动和后台负载均应随测量记录。
- **内存**：PyTorch 的峰值分配显存、PC 进程 RSS 与 RK3588 `VmHWM` 是不同指标。ORT 当前与其他 PC 测试共用进程，峰值 RSS 可能继承先前高水位；`CMA` 差值为零也不能证明 NPU 没有分配缓冲。
- **文件体积**：比较时注明 `.pt`、`.onnx`、`.rknn` 以及数值精度，避免把格式变化算成单一压缩算法的收益。
- **结论**：归档值是一次实测结果。重新生成相同 JSON 的表格不等于重新验证训练或板端性能；新测量应作为新的实验记录保留。
