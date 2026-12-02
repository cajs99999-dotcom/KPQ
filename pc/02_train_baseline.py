"""步骤 2：训练基准模型（① 教师 YOLOv8l 与 ② 普通学生对照组 YOLOv8s）。

说明：
- ② 普通学生对照组与步骤 3 的蒸馏学生使用完全一致的超参（seed、imgsz、batch、epochs、optimizer、lr0），
  确保后续对比“蒸馏前后精度变化”时严格控制变量。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import load_config, resolve_path, seed_everything


def check_device(device: str | None) -> str:
    if device is not None:
        return device
    if torch.cuda.is_available():
        print(f"[Device] 使用 GPU: {torch.cuda.get_device_name(0)}")
        return "0"
    print(
        "[WARNING] 当前 PyTorch 未检测到 CUDA GPU（将回退至 CPU，正式训练会极慢）！\n"
        "          如果本机有 RTX 4060，请先运行 .\\setup_env.ps1 安装 CUDA 版 PyTorch。"
    )
    return "cpu"


def train_one(
    weights: str,
    run_name: str,
    data_yaml: Path,
    runs_dir: Path,
    cfg: dict,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    workers: int,
) -> Path:
    print(f"\n================ 开始训练: {run_name} ({weights}) ================")
    model = YOLO(weights)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        seed=int(cfg["seed"]),
        deterministic=True,
        amp=bool(cfg["train"]["amp"]) and device != "cpu",
        optimizer=cfg["train"]["optimizer"],
        lr0=float(cfg["train"]["lr0"]),
        patience=int(cfg["train"]["patience"]),
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        plots=True,
    )
    best_pt = runs_dir / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = runs_dir / run_name / "weights" / "last.pt"
    print(f"[完成] {run_name} 权重保存于: {best_pt}")
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 ① 教师 YOLOv8l 和 ② 普通学生对照组 YOLOv8s")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument(
        "--role",
        type=str,
        choices=["teacher", "student", "both"],
        default="both",
        help="选择训练教师模型、普通学生对照组或两者依次训练",
    )
    parser.add_argument("--data", type=str, default=None, help="覆盖数据集 yaml 路径")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--batch", type=int, default=None, help="覆盖 batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="覆盖输入尺寸")
    parser.add_argument("--workers", type=int, default=None, help="覆盖 dataloader workers")
    parser.add_argument("--device", type=str, default=None, help="训练设备，如 0 或 cpu")
    parser.add_argument("--teacher-weights", type=str, default=None, help="覆盖教师初始权重")
    parser.add_argument("--student-weights", type=str, default=None, help="覆盖学生初始权重")
    parser.add_argument("--teacher-name", type=str, default="01_teacher_yolov8l", help="教师实验目录名")
    parser.add_argument("--student-name", type=str, default="02_student_base_yolov8s", help="普通学生实验目录名")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    data_yaml = Path(args.data).resolve() if args.data else resolve_path(cfg, cfg["dataset"]["yaml"])
    runs_dir = resolve_path(cfg, cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    epochs = args.epochs if args.epochs is not None else int(cfg["train"]["epochs"])
    batch = args.batch if args.batch is not None else int(cfg["train"]["batch"])
    imgsz = args.imgsz if args.imgsz is not None else int(cfg["imgsz"])
    workers = args.workers if args.workers is not None else int(cfg["train"]["workers"])
    device = check_device(args.device)

    teacher_w = args.teacher_weights or cfg["models"]["teacher"]
    student_w = args.student_weights or cfg["models"]["student"]

    if args.role in ("teacher", "both"):
        train_one(
            weights=teacher_w,
            run_name=args.teacher_name,
            data_yaml=data_yaml,
            runs_dir=runs_dir,
            cfg=cfg,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            workers=workers,
        )

    if args.role in ("student", "both"):
        train_one(
            weights=student_w,
            run_name=args.student_name,
            data_yaml=data_yaml,
            runs_dir=runs_dir,
            cfg=cfg,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            workers=workers,
        )


if __name__ == "__main__":
    main()
