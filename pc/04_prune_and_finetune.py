"""步骤 4：结构化通道剪枝 + 微调恢复（产出 ④ Pruned-Raw、⑤ Pruned-FT，以及 ⑦ Combo 剪枝微调版）。

核心要点：
1. 使用 torch-pruning (DepGraph) 执行真正的“结构化通道剪枝”，物理删除冗余卷积通道；
2. 保护 Detect 检测头最终输出层（保证 reg=4*16=64 通道、cls=nc 通道不变），并设 round_to=8 对齐
   GPU Tensor Core 与 RK3588 NPU 硬件通道要求；
3. 同步更新 C2f 模块的隐藏通道属性 c，防止导出或前向切分出错；
4. 剪枝完成后立刻保存一份“未微调原始权重”（④ Pruned-Raw）供对比掉点，再使用自定义
   PrunedDetectionTrainer 直接微调剪枝后的网络结构（避免 Ultralytics 从 yaml 重建覆盖剪枝结构），
   产出微调恢复后的权重（⑤ Pruned-FT / ⑦ Combo 前体）。
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.block import C2f
from ultralytics.nn.modules.head import Detect

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import load_config, resolve_path, seed_everything
from common.pruning_modules import C2f_v2, replace_c2f_with_v2


def sync_c2f_channels(model: nn.Module) -> None:
    """剪枝后同步所有 C2f / C2f_v2 模块的 self.c 属性。"""
    for m in model.modules():
        if isinstance(m, C2f):
            out_ch = m.cv1.conv.out_channels
            if out_ch % 2 != 0:
                raise RuntimeError(f"C2f cv1 输出通道数为奇数 ({out_ch})，无法均分 chunk(2, 1)")
            m.c = out_ch // 2
        elif isinstance(m, C2f_v2):
            m.c = m.cv1.conv.out_channels


def collect_ignored_layers(model: nn.Module) -> list[nn.Module]:
    """收集剪枝时必须保护的层：Detect 最终 reg/cls 输出卷积以及 DFL 固定积分层。"""
    ignored: list[nn.Module] = []
    for m in model.modules():
        if isinstance(m, Detect):
            for seq in m.cv2:
                ignored.append(seq[-1])  # 4 * reg_max (64)
            for seq in m.cv3:
                ignored.append(seq[-1])  # num_classes (10)
            if hasattr(m, "dfl") and isinstance(m.dfl, nn.Module):
                ignored.append(m.dfl)
            if getattr(m, "end2end", False):
                for seq in getattr(m, "one2one_cv2", []):
                    ignored.append(seq[-1])
                for seq in getattr(m, "one2one_cv3", []):
                    ignored.append(seq[-1])
    return ignored


def save_pruned_checkpoint(model: nn.Module, save_path: Path, src_ckpt_meta: dict | None = None) -> None:
    """按 Ultralytics 兼容格式保存剪枝后的纯推理/微调权重（保留真实剪枝结构）。"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    m_copy = deepcopy(model).cpu().float()
    if hasattr(m_copy, "criterion"):
        m_copy.criterion = None
    for p in m_copy.parameters():
        p.requires_grad = False

    ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": m_copy.half(),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": (src_ckpt_meta or {}).get("train_args", {}),
    }
    torch.save(ckpt, str(save_path))
    mb = save_path.stat().st_size / (1024 * 1024)
    print(f"[保存] 剪枝权重已保存至: {save_path} ({mb:.2f} MB)")


def prune_yolov8_model(
    weights_path: Path,
    imgsz: int = 640,
    ch_sparsity: float = 0.30,
    round_to: int = 8,
    importance_type: str = "l1",
    iterative_steps: int = 1,
) -> tuple[nn.Module, dict]:
    """对 YOLOv8 检测模型执行结构化通道剪枝，返回剪枝后的 DetectionModel 和前后统计信息。"""
    src_ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    yolo = YOLO(str(weights_path))
    model = deepcopy(yolo.model).cpu().float()

    # 将 C2f 无损替换为无 chunk 切分的 C2f_v2，规避 torch-pruning DepGraph 的 chunk 索引越界问题
    n_rep = replace_c2f_with_v2(model)
    print(f"[预处理] 已无损替换 {n_rep} 个 C2f 模块为 C2f_v2（解除 chunk 通道耦合）")

    model.train()  # train 模式下 Detect 只走 cv2/cv3，避免 DepGraph 追踪非可微后处理锚框

    for p in model.parameters():
        p.requires_grad = True

    example_inputs = torch.randn(1, 3, imgsz, imgsz)
    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)

    ignored_layers = collect_ignored_layers(model)
    p_norm = 1 if importance_type == "l1" else 2
    imp = tp.importance.MagnitudeImportance(p=p_norm)

    # round_to 设为 >= 8 且偶数，同时满足 C2f chunk(2) 偶通道与 RK3588 NPU 硬件对齐
    effective_round_to = max(2, int(round_to))
    if effective_round_to % 2 != 0:
        effective_round_to += 1

    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs=example_inputs,
        importance=imp,
        iterative_steps=iterative_steps,
        pruning_ratio=ch_sparsity,
        ignored_layers=ignored_layers,
        round_to=effective_round_to,
    )

    for _ in range(iterative_steps):
        pruner.step()

    sync_c2f_channels(model)

    # 前向冒烟校验（train 与 eval 双模式均验证一次）
    with torch.no_grad():
        _ = model(example_inputs)
        model.eval()
        _ = model(example_inputs)
        model.train()

    pruned_macs, pruned_params = tp.utils.count_ops_and_params(model, example_inputs)
    stats = {
        "base_params_m": round(base_params / 1e6, 4),
        "pruned_params_m": round(pruned_params / 1e6, 4),
        "params_reduction_pct": round((1.0 - pruned_params / base_params) * 100.0, 2),
        "base_gflops": round(base_macs * 2.0 / 1e9, 4),
        "pruned_gflops": round(pruned_macs * 2.0 / 1e9, 4),
        "gflops_reduction_pct": round((1.0 - pruned_macs / base_macs) * 100.0, 2),
        "src_ckpt_meta": src_ckpt if isinstance(src_ckpt, dict) else {},
    }

    print(
        f"\n[剪枝完成] 通道剪枝率={ch_sparsity:.0%}, round_to={effective_round_to}\n"
        f"  Params : {stats['base_params_m']:.2f}M -> {stats['pruned_params_m']:.2f}M "
        f"(-{stats['params_reduction_pct']:.1f}%)\n"
        f"  GFLOPs : {stats['base_gflops']:.2f}G -> {stats['pruned_gflops']:.2f}G "
        f"(-{stats['gflops_reduction_pct']:.1f}%)"
    )
    return model, stats


class PrunedDetectionTrainer(DetectionTrainer):
    """直接微调已剪枝的 DetectionModel 实例，跳过从 yaml 重新构建网络的步骤。"""

    def __init__(self, pruned_model: nn.Module, overrides: dict | None = None, _callbacks=None):
        self._pruned_model = pruned_model
        super().__init__(overrides=overrides, _callbacks=_callbacks)

    def setup_model(self):
        self.model = self._pruned_model
        return None


def finetune_pruned_model(
    pruned_model: nn.Module,
    data_yaml: Path,
    runs_dir: Path,
    run_name: str,
    cfg: dict,
    epochs: int,
    batch: int,
    imgsz: int,
    lr0: float,
    device: str,
    workers: int,
) -> Path:
    print(f"\n================ 开始剪枝后微调恢复: {run_name} (epochs={epochs}, lr0={lr0}) ================")
    m_ft = deepcopy(pruned_model).cpu().float()
    m_ft.criterion = None
    for p in m_ft.parameters():
        p.requires_grad = True

    overrides = {
        "model": cfg["models"]["student"],  # 占位，实际被 PrunedDetectionTrainer.setup_model 替换为 m_ft
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": workers,
        "seed": int(cfg["seed"]),
        "deterministic": True,
        "amp": bool(cfg["train"]["amp"]) and device != "cpu",
        "optimizer": cfg["train"]["optimizer"],
        "lr0": lr0,
        "warmup_epochs": 2.0,
        "patience": int(cfg["train"]["patience"]),
        "project": str(runs_dir),
        "name": run_name,
        "exist_ok": True,
        "plots": True,
    }
    trainer = PrunedDetectionTrainer(pruned_model=m_ft, overrides=overrides)
    trainer.train()

    best_pt = runs_dir / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = runs_dir / run_name / "weights" / "last.pt"
    print(f"[完成] 剪枝微调恢复权重保存于: {best_pt}")
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8 结构化通道剪枝与微调恢复")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument(
        "--source",
        type=str,
        choices=["base", "kd"],
        default="base",
        help="剪枝来源：base（对应 ④/⑤ 仅剪枝）或 kd（对应 ⑦ 三合一：先蒸馏再剪枝微调）",
    )
    parser.add_argument("--weights", type=str, default=None, help="手动指定待剪枝权重 (.pt)，优先级高于 --source")
    parser.add_argument("--data", type=str, default=None, help="覆盖数据集 yaml 路径")
    parser.add_argument("--ch-sparsity", type=float, default=None, help="覆盖通道剪枝率（默认 0.30）")
    parser.add_argument("--round-to", type=int, default=None, help="覆盖通道对齐倍数（默认 8）")
    parser.add_argument("--importance", type=str, choices=["l1", "l2"], default=None, help="通道重要性指标")
    parser.add_argument("--epochs", type=int, default=None, help="微调恢复轮数（设 0 可跳过微调）")
    parser.add_argument("--batch", type=int, default=None, help="微调 batch size")
    parser.add_argument("--lr0", type=float, default=None, help="微调初始学习率")
    parser.add_argument("--imgsz", type=int, default=None, help="输入尺寸")
    parser.add_argument("--workers", type=int, default=None, help="dataloader workers")
    parser.add_argument("--device", type=str, default=None, help="训练设备，如 0 或 cpu")
    parser.add_argument("--raw-name", type=str, default=None, help="未微调剪枝权重的保存目录名")
    parser.add_argument("--ft-name", type=str, default=None, help="微调后剪枝权重的实验目录名")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    runs_dir = resolve_path(cfg, cfg["paths"]["runs_dir"])
    data_yaml = Path(args.data).resolve() if args.data else resolve_path(cfg, cfg["dataset"]["yaml"])

    if args.weights:
        src_pt = Path(args.weights).resolve()
    elif args.source == "base":
        src_pt = runs_dir / "02_student_base_yolov8s" / "weights" / "best.pt"
    else:
        src_pt = runs_dir / "03_student_kd_yolov8s" / "weights" / "best.pt"

    if not src_pt.exists():
        raise FileNotFoundError(f"未找到待剪枝源权重: {src_pt}")

    raw_name = args.raw_name or (
        "04_student_pruned_raw" if args.source == "base" else "07_combo_pruned_raw"
    )
    ft_name = args.ft_name or (
        "05_student_pruned_ft" if args.source == "base" else "07_combo_kd_pruned_ft"
    )

    ch_sparsity = args.ch_sparsity if args.ch_sparsity is not None else float(cfg["prune"]["ch_sparsity"])
    round_to = args.round_to if args.round_to is not None else int(cfg["prune"]["round_to"])
    importance = args.importance or str(cfg["prune"]["importance"])
    imgsz = args.imgsz if args.imgsz is not None else int(cfg["imgsz"])
    epochs = args.epochs if args.epochs is not None else int(cfg["prune"]["finetune_epochs"])
    batch = args.batch if args.batch is not None else int(cfg["prune"]["finetune_batch"])
    lr0 = args.lr0 if args.lr0 is not None else float(cfg["prune"]["finetune_lr0"])
    workers = args.workers if args.workers is not None else int(cfg["train"]["workers"])
    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    pruned_model, stats = prune_yolov8_model(
        weights_path=src_pt,
        imgsz=imgsz,
        ch_sparsity=ch_sparsity,
        round_to=round_to,
        importance_type=importance,
    )

    raw_pt = runs_dir / raw_name / "weights" / "best.pt"
    save_pruned_checkpoint(pruned_model, raw_pt, stats["src_ckpt_meta"])

    if epochs > 0:
        finetune_pruned_model(
            pruned_model=pruned_model,
            data_yaml=data_yaml,
            runs_dir=runs_dir,
            run_name=ft_name,
            cfg=cfg,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            lr0=lr0,
            device=device,
            workers=workers,
        )
    else:
        print("[提示] --epochs 0，已跳过微调恢复，仅保存未微调剪枝权重。")


if __name__ == "__main__":
    main()
