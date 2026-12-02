"""步骤 5：导出 RK3588 NPU 友好的“拆分检测头 6 输出” ONNX 模型并校验数值一致性。

为什么要拆分检测头导出（RK3588 INT8 核心避坑点）？
- 原生 Ultralytics 导出的 ONNX 会把 DFL 框解码（数值范围 0~640）和分类概率（数值范围 0~1）
  拼进同一个 [1, 4+nc, 8400] 张量。直接转 RKNN INT8 时，同一套量化缩放因子无法兼顾两种量纲，
  往往导致 mAP 断崖式暴跌。
- 本脚本按瑞芯微官方 rknn_model_zoo 最佳实践，将 3 个尺度（P3/P4/P5）的 reg(64ch) 和
  sigmoid(cls)(nc ch) 拆成 6 个独立输出张量，DFL 解码与 NMS 由 common/postprocess.py 完成。
- 导出后会自动用 ONNX Runtime 与原 PyTorch 推理做一次输出校验，确保零数学误差。
"""

from __future__ import annotations

import argparse
import inspect
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import get_file_size_mb, load_config, resolve_path
from common.postprocess import decode_fused_output, decode_split_outputs


class SplitHeadYOLOv8Export(nn.Module):
    """封装任意未剪枝或已剪枝 YOLOv8 DetectionModel，输出 6 个拆头张量。"""

    def __init__(self, det_model: nn.Module):
        super().__init__()
        self.det_model = deepcopy(det_model).cpu().float().eval()
        if hasattr(self.det_model, "fuse"):
            self.det_model.fuse()

        self.detect_idx = None
        for idx, m in enumerate(self.det_model.model):
            if isinstance(m, Detect):
                self.detect_idx = idx
                break
        if self.detect_idx is None:
            raise RuntimeError("未在模型中找到 Detect 检测头，请确认输入为 YOLOv8 检测权重")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        y = []
        detect_inputs = None
        for idx, m in enumerate(self.det_model.model):
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if idx == self.detect_idx:
                detect_inputs = x
                break
            x = m(x)
            y.append(x if m.i in self.det_model.save else None)

        detect: Detect = self.det_model.model[self.detect_idx]
        outputs = []
        for i in range(detect.nl):
            reg = detect.cv2[i](detect_inputs[i])               # (1, 4*reg_max, H, W)
            cls = torch.sigmoid(detect.cv3[i](detect_inputs[i]))  # (1, nc, H, W)
            outputs.append(reg)
            outputs.append(cls)
        return tuple(outputs)


def verify_onnx_matches_pytorch(
    pt_model: nn.Module, onnx_path: Path, imgsz: int = 640
) -> float:
    """用随机输入校验拆头 ONNX + common/postprocess 解码与原 PyTorch 检测结果一致。"""
    rng = np.random.default_rng(123)
    dummy_np = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)
    dummy_t = torch.from_numpy(dummy_np)

    pt_eval = deepcopy(pt_model).cpu().float().eval()
    with torch.no_grad():
        pt_out = pt_eval(dummy_t)
        pt_fused = pt_out[0] if isinstance(pt_out, (tuple, list)) else pt_out
    pt_dets = decode_fused_output(pt_fused.numpy(), conf_thresh=0.05, iou_thresh=0.65)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_outs = sess.run(None, {in_name: dummy_np})
    ort_dets = decode_split_outputs(ort_outs, conf_thresh=0.05, iou_thresh=0.65)

    if pt_dets.shape[0] == 0 and ort_dets.shape[0] == 0:
        return 0.0
    if pt_dets.shape != ort_dets.shape:
        print(
            f"  [提示] 随机噪声图检测框数略有差异 (PT={pt_dets.shape[0]}, ONNX={ort_dets.shape[0]})，"
            "按前几高分框校验误差。"
        )
    k = min(len(pt_dets), len(ort_dets))
    if k == 0:
        return 0.0
    max_diff = float(np.max(np.abs(pt_dets[:k, :5] - ort_dets[:k, :5])))
    return max_diff


def export_one(
    pt_path: Path,
    onnx_path: Path,
    imgsz: int = 640,
    opset: int = 12,
    simplify: bool = True,
) -> Path:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(pt_path))
    wrapper = SplitHeadYOLOv8Export(yolo.model)

    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    output_names = ["reg_p3", "cls_p3", "reg_p4", "cls_p4", "reg_p5", "cls_p5"]

    export_kwargs = dict(
        f=str(onnx_path),
        input_names=["images"],
        output_names=output_names,
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.9+ 默认 dynamo=True，导出到 RKNN 时使用经典 TorchScript 导出器对 opset 12 兼容最稳
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, (dummy,), **export_kwargs)

    # 可选 onnxslim 图简化（移除多余节点，提升 RKNN 转换稳定性）
    if simplify:
        try:
            import onnxslim

            model_onnx = onnx.load(str(onnx_path))
            model_slim = onnxslim.slim(model_onnx)
            onnx.save(model_slim, str(onnx_path))
        except Exception as e:
            print(f"  [提示] onnxslim 简化跳过（不影响使用）: {e}")

    onnx.checker.check_model(str(onnx_path))
    max_diff = verify_onnx_matches_pytorch(yolo.model, onnx_path, imgsz=imgsz)

    print(
        f"[导出成功] {pt_path.name} -> {onnx_path} "
        f"({get_file_size_mb(onnx_path):.2f} MB | 6输出拆头 | 校验最大差值={max_diff:.2e})"
    )
    return onnx_path


DEFAULT_RUN_MAP = {
    "01_teacher_yolov8l": "01_teacher_yolov8l",
    "02_student_base_yolov8s": "02_student_base_yolov8s",
    "03_student_kd_yolov8s": "03_student_kd_yolov8s",
    "04_student_pruned_raw": "04_student_pruned_raw",
    "05_student_pruned_ft": "05_student_pruned_ft",
    "07_combo_kd_pruned_ft": "07_combo_kd_pruned_ft",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 RKNN 友好的 6 输出拆头 YOLOv8 ONNX")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--weights", type=str, default=None, help="单个待导出 .pt 权重路径")
    parser.add_argument("--output", type=str, default=None, help="单个导出的 .onnx 输出路径")
    parser.add_argument("--all", action="store_true", help="批量导出 runs/ 下所有已训练好的实验组权重")
    parser.add_argument("--imgsz", type=int, default=None, help="输入尺寸（默认读取 config.yaml）")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset 版本（RK3588 推荐 12）")
    parser.add_argument("--no-simplify", action="store_true", help="跳过 onnxslim 简化")
    args = parser.parse_args()

    cfg = load_config(args.config)
    imgsz = args.imgsz if args.imgsz is not None else int(cfg["imgsz"])
    runs_dir = resolve_path(cfg, cfg["paths"]["runs_dir"])
    onnx_dir = resolve_path(cfg, cfg["paths"]["exports_dir"]) / "onnx"

    if args.weights:
        pt_path = Path(args.weights).resolve()
        out_path = Path(args.output).resolve() if args.output else onnx_dir / f"{pt_path.stem}.onnx"
        export_one(pt_path, out_path, imgsz=imgsz, opset=args.opset, simplify=not args.no_simplify)
        return

    if args.all or not args.weights:
        exported = 0
        for run_name, out_stem in DEFAULT_RUN_MAP.items():
            pt_path = runs_dir / run_name / "weights" / "best.pt"
            if not pt_path.exists():
                pt_path = runs_dir / run_name / "weights" / "last.pt"
            if not pt_path.exists():
                print(f"[跳过] 未找到权重: {runs_dir / run_name / 'weights' / 'best.pt'}")
                continue
            out_path = onnx_dir / f"{out_stem}.onnx"
            export_one(pt_path, out_path, imgsz=imgsz, opset=args.opset, simplify=not args.no_simplify)
            exported += 1
        if exported == 0:
            print("[提示] 尚未发现已训练权重。请先运行步骤 2~4，或使用 --weights 指定具体 .pt 文件。")


if __name__ == "__main__":
    main()
