"""步骤 7：PC 端统一评测（自动生成表 1 所需的全部核心四件套指标）。

评测范围：
- PyTorch FP32（① Teacher, ② Student-Base, ③ Student-KD, ④ Pruned-Raw, ⑤ Pruned-FT, ⑦ Combo-FP32）
- PyTorch FP16（⑥ Quant-FP16）
- ONNX Runtime INT8（⑥ Quant-INT8, ⑦ Combo-INT8）

统一严谨口径：
1. 精度（mAP@0.5 / mAP@0.5:0.95 / Precision / Recall）：全部走 common/postprocess.py + common/coco_eval.py，
   与 RK3588 板端评测 100% 同一套代码；
2. 体积与算力：记录磁盘文件 MB，以及统一在 1x3x640x640 下测得的 Params(M) 和 GFLOPs；
3. 速度：预热 30 帧后测 200 帧，GPU 严格使用 torch.cuda.synchronize()，拆出“纯推理 ms”与“端到端 ms/FPS”；
4. 峰值显存/内存：GPU 用 torch.cuda.max_memory_allocated()，CPU/ORT 用操作系统进程峰值常驻内存（Peak RSS）。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch_pruning as tp
from tqdm import tqdm
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.coco_eval import dets_to_coco_records, evaluate_coco_predictions
from common.config_utils import get_file_size_mb, load_config, resolve_path
from common.postprocess import (
    decode_fused_output,
    decode_split_outputs,
    preprocess_nchw_fp32,
    scale_boxes_to_orig,
)


def model_path_for_report(path: Path) -> str:
    """使用仓库相对路径，外部权重只记录文件名。"""
    return path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else path.name


def get_process_peak_rss_mb() -> float:
    """跨平台获取当前进程峰值物理内存（MB），无需额外依赖。"""
    if os.name == "nt":
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        h_proc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
        return 0.0
    else:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(usage / 1024.0, 2)


def measure_params_and_gflops(pt_path: Path, imgsz: int = 640) -> tuple[float, float]:
    """统计模型在 1x3ximgszximgsz 下的 Params(M) 和 GFLOPs。"""
    yolo = YOLO(str(pt_path))
    model = deepcopy(yolo.model).cpu().float().eval()
    dummy = torch.randn(1, 3, imgsz, imgsz)
    macs, params = tp.utils.count_ops_and_params(model, dummy)
    return round(params / 1e6, 3), round(macs * 2.0 / 1e9, 3)


def benchmark_pytorch(
    tag: str,
    group_label: str,
    pt_path: Path,
    val_images_dir: Path,
    gt_json_path: Path,
    cfg: dict[str, Any],
    precision: str = "fp32",
    device_str: str = "cuda",
    onnx_ref_path: Path | None = None,
) -> dict[str, Any]:
    imgsz = int(cfg["imgsz"])
    eval_cfg = cfg["eval"]
    use_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    use_fp16 = precision == "fp16" and use_cuda
    actual_precision = "FP16" if use_fp16 else "FP32"

    params_m, gflops = measure_params_and_gflops(pt_path, imgsz=imgsz)

    yolo = YOLO(str(pt_path))
    model = deepcopy(yolo.model).float().eval()
    if hasattr(model, "fuse"):
        model.fuse()
    model.to(device)
    if use_fp16:
        model.half()

    gt_dict = json.loads(gt_json_path.read_text(encoding="utf-8"))
    images_meta = gt_dict["images"]

    # 1. 全验证集高精度推理评测 mAP / P / R
    predictions: list[dict[str, Any]] = []
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for item in tqdm(images_meta, desc=f"[PC {tag} mAP]", leave=False):
            img_path = val_images_dir / item["file_name"]
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            inp_np, ratio, pad, orig_shape = preprocess_nchw_fp32(img_bgr, imgsz=imgsz)
            inp_t = torch.from_numpy(inp_np).to(device)
            if use_fp16:
                inp_t = inp_t.half()
            out = model(inp_t)
            fused = out[0] if isinstance(out, (tuple, list)) else out
            dets = decode_fused_output(
                fused.float().cpu().numpy(),
                conf_thresh=float(eval_cfg["map_conf"]),
                iou_thresh=float(eval_cfg["map_iou"]),
                max_det=int(eval_cfg["max_det"]),
                multi_label=True,
            )
            dets_orig = scale_boxes_to_orig(dets, ratio, pad, orig_shape)
            predictions.extend(dets_to_coco_records(item["id"], dets_orig))

    metrics = evaluate_coco_predictions(
        gt_json_path=gt_json_path,
        predictions=predictions,
        conf_pr=float(eval_cfg["speed_conf"]),
        iou_pr=0.50,
    )

    # 2. 速度与峰值显存测评（预热 + 真实部署阈值测纯推理与端到端）
    sample_imgs = []
    for item in images_meta[: min(len(images_meta), 32)]:
        im = cv2.imread(str(val_images_dir / item["file_name"]))
        if im is not None:
            sample_imgs.append(im)

    warmup = int(eval_cfg["warmup_iters"])
    iters = int(eval_cfg["speed_iters"])
    with torch.no_grad():
        for i in range(warmup):
            inp_np, _, _, _ = preprocess_nchw_fp32(sample_imgs[i % len(sample_imgs)], imgsz=imgsz)
            inp_t = torch.from_numpy(inp_np).to(device)
            if use_fp16:
                inp_t = inp_t.half()
            _ = model(inp_t)
        if use_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        infer_times = []
        e2e_times = []
        for i in range(iters):
            im = sample_imgs[i % len(sample_imgs)]
            t0 = time.perf_counter()
            inp_np, ratio, pad, orig_shape = preprocess_nchw_fp32(im, imgsz=imgsz)
            inp_t = torch.from_numpy(inp_np).to(device)
            if use_fp16:
                inp_t = inp_t.half()
            if use_cuda:
                torch.cuda.synchronize(device)
            t_inf0 = time.perf_counter()
            out = model(inp_t)
            if use_cuda:
                torch.cuda.synchronize(device)
            t_inf1 = time.perf_counter()
            fused = out[0] if isinstance(out, (tuple, list)) else out
            dets = decode_fused_output(
                fused.float().cpu().numpy(),
                conf_thresh=float(eval_cfg["speed_conf"]),
                iou_thresh=float(eval_cfg["speed_iou"]),
                max_det=int(eval_cfg["max_det"]),
                multi_label=False,
            )
            _ = scale_boxes_to_orig(dets, ratio, pad, orig_shape)
            t1 = time.perf_counter()
            infer_times.append((t_inf1 - t_inf0) * 1000.0)
            e2e_times.append((t1 - t0) * 1000.0)

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if use_cuda
        else get_process_peak_rss_mb()
    )
    infer_ms = float(np.mean(infer_times))
    e2e_ms = float(np.mean(e2e_times))

    pt_mb = get_file_size_mb(pt_path)
    onnx_mb = get_file_size_mb(onnx_ref_path) if (onnx_ref_path and onnx_ref_path.exists()) else None
    # FP16 使用 FP16 权重文件大小（.pt 经 strip_optimizer 存为 FP16），FP32 优先对比标准部署 .onnx
    reported_mb = pt_mb if use_fp16 else (onnx_mb if onnx_mb is not None else pt_mb)

    return {
        "tag": tag,
        "group": group_label,
        "platform": "PC-GPU" if use_cuda else "PC-CPU",
        "backend": f"PyTorch {actual_precision}",
        "model_file": model_path_for_report(pt_path),
        "file_size_mb": round(reported_mb, 2),
        "pt_size_mb": round(pt_mb, 2),
        "onnx_size_mb": round(onnx_mb, 2) if onnx_mb is not None else None,
        "params_m": params_m,
        "gflops": gflops,
        **metrics,
        "infer_ms": round(infer_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "infer_fps": round(1000.0 / max(infer_ms, 1e-6), 2),
        "e2e_fps": round(1000.0 / max(e2e_ms, 1e-6), 2),
        "peak_mem_mb": peak_mem_mb,
        "mem_unit": "VRAM(MB)" if use_cuda else "PeakRSS(MB)",
    }


def benchmark_onnx(
    tag: str,
    group_label: str,
    onnx_path: Path,
    val_images_dir: Path,
    gt_json_path: Path,
    cfg: dict[str, Any],
    backend_label: str = "ORT INT8 (CPU)",
    ref_pt_path: Path | None = None,
) -> dict[str, Any]:
    imgsz = int(cfg["imgsz"])
    eval_cfg = cfg["eval"]

    params_m, gflops = (
        measure_params_and_gflops(ref_pt_path, imgsz=imgsz)
        if (ref_pt_path and ref_pt_path.exists())
        else (None, None)
    )

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    in_name = sess.get_inputs()[0].name

    gt_dict = json.loads(gt_json_path.read_text(encoding="utf-8"))
    images_meta = gt_dict["images"]

    # 1. 全验证集统一 mAP 评测
    predictions: list[dict[str, Any]] = []
    for item in tqdm(images_meta, desc=f"[PC {tag} mAP]", leave=False):
        img_bgr = cv2.imread(str(val_images_dir / item["file_name"]))
        if img_bgr is None:
            continue
        inp_np, ratio, pad, orig_shape = preprocess_nchw_fp32(img_bgr, imgsz=imgsz)
        outs = sess.run(None, {in_name: inp_np})
        dets = decode_split_outputs(
            outs,
            conf_thresh=float(eval_cfg["map_conf"]),
            iou_thresh=float(eval_cfg["map_iou"]),
            max_det=int(eval_cfg["max_det"]),
            multi_label=True,
        )
        dets_orig = scale_boxes_to_orig(dets, ratio, pad, orig_shape)
        predictions.extend(dets_to_coco_records(item["id"], dets_orig))

    metrics = evaluate_coco_predictions(
        gt_json_path=gt_json_path,
        predictions=predictions,
        conf_pr=float(eval_cfg["speed_conf"]),
        iou_pr=0.50,
    )

    # 2. 速度评测
    sample_imgs = []
    for item in images_meta[: min(len(images_meta), 32)]:
        im = cv2.imread(str(val_images_dir / item["file_name"]))
        if im is not None:
            sample_imgs.append(im)

    warmup = int(eval_cfg["warmup_iters"])
    iters = int(eval_cfg["speed_iters"])
    for i in range(warmup):
        inp_np, _, _, _ = preprocess_nchw_fp32(sample_imgs[i % len(sample_imgs)], imgsz=imgsz)
        _ = sess.run(None, {in_name: inp_np})

    infer_times = []
    e2e_times = []
    for i in range(iters):
        im = sample_imgs[i % len(sample_imgs)]
        t0 = time.perf_counter()
        inp_np, ratio, pad, orig_shape = preprocess_nchw_fp32(im, imgsz=imgsz)
        t_inf0 = time.perf_counter()
        outs = sess.run(None, {in_name: inp_np})
        t_inf1 = time.perf_counter()
        dets = decode_split_outputs(
            outs,
            conf_thresh=float(eval_cfg["speed_conf"]),
            iou_thresh=float(eval_cfg["speed_iou"]),
            max_det=int(eval_cfg["max_det"]),
            multi_label=False,
        )
        _ = scale_boxes_to_orig(dets, ratio, pad, orig_shape)
        t1 = time.perf_counter()
        infer_times.append((t_inf1 - t_inf0) * 1000.0)
        e2e_times.append((t1 - t0) * 1000.0)

    infer_ms = float(np.mean(infer_times))
    e2e_ms = float(np.mean(e2e_times))
    onnx_mb = get_file_size_mb(onnx_path)

    return {
        "tag": tag,
        "group": group_label,
        "platform": "PC-CPU(ORT)",
        "backend": backend_label,
        "model_file": model_path_for_report(onnx_path),
        "file_size_mb": round(onnx_mb, 2),
        "pt_size_mb": None,
        "onnx_size_mb": round(onnx_mb, 2),
        "params_m": params_m,
        "gflops": gflops,
        **metrics,
        "infer_ms": round(infer_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "infer_fps": round(1000.0 / max(infer_ms, 1e-6), 2),
        "e2e_fps": round(1000.0 / max(e2e_ms, 1e-6), 2),
        "peak_mem_mb": get_process_peak_rss_mb(),
        "mem_unit": "PeakRSS(MB)",
    }


def upsert_results(out_json: Path, new_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if out_json.exists():
        for row in json.loads(out_json.read_text(encoding="utf-8")):
            existing[row["tag"]] = row
    for rec in new_records:
        existing[rec["tag"]] = rec
    merged = list(existing.values())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="PC 端统一评测脚本（输出表 1 JSON 数据）")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--val-dir", type=str, default=None, help="覆盖验证集图片目录")
    parser.add_argument("--gt-json", type=str, default=None, help="覆盖 COCO GT JSON 路径")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch 评测设备：cuda 或 cpu")
    parser.add_argument("--imgsz", type=int, default=None, help="覆盖输入分辨率（默认读取 config.yaml）")
    parser.add_argument("--speed-iters", type=int, default=None, help="覆盖测速迭代次数")
    parser.add_argument("--warmup-iters", type=int, default=None, help="覆盖预热次数")
    parser.add_argument("--output", type=str, default=None, help="输出 JSON 路径")
    parser.add_argument("--smoke-test", action="store_true", help="指向冒烟数据集与快速测速配置")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.speed_iters is not None:
        cfg["eval"]["speed_iters"] = args.speed_iters
    if args.warmup_iters is not None:
        cfg["eval"]["warmup_iters"] = args.warmup_iters

    runs_dir = resolve_path(cfg, cfg["paths"]["runs_dir"])
    exports_dir = resolve_path(cfg, cfg["paths"]["exports_dir"])
    artifacts_dir = resolve_path(cfg, cfg["paths"]["artifacts_dir"])
    results_dir = resolve_path(cfg, cfg["paths"]["results_dir"])

    if args.smoke_test:
        val_dir = Path(args.val_dir).resolve() if args.val_dir else resolve_path(cfg, "datasets/VisDrone_smoke/images/val")
        gt_json = Path(args.gt_json).resolve() if args.gt_json else artifacts_dir / "visdrone_smoke_val_coco_gt.json"
    else:
        val_dir = Path(args.val_dir).resolve() if args.val_dir else resolve_path(cfg, cfg["dataset"]["root"]) / "images/val"
        gt_json = Path(args.gt_json).resolve() if args.gt_json else artifacts_dir / "visdrone_val_coco_gt.json"

    out_json = Path(args.output).resolve() if args.output else results_dir / "pc_benchmarks.json"

    plan = [
        ("pt", "01_teacher_fp32", "① Teacher (YOLOv8l)", runs_dir / "01_teacher_yolov8l/weights/best.pt", "fp32", exports_dir / "onnx/01_teacher_yolov8l.onnx"),
        ("pt", "02_student_base_fp32", "② Student-Base (YOLOv8s)", runs_dir / "02_student_base_yolov8s/weights/best.pt", "fp32", exports_dir / "onnx/02_student_base_yolov8s.onnx"),
        ("pt", "03_student_kd_fp32", "③ Student-KD (YOLOv8s)", runs_dir / "03_student_kd_yolov8s/weights/best.pt", "fp32", exports_dir / "onnx/03_student_kd_yolov8s.onnx"),
        ("pt", "04_pruned_raw_fp32", "④ Pruned-Raw (未微调)", runs_dir / "04_student_pruned_raw/weights/best.pt", "fp32", exports_dir / "onnx/04_student_pruned_raw.onnx"),
        ("pt", "05_pruned_ft_fp32", "⑤ Pruned-FT (微调恢复)", runs_dir / "05_student_pruned_ft/weights/best.pt", "fp32", exports_dir / "onnx/05_student_pruned_ft.onnx"),
        ("pt", "06_quant_fp16", "⑥ Quant-FP16 (YOLOv8s)", runs_dir / "02_student_base_yolov8s/weights/best.pt", "fp16", exports_dir / "onnx/02_student_base_yolov8s.onnx"),
        ("onnx", "06_quant_ort_int8", "⑥ Quant-INT8 (YOLOv8s)", exports_dir / "onnx_int8/02_student_base_yolov8s_int8.onnx", "int8", runs_dir / "02_student_base_yolov8s/weights/best.pt"),
        ("pt", "07_combo_fp32", "⑦ Combo-FP32 (蒸馏+剪枝微调)", runs_dir / "07_combo_kd_pruned_ft/weights/best.pt", "fp32", exports_dir / "onnx/07_combo_kd_pruned_ft.onnx"),
        ("onnx", "07_combo_ort_int8", "⑦ Combo-INT8 (三合一)", exports_dir / "onnx_int8/07_combo_kd_pruned_ft_int8.onnx", "int8", runs_dir / "07_combo_kd_pruned_ft/weights/best.pt"),
    ]

    records = []
    for kind, tag, label, model_path, prec, ref_path in plan:
        if not model_path.exists():
            print(f"[跳过] {tag}: 未找到模型文件 {model_path}")
            continue
        if prec == "fp16" and not (args.device.startswith("cuda") and torch.cuda.is_available()):
            print(f"[跳过] {tag}: FP16 推理测评需要 CUDA GPU")
            continue

        print(f"\n>>> 正在评测 [{label}] ({model_path.name}, {prec.upper()}) ...")
        if kind == "pt":
            rec = benchmark_pytorch(
                tag=tag,
                group_label=label,
                pt_path=model_path,
                val_images_dir=val_dir,
                gt_json_path=gt_json,
                cfg=cfg,
                precision=prec,
                device_str=args.device,
                onnx_ref_path=ref_path,
            )
        else:
            rec = benchmark_onnx(
                tag=tag,
                group_label=label,
                onnx_path=model_path,
                val_images_dir=val_dir,
                gt_json_path=gt_json,
                cfg=cfg,
                backend_label="ONNX Runtime INT8",
                ref_pt_path=ref_path,
            )
        records.append(rec)
        print(
            f"    mAP@0.5={rec['mAP50']:.4f} | mAP@0.5:0.95={rec['mAP50_95']:.4f} | "
            f"P={rec['precision']:.4f} | R={rec['recall']:.4f} | "
            f"Size={rec['file_size_mb']}MB | Infer={rec['infer_ms']}ms | E2E={rec['e2e_ms']}ms ({rec['e2e_fps']} FPS)"
        )

    if records:
        upsert_results(out_json, records)
        print(f"\n[完成] PC 端评测结果已写入: {out_json}")
    else:
        print("\n[提示] 未找到可评测模型，请先完成前序步骤。")


if __name__ == "__main__":
    main()
