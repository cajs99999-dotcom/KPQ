"""RK3588 开发板端真实 NPU 评测脚本（零 PyTorch 依赖，输出表 2 完整数据）。

运行环境：RK3588 Linux（Debian / Ubuntu aarch64），安装 rknn-toolkit-lite2 + opencv + numpy + pycocotools。

严谨设计亮点：
1. 在真实 RK3588 NPU 上遍历全部 548 张 VisDrone val 图像，用与 PC 100% 相同的
   common/postprocess.py 和 common/coco_eval.py 算出真实板端 mAP@0.5 / mAP@0.5:0.95 / Precision / Recall；
2. 批量模式默认对每个 .rknn 启动独立子进程评测，保证每个模型测得的进程峰值内存（VmHWM）
   与 CMA 显存增量完全隔离、不被前一个大模型的高水位污染；
3. 严格区分“纯 NPU 推理耗时 (infer_ms)”与“端到端总耗时 (e2e_ms = 前处理 + NPU推理 + 解码NMS)”，
   便于你在实验报告中深入分析 Amdahl 定律（后处理占比）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.coco_eval import dets_to_coco_records, evaluate_coco_predictions
from common.config_utils import get_file_size_mb, load_config
from common.postprocess import decode_split_outputs, preprocess_nhwc_uint8, scale_boxes_to_orig


def read_proc_status_kb(key: str) -> float:
    """读取 Linux /proc/self/status 中的 VmRSS 或 VmHWM（返回 MB）。"""
    status_file = Path("/proc/self/status")
    if not status_file.exists():
        return 0.0
    for line in status_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(f"{key}:"):
            parts = line.split()
            if len(parts) >= 2:
                return round(float(parts[1]) / 1024.0, 2)
    return 0.0


def read_cma_free_mb() -> float | None:
    """读取 Linux /proc/meminfo 中的 CmaFree（MB），用于估算 RK3588 NPU CMA 显存占用。"""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("CmaFree:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / 1024.0
    return None


def resolve_core_mask(rknn_lite_cls, mask_name: str):
    mapping = {
        "NPU_CORE_0": rknn_lite_cls.NPU_CORE_0,
        "NPU_CORE_1": rknn_lite_cls.NPU_CORE_1,
        "NPU_CORE_2": rknn_lite_cls.NPU_CORE_2,
        "NPU_CORE_0_1": rknn_lite_cls.NPU_CORE_0_1,
        "NPU_CORE_0_1_2": rknn_lite_cls.NPU_CORE_0_1_2,
        "NPU_CORE_AUTO": rknn_lite_cls.NPU_CORE_AUTO,
    }
    return mapping.get(mask_name, rknn_lite_cls.NPU_CORE_0)


def infer_group_label(stem: str) -> tuple[str, str]:
    prec = "INT8" if stem.endswith("_int8") else ("FP16" if stem.endswith("_fp16") else "RKNN")
    base = stem.replace("_int8", "").replace("_fp16", "")
    names = {
        "01_teacher_yolov8l": "① Teacher (YOLOv8l)",
        "02_student_base_yolov8s": "② Student-Base (YOLOv8s)",
        "03_student_kd_yolov8s": "③ Student-KD (YOLOv8s)",
        "04_student_pruned_raw": "④ Pruned-Raw (未微调)",
        "05_student_pruned_ft": "⑤ Pruned-FT (微调恢复)",
        "07_combo_kd_pruned_ft": "⑦ Combo (三合一)",
    }
    label = names.get(base, base)
    return f"{label} [{prec}]", prec


def benchmark_single_rknn(
    rknn_path: Path,
    val_dir: Path,
    gt_json_path: Path,
    cfg: dict[str, Any],
    core_mask_name: str,
) -> dict[str, Any]:
    try:
        from rknnlite.api import RKNNLite
    except ImportError as e:
        raise ImportError(
            "未检测到 rknn-toolkit-lite2！请在 RK3588 开发板上安装对应版本的 wheel：\n"
            "  pip install rknn_toolkit_lite2-*.whl"
        ) from e

    imgsz = int(cfg["imgsz"])
    eval_cfg = cfg["eval"]
    gt_dict = json.loads(gt_json_path.read_text(encoding="utf-8"))
    images_meta = gt_dict["images"]

    cma_before = read_cma_free_mb()
    rss_before = read_proc_status_kb("VmRSS")

    rknn_lite = RKNNLite(verbose=False)
    ret = rknn_lite.load_rknn(str(rknn_path))
    if ret != 0:
        raise RuntimeError(f"load_rknn 失败: {rknn_path}, code={ret}")

    core_mask = resolve_core_mask(RKNNLite, core_mask_name)
    ret = rknn_lite.init_runtime(core_mask=core_mask)
    if ret != 0:
        raise RuntimeError(f"init_runtime 失败: code={ret}")

    try:
        # 1. 全验证集（548张）真实 NPU 推理测 mAP / Precision / Recall
        predictions: list[dict[str, Any]] = []
        for item in tqdm(images_meta, desc=f"[RK3588 {rknn_path.stem} mAP]", leave=False):
            img_bgr = cv2.imread(str(val_dir / item["file_name"]))
            if img_bgr is None:
                continue
            inp_nhwc, ratio, pad, orig_shape = preprocess_nhwc_uint8(img_bgr, imgsz=imgsz)
            outputs = rknn_lite.inference(inputs=[inp_nhwc], data_format=["nhwc"])
            dets = decode_split_outputs(
                outputs,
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

        # 2. 速度评测（预热 + 真实部署阈值测纯 NPU 延迟与端到端延迟）
        sample_imgs = []
        for item in images_meta[: min(len(images_meta), 32)]:
            im = cv2.imread(str(val_dir / item["file_name"]))
            if im is not None:
                sample_imgs.append(im)

        warmup = int(eval_cfg["warmup_iters"])
        iters = int(eval_cfg["speed_iters"])
        for i in range(warmup):
            inp_nhwc, _, _, _ = preprocess_nhwc_uint8(sample_imgs[i % len(sample_imgs)], imgsz=imgsz)
            _ = rknn_lite.inference(inputs=[inp_nhwc], data_format=["nhwc"])

        infer_times = []
        e2e_times = []
        for i in range(iters):
            im = sample_imgs[i % len(sample_imgs)]
            t0 = time.perf_counter()
            inp_nhwc, ratio, pad, orig_shape = preprocess_nhwc_uint8(im, imgsz=imgsz)
            t_inf0 = time.perf_counter()
            outputs = rknn_lite.inference(inputs=[inp_nhwc], data_format=["nhwc"])
            t_inf1 = time.perf_counter()
            dets = decode_split_outputs(
                outputs,
                conf_thresh=float(eval_cfg["speed_conf"]),
                iou_thresh=float(eval_cfg["speed_iou"]),
                max_det=int(eval_cfg["max_det"]),
                multi_label=False,
            )
            _ = scale_boxes_to_orig(dets, ratio, pad, orig_shape)
            t1 = time.perf_counter()
            infer_times.append((t_inf1 - t_inf0) * 1000.0)
            e2e_times.append((t1 - t0) * 1000.0)

        cma_after = read_cma_free_mb()
        vm_hwm_mb = read_proc_status_kb("VmHWM")
        rss_after = read_proc_status_kb("VmRSS")
        cma_used_mb = (
            round(max(0.0, cma_before - cma_after), 2)
            if (cma_before is not None and cma_after is not None)
            else None
        )
    finally:
        rknn_lite.release()

    infer_ms = float(np.mean(infer_times))
    e2e_ms = float(np.mean(e2e_times))
    label, prec = infer_group_label(rknn_path.stem)

    return {
        "tag": rknn_path.stem,
        "group": label,
        "platform": f"RK3588-NPU({core_mask_name})",
        "backend": f"RKNN {prec}",
        "model_file": rknn_path.name,
        "file_size_mb": round(get_file_size_mb(rknn_path), 2),
        **metrics,
        "infer_ms": round(infer_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "infer_fps": round(1000.0 / max(infer_ms, 1e-6), 2),
        "e2e_fps": round(1000.0 / max(e2e_ms, 1e-6), 2),
        "peak_mem_mb": vm_hwm_mb,
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "cma_delta_mb": cma_used_mb,
        "mem_unit": "VmHWM(MB)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RK3588 板端真实 NPU 全量评测脚本（输出表 2 JSON）")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--rknn-dir", type=str, default="rknn_models", help="存放 .rknn 模型的目录")
    parser.add_argument("--single-model", type=str, default=None, help="仅评测单个 .rknn（子进程隔离用）")
    parser.add_argument("--val-dir", type=str, default="val_images", help="548 张验证集图片目录")
    parser.add_argument("--gt-json", type=str, default="visdrone_val_coco_gt.json", help="COCO GT JSON 路径")
    parser.add_argument("--core-mask", type=str, default=None, help="NPU 核掩码（默认 NPU_CORE_0 单核）")
    parser.add_argument("--speed-iters", type=int, default=None, help="覆盖测速迭代次数")
    parser.add_argument("--warmup-iters", type=int, default=None, help="覆盖预热次数")
    parser.add_argument("--output", type=str, default="results/rk3588_benchmarks.json", help="输出 JSON 路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.speed_iters is not None:
        cfg["eval"]["speed_iters"] = args.speed_iters
    if args.warmup_iters is not None:
        cfg["eval"]["warmup_iters"] = args.warmup_iters

    core_mask_name = args.core_mask or cfg["rknn"]["core_mask"]
    val_dir = Path(args.val_dir).resolve()
    gt_json = Path(args.gt_json).resolve()
    out_json = Path(args.output).resolve()

    if args.single_model:
        rec = benchmark_single_rknn(
            rknn_path=Path(args.single_model).resolve(),
            val_dir=val_dir,
            gt_json_path=gt_json,
            cfg=cfg,
            core_mask_name=core_mask_name,
        )
        print("SINGLE_RESULT_JSON:" + json.dumps(rec, ensure_ascii=False))
        return

    rknn_dir = Path(args.rknn_dir).resolve()
    rknn_files = sorted(rknn_dir.glob("*.rknn"))
    if not rknn_files:
        raise FileNotFoundError(f"未在 {rknn_dir} 中找到任何 .rknn 文件")

    all_records = []
    for rf in rknn_files:
        print(f"\n>>> 启动独立子进程评测 RK3588 NPU 模型: {rf.name} (core={core_mask_name}) ...")
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single-model",
            str(rf),
            "--val-dir",
            str(val_dir),
            "--gt-json",
            str(gt_json),
            "--core-mask",
            core_mask_name,
        ]
        if args.config:
            cmd.extend(["--config", args.config])
        if args.speed_iters is not None:
            cmd.extend(["--speed-iters", str(args.speed_iters)])
        if args.warmup_iters is not None:
            cmd.extend(["--warmup-iters", str(args.warmup_iters)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"[错误] 评测 {rf.name} 失败:\n{proc.stderr}")
            continue

        rec = None
        for line in proc.stdout.splitlines():
            if line.startswith("SINGLE_RESULT_JSON:"):
                rec = json.loads(line[len("SINGLE_RESULT_JSON:"):])
        if rec is None:
            print(f"[警告] 未解析到 {rf.name} 的输出 JSON")
            continue

        all_records.append(rec)
        print(
            f"    mAP@0.5={rec['mAP50']:.4f} | mAP@0.5:0.95={rec['mAP50_95']:.4f} | "
            f"R={rec['recall']:.4f} | Size={rec['file_size_mb']}MB | "
            f"NPU={rec['infer_ms']}ms | E2E={rec['e2e_ms']}ms ({rec['e2e_fps']} FPS) | "
            f"VmHWM={rec['peak_mem_mb']}MB | CMAΔ={rec['cma_delta_mb']}MB"
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[完成] RK3588 全部评测结果已保存至: {out_json}")
    print("       请将该 JSON 文件拷回 PC 的 results/ 目录，运行 analysis/aggregate_and_plot.py 生成图表！")


if __name__ == "__main__":
    main()
