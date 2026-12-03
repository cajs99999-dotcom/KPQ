"""生成课程实验报告所需的 6 张高清可视化图表（300 DPI）。

所有数据均直接从工程内真实文件读取（无硬编码编造）：
- artifacts/visdrone_val_coco_gt.json & datasets/VisDrone/images/val/
- runs/*/results.csv & runs/*/weights/best.pt
- results/pc_benchmarks.json & results/rk3588_benchmarks.json

输出目录：results/report_charts/
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.postprocess import decode_fused_output, preprocess_nchw_fp32, scale_boxes_to_orig

OUT_DIR = PROJECT_ROOT / "results" / "report_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8


# 3 组易辨认类别配色 (RGB 0~255)
# 0: pedestrian, 1: people -> 青蓝
# 2: bicycle, 6: tricycle, 7: awning-tricycle, 9: motor -> 明黄
# 3: car, 4: van, 5: truck, 8: bus -> 玫红
def cls_group_color_rgb(cid: int) -> tuple[int, int, int]:
    if cid in (0, 1):
        return (56, 208, 255)   # 青蓝：行人及其他人员
    if cid in (2, 6, 7, 9):
        return (255, 224, 51)   # 明黄：两轮及三轮车
    return (235, 90, 185)       # 玫红：汽车及其他四轮车辆


def draw_boxes_on_crop(
    crop_rgb: np.ndarray,
    boxes_xyxy: np.ndarray,
    cls_ids: np.ndarray,
    x0: int,
    y0: int,
    cw: int,
    ch: int,
) -> tuple[np.ndarray, int, int]:
    """在局部裁剪图上绘制中心落在区域内的检测框，返回 (绘制后RGB图, 局部目标数, 面积<1024目标数)。"""
    canvas = crop_rgb.copy()
    local_cnt = 0
    small_cnt = 0
    for box, cid in zip(boxes_xyxy, cls_ids):
        bx1, by1, bx2, by2 = box
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        if not (x0 <= cx <= x0 + cw and y0 <= cy <= y0 + ch):
            continue
        local_cnt += 1
        if (bx2 - bx1) * (by2 - by1) < 1024.0:
            small_cnt += 1
        rx1 = int(round(max(0.0, bx1 - x0)))
        ry1 = int(round(max(0.0, by1 - y0)))
        rx2 = int(round(min(cw - 1.0, bx2 - x0)))
        ry2 = int(round(min(ch - 1.0, by2 - y0)))
        col = cls_group_color_rgb(int(cid))
        # 先画黑细描边再画彩色框，确保在亮/暗背景都清晰
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (20, 20, 20), 3)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), col, 1)
    return canvas, local_cnt, small_cnt


def _add_class_group_legend(fig: plt.Figure) -> None:
    handles = [
        mpatches.Patch(facecolor=(56 / 255, 208 / 255, 1.0), edgecolor="#1E293B", linewidth=0.8, label="行人及其他人员"),
        mpatches.Patch(facecolor=(1.0, 224 / 255, 51 / 255), edgecolor="#1E293B", linewidth=0.8, label="两轮及三轮车"),
        mpatches.Patch(facecolor=(235 / 255, 90 / 255, 185 / 255), edgecolor="#1E293B", linewidth=0.8, label="汽车及其他四轮车辆"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.01),
    )


def gen_fig01_and_fig04() -> dict[str, int]:
    """生成图 1（VisDrone 航拍原图+局部真值）与图 4（普通学生 vs 剪枝微调局部检测对比）。"""
    gt = json.loads((PROJECT_ROOT / "artifacts" / "visdrone_val_coco_gt.json").read_text(encoding="utf-8"))
    target_name = "0000001_02999_d_0000005.jpg"
    im_meta = next(im for im in gt["images"] if im["file_name"] == target_name)
    im_id = im_meta["id"]
    anns = [a for a in gt["annotations"] if a["image_id"] == im_id]

    img_bgr = cv2.imread(str(PROJECT_ROOT / "datasets" / "VisDrone" / "images" / "val" / target_name))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H, W = img_rgb.shape[:2]

    # 480x270 局部放大窗口（与 1920x1080 同 16:9 比例，聚焦道路交叉口密集车流与行人）
    x0, y0, cw, ch = 500, 260, 480, 270

    gt_boxes = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns], dtype=np.float32)
    gt_cids = np.array([a["category_id"] for a in anns], dtype=np.int32)

    full_vis = img_rgb.copy()
    cv2.rectangle(full_vis, (x0, y0), (x0 + cw, y0 + ch), (240, 108, 24), 10)
    crop_rgb = img_rgb[y0 : y0 + ch, x0 : x0 + cw]
    crop_gt, local_gt_cnt, local_small_cnt = draw_boxes_on_crop(crop_rgb, gt_boxes, gt_cids, x0, y0, cw, ch)

    # --- 图 1 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.45), dpi=300)
    ax1.imshow(full_vis)
    ax1.set_title(f"原始航拍图（{W}×{H}）· 橙框为放大区域", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#0F172A")
    ax1.axis("off")

    ax2.imshow(crop_gt)
    ax2.set_title(f"局部真值标注 · {local_gt_cnt} 个目标（{local_small_cnt} 个面积 < 32×32 px）", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#0F172A")
    ax2.axis("off")

    _add_class_group_legend(fig)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(OUT_DIR / "fig01_visdrone_sample.png", facecolor="white")
    plt.close(fig)

    # --- 图 4：同一张图普通学生 FP32 vs 剪枝微调 FP32 预测对比 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp_np, ratio, pad, orig_hw = preprocess_nchw_fp32(img_bgr, imgsz=640)
    inp_t = torch.from_numpy(inp_np).to(device)

    def predict_pt(pt_rel: str) -> np.ndarray:
        m = YOLO(str(PROJECT_ROOT / pt_rel)).model.to(device).float().eval()
        with torch.no_grad():
            out = m(inp_t)
            fused = out[0] if isinstance(out, (tuple, list)) else out
        dets = decode_fused_output(fused.detach().cpu().numpy(), conf_thresh=0.25, iou_thresh=0.45, max_det=300, multi_label=False)
        return scale_boxes_to_orig(dets, ratio, pad, orig_hw)

    dets_base = predict_pt("runs/02_student_base_yolov8s/weights/best.pt")
    dets_pruned = predict_pt("runs/05_student_pruned_ft/weights/best.pt")

    crop_base, local_base_cnt, _ = draw_boxes_on_crop(crop_rgb, dets_base[:, :4], dets_base[:, 5], x0, y0, cw, ch)
    crop_pruned, local_pruned_cnt, _ = draw_boxes_on_crop(crop_rgb, dets_pruned[:, :4], dets_pruned[:, 5], x0, y0, cw, ch)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.45), dpi=300)
    ax1.imshow(crop_base)
    ax1.set_title(f"普通学生 FP32 · 全图 {len(dets_base)} 框 / 局部 {local_base_cnt} 框", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#0F172A")
    ax1.axis("off")

    ax2.imshow(crop_pruned)
    ax2.set_title(f"剪枝微调 FP32 · 全图 {len(dets_pruned)} 框 / 局部 {local_pruned_cnt} 框", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#0F172A")
    ax2.axis("off")

    _add_class_group_legend(fig)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(OUT_DIR / "fig04_pruning_visual_compare.png", facecolor="white")
    plt.close(fig)

    stats = {
        "full_gt": len(anns),
        "crop_x0": x0,
        "crop_y0": y0,
        "crop_w": cw,
        "crop_h": ch,
        "local_gt": local_gt_cnt,
        "local_gt_small": local_small_cnt,
        "base_full_dets": len(dets_base),
        "base_local_dets": local_base_cnt,
        "pruned_full_dets": len(dets_pruned),
        "pruned_local_dets": local_pruned_cnt,
    }
    print("[Fig01 & Fig04]", json.dumps(stats, ensure_ascii=False))
    return stats


def gen_fig02_experiment_matrix() -> None:
    """生成图 2：七组实验权重来源与对照关系图。"""
    fig, ax = plt.subplots(figsize=(12.4, 5.2), dpi=300)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def card(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(x + 0.22, y + h * 0.64, title, fontsize=11.5, fontweight="bold", color="#0F172A", va="center")
        ax.text(x + 0.22, y + h * 0.28, sub, fontsize=9.5, color="#334155", va="center")

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", ly_off: float = 0.16) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color="#475569", lw=1.5),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly_off, label, fontsize=9.0, color="#334155", ha="center", va="center")

    # 上行：教师 -> 蒸馏学生 -> 三合一组合
    card(0.4, 3.65, 2.75, 1.15, "① 教师模型", "YOLOv8l · 训练 20 轮", "#F1F5F9", "#475569")
    card(4.65, 3.65, 2.85, 1.15, "③ 蒸馏学生", "YOLOv8s · 蒸馏训练 20 轮", "#ECFEFF", "#0E7490")
    card(9.05, 3.65, 2.95, 1.15, "⑦ 三合一组合", "蒸馏权重 → 剪枝微调 → INT8", "#FFF7ED", "#C2410C")

    arrow(3.22, 4.22, 4.58, 4.22, "定位 + 软标签指导")
    arrow(7.57, 4.22, 8.98, 4.22, "剪枝 30%\n微调 10 轮", ly_off=0.25)

    # 中行：普通学生 -> 直接剪枝 -> 剪枝微调
    card(0.4, 1.90, 2.75, 1.15, "② 普通学生（基准）", "YOLOv8s · 独立训练 20 轮", "#EFF6FF", "#1D4ED8")
    card(4.65, 1.90, 2.85, 1.15, "④ 直接剪枝（裸剪）", "删 30% 通道，不微调", "#ECFDF5", "#047857")
    card(9.05, 1.90, 2.95, 1.15, "⑤ 剪枝后微调", "追加 10 轮恢复训练", "#ECFDF5", "#047857")

    arrow(3.22, 2.48, 4.58, 2.48, "通道剪枝 30%")
    arrow(7.57, 2.48, 8.98, 2.48, "微调恢复 10 轮")

    # 下行：单独量化分支（从 ② 分出）
    card(4.65, 0.25, 2.85, 1.15, "⑥ 单独量化", "复用 ② 权重：FP16 vs INT8", "#FFF7ED", "#C2410C")
    # 折线箭头 ② -> ⑥
    ax.plot([3.65, 3.65], [2.48, 0.82], color="#475569", lw=1.5)
    ax.annotate(
        "", xy=(4.58, 0.82), xytext=(3.65, 0.82),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color="#475569", lw=1.5),
    )

    # 右下角对照说明框
    note_box = mpatches.FancyBboxPatch(
        (8.15, 0.25), 3.85, 1.15,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1, linestyle="--",
    )
    ax.add_patch(note_box)
    ax.text(
        8.35, 0.83,
        "四条核心对照逻辑：\n"
        "• 看蒸馏：② vs ③（同结构零开销）\n"
        "• 看剪枝与恢复：② → ④ → ⑤\n"
        "• 看量化：同权重 FP16 vs INT8（含⑥）\n"
        "• 看组合：⑤ INT8 vs ⑦ INT8（同体积）",
        fontsize=8.6, color="#334155", va="center", linespacing=1.35,
    )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig02_experiment_matrix.png", facecolor="white")
    plt.close(fig)
    print("[Fig02] Saved fig02_experiment_matrix.png")


def gen_fig03_training_curves() -> None:
    """生成图 3：初始训练 20 轮与剪枝后微调 10 轮验证 mAP50-95 曲线。"""
    def load_curve(run_name: str) -> tuple[list[int], list[float]]:
        p = PROJECT_ROOT / "runs" / run_name / "results.csv"
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
        epochs = [int(r["epoch"].strip()) for r in rows]
        vals = [float(r["metrics/mAP50-95(B)"].strip()) * 100.0 for r in rows]
        return epochs, vals

    e_t, v_t = load_curve("01_teacher_yolov8l")
    e_b, v_b = load_curve("02_student_base_yolov8s")
    e_kd, v_kd = load_curve("03_student_kd_yolov8s")
    e_nat, v_nat = load_curve("03_student_kd_native_dis6_archive")
    e_p5, v_p5 = load_curve("05_student_pruned_ft")
    e_p7, v_p7 = load_curve("07_combo_kd_pruned_ft")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    # 左图 (a)
    ax1.plot(e_t, v_t, color="#0F172A", lw=2.2, label="教师 YOLOv8l")
    ax1.plot(e_b, v_b, color="#1D4ED8", lw=2.0, marker="o", markevery=3, markersize=4.5, markerfacecolor="white", label="普通学生 YOLOv8s")
    ax1.plot(e_kd, v_kd, color="#0F766E", lw=2.0, linestyle="--", marker="D", markevery=3, markersize=4.2, markerfacecolor="white", label="最终蒸馏学生（定位+软标签）")
    ax1.plot(e_nat, v_nat, color="#C2410C", lw=1.8, linestyle=":", label="原生特征蒸馏（dis=6 归档）")
    ax1.set_title("(a) 教师与学生的初始训练（20 轮）", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("训练器验证 mAP50–95 (%)")
    ax1.set_xlim(1, 20)
    ax1.set_xticks([1, 5, 10, 15, 20])
    ax1.set_ylim(8, 28)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper left")

    # 右图 (b)
    ax2.plot(e_p5, v_p5, color="#1D4ED8", lw=2.1, marker="o", markevery=2, markersize=4.8, markerfacecolor="white", label="普通学生剪枝微调 (⑤)")
    ax2.plot(e_p7, v_p7, color="#0F766E", lw=2.1, linestyle="--", marker="D", markevery=2, markersize=4.5, markerfacecolor="white", label="蒸馏学生剪枝微调 (⑦ 前体)")
    ax2.set_title("(b) 30% 通道剪枝后的微调恢复（10 轮）", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.set_xlabel("微调轮次 (Epoch)")
    ax2.set_ylabel("训练器验证 mAP50–95 (%)")
    ax2.set_xlim(1, 10)
    ax2.set_xticks([1, 2, 4, 6, 8, 10])
    ax2.set_ylim(8, 18.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=9.0, loc="lower right")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig03_training_curves.png", facecolor="white")
    plt.close(fig)
    print("[Fig03] Saved fig03_training_curves.png")


def gen_fig05_pc_benchmark() -> None:
    """生成图 5：PC 端 6 种代表配置的端到端 FPS 与 mAP50 横向对比。"""
    pc_rows = json.loads((PROJECT_ROOT / "results" / "pc_benchmarks.json").read_text(encoding="utf-8"))
    by_tag = {r["tag"]: r for r in pc_rows}
    order = [
        ("01_teacher_fp32", "① 教师模型 · GPU FP32", "#1E4E79"),
        ("02_student_base_fp32", "② 普通学生 · GPU FP32", "#1E4E79"),
        ("06_quant_fp16", "⑥ 单独量化 · GPU FP16", "#0F766E"),
        ("06_quant_ort_int8", "⑥ 单独量化 · CPU INT8", "#C2591A"),
        ("07_combo_fp32", "⑦ 蒸馏+剪枝微调 · GPU FP32", "#1E4E79"),
        ("07_combo_ort_int8", "⑦ 三合一 · CPU INT8", "#C2591A"),
    ]
    labels = [lbl for _, lbl, _ in order][::-1]
    colors = [col for _, _, col in order][::-1]
    fps_vals = [by_tag[t]["e2e_fps"] for t, _, _ in order][::-1]
    map_vals = [by_tag[t]["mAP50"] * 100.0 for t, _, _ in order][::-1]

    y = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300, sharey=True)

    bars1 = ax1.barh(y, fps_vals, height=0.58, color=colors, alpha=0.92)
    ax1.set_title("端到端帧率 (FPS，越高越快)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.set_xlim(0, 140)
    ax1.set_xticks([0, 40, 80, 120])
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.8)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, v in zip(bars1, fps_vals):
        ax1.text(v + 2.5, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", ha="left", fontsize=9.5, color="#0F172A")

    bars2 = ax2.barh(y, map_vals, height=0.58, color=colors, alpha=0.92)
    ax2.set_title("检测精度 mAP50 (%)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.set_xlim(0, 52)
    ax2.set_xticks([0, 15, 30, 45])
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, v in zip(bars2, map_vals):
        ax2.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=9.5, color="#0F172A")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig05_pc_benchmark.png", facecolor="white")
    plt.close(fig)
    print("[Fig05] Saved fig05_pc_benchmark.png")


def gen_fig06_rk3588_tradeoff() -> None:
    """生成图 6：RK3588 单核 NPU 的精度—帧率权衡连线图（FP16 空心圆 -> INT8 实心圆）。"""
    rk_rows = json.loads((PROJECT_ROOT / "results" / "rk3588_benchmarks.json").read_text(encoding="utf-8"))
    by_tag = {r["tag"]: r for r in rk_rows}

    pairs = [
        (
            "01_teacher_yolov8l_fp16", "01_teacher_yolov8l_int8",
            "① 教师 YOLOv8l", "#1E4E79",
            (10, 10), (10, -16),
        ),
        (
            "02_student_base_yolov8s_fp16", "02_student_base_yolov8s_int8",
            "② 普通学生 YOLOv8s", "#0F766E",
            (10, 10), (-14, -22),
        ),
        (
            "07_combo_kd_pruned_ft_fp16", "07_combo_kd_pruned_ft_int8",
            "⑦ 三合一（蒸馏+剪枝微调）", "#C2591A",
            (10, 10), (-56, -22),
        ),
    ]

    fig, ax = plt.subplots(figsize=(11.4, 4.9), dpi=300)

    for fp16_tag, int8_tag, name, color, off_fp16, off_int8 in pairs:
        r16 = by_tag[fp16_tag]
        r8 = by_tag[int8_tag]
        x16, y16 = r16["e2e_fps"], r16["mAP50"] * 100.0
        x8, y8 = r8["e2e_fps"], r8["mAP50"] * 100.0

        ax.plot([x16, x8], [y16, y8], color=color, lw=2.2, zorder=2)
        ax.scatter([x16], [y16], s=95, facecolor="white", edgecolor=color, linewidth=2.2, zorder=3)
        ax.scatter([x8], [y8], s=95, facecolor=color, edgecolor=color, linewidth=1.8, zorder=3)

        ax.annotate(
            f"{name} [FP16]\n{x16:.2f} FPS / {y16:.2f}% / {r16['file_size_mb']:.1f} MiB",
            (x16, y16), textcoords="offset points", xytext=off_fp16,
            fontsize=8.8, color=color, fontweight="bold",
        )
        ax.annotate(
            f"[INT8] {x8:.2f} FPS / {y8:.2f}% / {r8['file_size_mb']:.1f} MiB",
            (x8, y8), textcoords="offset points", xytext=off_int8,
            fontsize=8.8, color=color, fontweight="bold",
        )

    # 补充 ⑤ 剪枝微调 INT8 参照点（贴近 ⑦ INT8，清晰标出两者接近）
    r5 = by_tag["05_student_pruned_ft_int8"]
    ax.scatter([r5["e2e_fps"]], [r5["mAP50"] * 100.0], s=65, marker="^", facecolor="#475569", edgecolor="#0F172A", zorder=4)
    ax.annotate(
        f"⑤ 剪枝微调 [INT8]\n{r5['e2e_fps']:.2f} FPS / {r5['mAP50']*100:.2f}%",
        (r5["e2e_fps"], r5["mAP50"] * 100.0),
        textcoords="offset points", xytext=(-18, 14),
        fontsize=8.3, color="#334155",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#334155", markeredgewidth=2.0, markersize=8, label="FP16（半精度）"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", markeredgecolor="#334155", markersize=8, label="INT8（静态量化）"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#475569", markeredgecolor="#0F172A", markersize=7.5, label="⑤ 剪枝微调 INT8（同体积对照）"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.0)

    ax.set_xlim(0, 30.5)
    ax.set_ylim(25.5, 46.5)
    ax.set_xlabel("板端端到端帧率 (FPS，越高越快)", fontsize=10.5)
    ax.set_ylabel("真实 NPU 检测精度 mAP50 (%)", fontsize=10.5)
    ax.set_title("RK3588 单核 NPU 精度—帧率权衡（连线表示同一模型从 FP16 量化到 INT8）", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig06_rk3588_tradeoff.png", facecolor="white")
    plt.close(fig)
    print("[Fig06] Saved fig06_rk3588_tradeoff.png")


def main() -> None:
    setup_style()
    gen_fig01_and_fig04()
    gen_fig02_experiment_matrix()
    gen_fig03_training_curves()
    gen_fig05_pc_benchmark()
    gen_fig06_rk3588_tradeoff()
    print(f"\n全部 6 张报告配图已输出至: {OUT_DIR}")


if __name__ == "__main__":
    main()
