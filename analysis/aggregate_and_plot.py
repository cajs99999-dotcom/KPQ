"""结果自动汇总与实验报告图表生成脚本。

读取 results/pc_benchmarks.json 与 results/rk3588_benchmarks.json，自动产出：
1. results/summary_report.md —— 可直接复制到实验报告的 Markdown 对比表（表 1 + 表 2）与关键指标增量分析；
2. results/pc_table.csv / results/rk3588_table.csv —— 供 Excel / Origin 进一步处理；
3. results/charts/*.png —— 报告/PPT 可直接插入的高清对比图（300 DPI）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import load_config, resolve_path


def setup_chinese_font() -> None:
    """自动配置中文字体（Windows 微软雅黑 / SimHei，Linux Noto / WenQuanYi），防止乱码。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def fmt(val: Any, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def build_pc_markdown_table(pc_rows: list[dict[str, Any]]) -> str:
    headers = [
        "组别",
        "后端/精度",
        "文件体积 (MiB)",
        "Params (M)",
        "GFLOPs",
        "mAP@0.5",
        "mAP@0.5:0.95",
        "Precision",
        "Recall",
        "模型调用 (ms)",
        "端到端 (ms)",
        "端到端 FPS",
        "峰值显存/内存 (MiB)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in pc_rows:
        mem_val = fmt(r.get("peak_mem_mb"), 1)
        mem_tag = "VRAM" if "VRAM" in str(r.get("mem_unit", "")) else "CPU进程RAM"
        row = [
            r.get("group", r["tag"]),
            f"{r.get('backend', '-')} · {'CPU' if 'CPU' in str(r.get('platform', '')) else 'GPU'}",
            fmt(r.get("file_size_mb"), 2),
            fmt(r.get("params_m"), 2),
            fmt(r.get("gflops"), 2),
            fmt(r.get("mAP50"), 4),
            fmt(r.get("mAP50_95"), 4),
            fmt(r.get("precision"), 4),
            fmt(r.get("recall"), 4),
            fmt(r.get("infer_ms"), 2),
            fmt(r.get("e2e_ms"), 2),
            fmt(r.get("e2e_fps"), 1),
            f"{mem_val} ({mem_tag})",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_rk3588_markdown_table(rk_rows: list[dict[str, Any]]) -> str:
    # 以 Base-FP16 作为压缩比与加速比参考基准
    base_ref = next(
        (r for r in rk_rows if "student_base" in r["tag"] and "fp16" in r["tag"]),
        rk_rows[0] if rk_rows else None,
    )
    base_size = base_ref["file_size_mb"] if base_ref else None
    base_infer = base_ref["infer_ms"] if base_ref else None

    headers = [
        "组别 (RK3588 NPU)",
        "精度",
        ".rknn 体积 (MiB)",
        "体积压缩比",
        "真实 mAP@0.5",
        "真实 mAP@0.5:0.95",
        "Recall",
        "RKNN 调用 (ms)",
        "RKNN 调用加速比",
        "端到端 (ms)",
        "端到端 FPS",
        "进程峰值内存 VmHWM (MiB)",
        "系统 CMA 增量 (MiB)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rk_rows:
        comp = f"{base_size / r['file_size_mb']:.2f}x" if (base_size and r.get("file_size_mb")) else "-"
        spd = f"{base_infer / r['infer_ms']:.2f}x" if (base_infer and r.get("infer_ms")) else "-"
        row = [
            r.get("group", r["tag"]),
            r.get("backend", "-"),
            fmt(r.get("file_size_mb"), 2),
            comp,
            fmt(r.get("mAP50"), 4),
            fmt(r.get("mAP50_95"), 4),
            fmt(r.get("recall"), 4),
            fmt(r.get("infer_ms"), 2),
            spd,
            fmt(r.get("e2e_ms"), 2),
            fmt(r.get("e2e_fps"), 1),
            fmt(r.get("peak_mem_mb"), 1),
            fmt(r.get("cma_delta_mb"), 1),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_key_takeaways(pc_rows: list[dict[str, Any]], rk_rows: list[dict[str, Any]]) -> list[str]:
    by_tag = {r["tag"]: r for r in pc_rows}
    notes: list[str] = []

    base = by_tag.get("02_student_base_fp32")
    kd = by_tag.get("03_student_kd_fp32")
    pr_raw = by_tag.get("04_pruned_raw_fp32")
    pr_ft = by_tag.get("05_pruned_ft_fp32")

    if base and kd:
        dm = (kd["mAP50"] - base["mAP50"]) * 100.0
        notes.append(
            f"- **蒸馏效果（③ vs ②）**：参数量与算力完全不变（{kd['params_m']}M / {kd['gflops']}G），"
            f"`mAP@0.5` 变化 **{dm:+.2f} 个百分点**（{base['mAP50']:.4f} -> {kd['mAP50']:.4f}）。"
        )
    if base and pr_raw and pr_ft:
        drop_raw = (pr_raw["mAP50"] - base["mAP50"]) * 100.0
        rec_ft = (pr_ft["mAP50"] - pr_raw["mAP50"]) * 100.0
        g_red = (1.0 - pr_ft["gflops"] / max(base["gflops"], 1e-6)) * 100.0
        notes.append(
            f"- **剪枝与微调恢复（④/⑤ vs ②）**：结构化通道剪枝使 GFLOPs 减少 **{g_red:.1f}%**；"
            f"未微调时 `mAP@0.5` 变化 **{drop_raw:+.2f} 个百分点**，微调后拉回 **{rec_ft:+.2f} 个百分点**（最终 {pr_ft['mAP50']:.4f}）。"
        )
    if rk_rows:
        rk_map = {r["tag"]: r for r in rk_rows}
        b_fp16 = rk_map.get("02_student_base_yolov8s_fp16")
        b_int8 = rk_map.get("02_student_base_yolov8s_int8")
        combo = rk_map.get("07_combo_kd_pruned_ft_int8")
        if b_fp16 and b_int8:
            spd = b_fp16["infer_ms"] / max(b_int8["infer_ms"], 1e-6)
            sz_r = b_fp16["file_size_mb"] / max(b_int8["file_size_mb"], 1e-6)
            dm = (b_int8["mAP50"] - b_fp16["mAP50"]) * 100.0
            notes.append(
                f"- **RK3588 NPU 量化效果（Base INT8 vs FP16）**：`.rknn` 体积压缩 **{sz_r:.2f}x**，"
                f"RKNN 调用提速 **{spd:.2f}x**（{b_fp16['infer_ms']}ms -> {b_int8['infer_ms']}ms），"
                f"真实 NPU `mAP@0.5` 变化 **{dm:+.2f} 个百分点**。"
            )
        if b_fp16 and combo:
            spd = b_fp16["infer_ms"] / max(combo["infer_ms"], 1e-6)
            sz_r = b_fp16["file_size_mb"] / max(combo["file_size_mb"], 1e-6)
            notes.append(
                f"- **三合一（⑦ Combo INT8 vs ② Base FP16）**：体积缩小 **{sz_r:.2f}x**（{combo['file_size_mb']} MiB），"
                f"RKNN 调用提速 **{spd:.2f}x**，端到端达到 **{combo['e2e_fps']} FPS**，真实 `mAP@0.5` = **{combo['mAP50']:.4f}**。"
            )
    return notes


def plot_pc_charts(pc_rows: list[dict[str, Any]], charts_dir: Path) -> None:
    if not pc_rows:
        return
    charts_dir.mkdir(parents=True, exist_ok=True)
    labels = [r.get("group", r["tag"]) for r in pc_rows]
    map50 = [r["mAP50"] * 100.0 for r in pc_rows]
    map5095 = [r["mAP50_95"] * 100.0 for r in pc_rows]
    sizes = [r["file_size_mb"] for r in pc_rows]
    fps = [r["e2e_fps"] for r in pc_rows]

    # 图 1：PC 端精度与模型体积双面板对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, map50, width=w, label="mAP@0.5 (%)", color="#2E86AB")
    ax1.bar(x + w / 2, map5095, width=w, label="mAP@0.5:0.95 (%)", color="#F18F01")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("精度 (%)")
    ax1.set_title("PC 端各实验组检测精度对比")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    bars = ax2.bar(x, sizes, color="#5C8001", alpha=0.85)
    for bar, val in zip(bars, sizes):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("模型文件体积 (MiB)")
    ax2.set_title("PC 端各实验组模型体积对比")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(charts_dir / "01_pc_accuracy_vs_size.png")
    plt.close(fig)

    # 图 2：精度-速度-体积 帕累托散点图（自动错开密集标注防重叠）
    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=300)
    bubble_sizes = [max(90.0, s * 9.0) for s in sizes]
    ax.scatter(fps, map50, s=bubble_sizes, c=range(len(labels)), cmap="tab10", alpha=0.82, edgecolors="black", linewidth=0.9)

    # 针对相近点自动错开标注方向并加细引导线，彻底杜绝文字重叠或出界
    custom_offsets = {
        "01_teacher_fp32": (24, -18),
        "02_student_base_fp32": (-155, 20),
        "03_student_kd_fp32": (18, 36),
        "04_pruned_raw_fp32": (-80, 22),
        "05_pruned_ft_fp32": (-120, -32),
        "06_quant_fp16": (-12, -38),
        "06_quant_ort_int8": (16, -24),
        "07_combo_fp32": (-12, -46),
        "07_combo_ort_int8": (16, 12),
    }
    for idx, (r, lx, ly, txt, sz) in enumerate(zip(pc_rows, fps, map50, labels, sizes)):
        tag = r.get("tag", "")
        dx, dy = custom_offsets.get(tag, (10, 10 if idx % 2 == 0 else -18))
        hw = "CPU" if "ORT" in str(r.get("backend", "")) or "CPU" in str(r.get("platform", "")) else "GPU"
        ax.annotate(
            f"{txt}\n({sz:.1f} MiB, {hw})",
            (lx, ly),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7),
        )

    x_min, x_max = min(fps), max(fps)
    y_min, y_max = min(map50), max(map50)
    ax.set_xlim(max(0, x_min - 12), x_max + 24)
    ax.set_ylim(max(-4, y_min - 5), y_max + 9)
    ax.set_xlabel("端到端吞吐量 (FPS，越高越快)")
    ax.set_ylabel("mAP@0.5 (%)（越高越准）")
    ax.set_title("PC 端精度-速度-体积权衡（气泡大小 = 文件体积 MiB）")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(charts_dir / "02_pc_pareto_map_fps.png")
    plt.close(fig)


def plot_rk3588_charts(rk_rows: list[dict[str, Any]], charts_dir: Path) -> None:
    if not rk_rows:
        return
    charts_dir.mkdir(parents=True, exist_ok=True)
    labels = [r.get("group", r["tag"]) for r in rk_rows]
    is_int8 = ["INT8" in str(r.get("backend", "")) or "int8" in str(r.get("tag", "")) for r in rk_rows]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=300)
    specs = [
        (axes[0, 0], [r["mAP50"] * 100.0 for r in rk_rows], "真实 NPU mAP@0.5 (%)", "#7EB6D9", "#1B6CA8"),
        (axes[0, 1], [r["file_size_mb"] for r in rk_rows], ".rknn 文件体积 (MiB)", "#9EC15B", "#4B6F00"),
        (axes[1, 0], [r["infer_ms"] for r in rk_rows], "RKNN 推理调用耗时 (ms，越低越快)", "#E88D96", "#C82D3F"),
        (axes[1, 1], [r["e2e_fps"] for r in rk_rows], "板端端到端帧率 (FPS，越高越快)", "#F4C97A", "#D98A00"),
    ]
    from matplotlib.patches import Patch

    for ax, vals, title, col_fp16, col_int8 in specs:
        bar_colors = [col_int8 if flag else col_fp16 for flag in is_int8]
        bars = ax.bar(x, vals, color=bar_colors, alpha=0.92, edgecolor="#333333", linewidth=0.5)
        ymax = max(vals) if vals else 1.0
        ax.set_ylim(0, ymax * 1.15)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.015,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(
            handles=[Patch(facecolor=col_fp16, edgecolor="#333333", label="FP16"), Patch(facecolor=col_int8, edgecolor="#333333", label="INT8")],
            loc="upper left" if "FPS" in title else "upper right",
            fontsize=8,
            framealpha=0.88,
        )

    plt.suptitle("RK3588 NPU（单核）FP16 vs INT8 及压缩组合核心对比（浅色=FP16，深色=INT8）", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(charts_dir / "03_rk3588_fp16_vs_int8.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="自动汇总 PC 与 RK3588 评测结果并生成报告表格与高清图表")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--pc-json", type=str, default=None, help="PC 评测 JSON 路径")
    parser.add_argument("--rk3588-json", type=str, default=None, help="RK3588 评测 JSON 路径")
    parser.add_argument("--out-dir", type=str, default=None, help="汇总报告与图表输出目录")
    args = parser.parse_args()

    setup_chinese_font()
    cfg = load_config(args.config)
    results_dir = Path(args.out_dir).resolve() if args.out_dir else resolve_path(cfg, cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    pc_json = Path(args.pc_json).resolve() if args.pc_json else results_dir / "pc_benchmarks.json"
    rk_json = Path(args.rk3588_json).resolve() if args.rk3588_json else results_dir / "rk3588_benchmarks.json"

    pc_rows = json.loads(pc_json.read_text(encoding="utf-8")) if pc_json.exists() else []
    rk_rows = json.loads(rk_json.read_text(encoding="utf-8")) if rk_json.exists() else []

    if not pc_rows and not rk_rows:
        raise FileNotFoundError(f"未找到任何评测 JSON（{pc_json} 或 {rk_json}），请先运行评测脚本。")

    charts_dir = results_dir / "charts"
    if pc_rows:
        pd.DataFrame(pc_rows).to_csv(results_dir / "pc_table.csv", index=False, encoding="utf-8-sig")
        plot_pc_charts(pc_rows, charts_dir)
    if rk_rows:
        pd.DataFrame(rk_rows).to_csv(results_dir / "rk3588_table.csv", index=False, encoding="utf-8-sig")
        plot_rk3588_charts(rk_rows, charts_dir)

    md_sections = ["# YOLOv8 蒸馏 / 剪枝 / 量化双平台实验结果汇总\n"]

    takeaways = build_key_takeaways(pc_rows, rk_rows)
    if takeaways:
        md_sections.append("## 关键结果\n")
        md_sections.append("\n".join(takeaways) + "\n")

    if pc_rows:
        md_sections.append("## PC 端结果（RTX 4060 GPU / ORT CPU）\n")
        md_sections.append(build_pc_markdown_table(pc_rows) + "\n")
        md_sections.append("![PC端精度与体积对比](charts/01_pc_accuracy_vs_size.png)\n")
        md_sections.append("![PC端帕累托权衡](charts/02_pc_pareto_map_fps.png)\n")

    if rk_rows:
        md_sections.append("## RK3588 单核 NPU 结果\n")
        md_sections.append(build_rk3588_markdown_table(rk_rows) + "\n")
        md_sections.append("RKNN 调用耗时包含接口开销。体积和调用加速比以普通学生 FP16 为基准。VmHWM 为进程常驻内存峰值，系统 CMA 差值不代表模型独占内存。\n")
        md_sections.append("![RK3588 NPU对比](charts/03_rk3588_fp16_vs_int8.png)\n")

    report_path = results_dir / "summary_report.md"
    report_path.write_text("\n".join(md_sections), encoding="utf-8")
    print(f"[完成] Markdown 汇总报告已生成: {report_path}")
    print(f"[完成] 高清图表已输出至目录: {charts_dir}")


if __name__ == "__main__":
    main()
