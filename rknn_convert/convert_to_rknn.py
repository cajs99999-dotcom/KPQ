"""Linux 端批量转换脚本：将 6 输出拆头 ONNX 转为 RK3588 专用 FP16 / INT8 .rknn 模型。

运行环境要求：
- Linux（Ubuntu x86_64 电脑/虚拟机/WSL2，或 RK3588 板端 Linux aarch64）
- 已安装 rknn-toolkit2（pip install rknn-toolkit2）

精度保障细节：
- 自动对 200 张 VisDrone 训练集校准图执行与推理完全一致的 640x640 Letterbox 预处理，
  避免 RKNN 默认直接拉伸图片导致校准分布偏移；
- mean_values=[[0,0,0]], std_values=[[255,255,255]]，使板端直接输入 uint8 RGB 图像由 NPU 硬件完成归一化。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import get_file_size_mb, load_config, resolve_path
from common.postprocess import letterbox


def prepare_letterboxed_calib_dataset(
    calib_images_dir: Path,
    out_dir: Path,
    imgsz: int = 640,
) -> Path:
    """将原始校准图统一做 640x640 Letterbox 并生成绝对路径 dataset.txt 供 RKNN 校准。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    src_imgs = sorted(p for p in calib_images_dir.iterdir() if p.suffix.lower() in exts)
    if not src_imgs:
        raise FileNotFoundError(f"校准图片目录为空: {calib_images_dir}")

    lines = []
    for p in src_imgs:
        dst = out_dir / p.name
        if not dst.exists():
            im = cv2.imread(str(p))
            if im is None:
                continue
            padded, _, _ = letterbox(im, imgsz)
            cv2.imwrite(str(dst), padded)
        lines.append(str(dst.resolve()))

    dataset_txt = out_dir.parent / f"rknn_calib_letterbox_{imgsz}.txt"
    dataset_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[校准集] 已生成 {len(lines)} 张 Letterbox {imgsz}x{imgsz} 校准图清单: {dataset_txt}")
    return dataset_txt


def convert_single_onnx(
    onnx_path: Path,
    rknn_path: Path,
    do_quantization: bool,
    calib_txt: Path | None,
    target_platform: str = "rk3588",
    quantized_dtype: str = "asymmetric_quantized-8",
    quantized_algorithm: str = "normal",
) -> None:
    try:
        from rknn.api import RKNN
    except ImportError as e:
        raise ImportError(
            "未检测到 rknn-toolkit2！请在 Linux 环境下安装后再运行本脚本：\n"
            "  pip install rknn-toolkit2\n"
            "（注意：rknn-toolkit2 仅支持 Linux，不支持原生 Windows）"
        ) from e

    rknn_path.parent.mkdir(parents=True, exist_ok=True)
    mode_str = "INT8" if do_quantization else "FP16"
    print(f"\n>>> 开始转换 [{onnx_path.name}] -> [{rknn_path.name}] ({target_platform} {mode_str})")
    t0 = time.perf_counter()

    rknn = RKNN(verbose=False)
    try:
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=target_platform,
            quantized_dtype=quantized_dtype,
            quantized_algorithm=quantized_algorithm,
        )
        if ret != 0:
            raise RuntimeError(f"rknn.config 失败，错误码: {ret}")

        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx 失败，错误码: {ret}")

        ret = rknn.build(
            do_quantization=do_quantization,
            dataset=str(calib_txt) if do_quantization else None,
        )
        if ret != 0:
            raise RuntimeError(f"rknn.build 失败，错误码: {ret}")

        ret = rknn.export_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn 失败，错误码: {ret}")
    finally:
        rknn.release()

    elapsed = time.perf_counter() - t0
    print(
        f"[转换完成] {rknn_path.name} | 体积={get_file_size_mb(rknn_path):.2f} MB "
        f"(原 ONNX={get_file_size_mb(onnx_path):.2f} MB) | 耗时={elapsed:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="将 6 输出拆头 ONNX 批量转换为 RK3588 FP16/INT8 .rknn")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--onnx-dir", type=str, default=None, help="输入 ONNX 目录（默认 exports/onnx）")
    parser.add_argument("--onnx", type=str, default=None, help="仅转换单个指定 ONNX 文件")
    parser.add_argument("--out-dir", type=str, default=None, help="输出 RKNN 目录（默认 exports/rknn）")
    parser.add_argument("--calib-dir", type=str, default=None, help="200张校准图目录（默认 artifacts/calib_images）")
    parser.add_argument("--mode", type=str, choices=["both", "fp16", "int8"], default="both", help="导出精度模式")
    parser.add_argument("--algorithm", type=str, default=None, help="INT8 量化算法：normal / mmse / kl_divergence")
    args = parser.parse_args()

    cfg = load_config(args.config)
    imgsz = int(cfg["imgsz"])
    rknn_cfg = cfg["rknn"]
    target_platform = rknn_cfg["target_platform"]
    quantized_dtype = rknn_cfg["quantized_dtype"]
    quantized_algorithm = args.algorithm or rknn_cfg["quantized_algorithm"]

    onnx_dir = Path(args.onnx_dir).resolve() if args.onnx_dir else resolve_path(cfg, cfg["paths"]["exports_dir"]) / "onnx"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else resolve_path(cfg, cfg["paths"]["exports_dir"]) / "rknn"
    calib_dir = Path(args.calib_dir).resolve() if args.calib_dir else resolve_path(cfg, cfg["paths"]["artifacts_dir"]) / "calib_images"

    if args.onnx:
        onnx_files = [Path(args.onnx).resolve()]
    else:
        onnx_files = sorted(onnx_dir.glob("*.onnx"))

    if not onnx_files:
        raise FileNotFoundError(f"未在 {onnx_dir} 中找到任何 .onnx 文件")

    calib_txt = None
    if args.mode in ("both", "int8"):
        calib_txt = prepare_letterboxed_calib_dataset(
            calib_images_dir=calib_dir,
            out_dir=calib_dir.parent / f"calib_letterbox_{imgsz}",
            imgsz=imgsz,
        )

    for onnx_path in onnx_files:
        stem = onnx_path.stem
        if args.mode in ("both", "fp16"):
            convert_single_onnx(
                onnx_path=onnx_path,
                rknn_path=out_dir / f"{stem}_fp16.rknn",
                do_quantization=False,
                calib_txt=None,
                target_platform=target_platform,
                quantized_dtype=quantized_dtype,
                quantized_algorithm=quantized_algorithm,
            )
        if args.mode in ("both", "int8"):
            convert_single_onnx(
                onnx_path=onnx_path,
                rknn_path=out_dir / f"{stem}_int8.rknn",
                do_quantization=True,
                calib_txt=calib_txt,
                target_platform=target_platform,
                quantized_dtype=quantized_dtype,
                quantized_algorithm=quantized_algorithm,
            )

    print(f"\n全部 RKNN 转换完成！输出目录: {out_dir}")


if __name__ == "__main__":
    main()
