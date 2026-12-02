"""辅助打包脚本：一键整理跨机器传输目录，减少手动拷文件出错。

两种模式：
1. --stage to-linux
   在 PC 导出完 ONNX 后运行，打包 `transfer/to_linux/`（含所有 .onnx、200张校准图、转换脚本），
   直接整包拷到 Linux 电脑/虚拟机或 RK3588 上运行 convert_to_rknn.py。
2. --stage to-rk3588
   打包 `transfer/to_rk3588/`（含所有 .rknn、548 张 VisDrone val 验证集、COCO GT JSON、
   common/ 与 rk3588/ 评测脚本），拷到 RK3588 板子后直接运行 benchmark_rk3588.py。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import load_config, resolve_path


def copy_tree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def pack_to_linux(cfg: dict, out_dir: Path, smoke: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    exports_onnx = resolve_path(cfg, cfg["paths"]["exports_dir"]) / "onnx"
    calib_dir = resolve_path(cfg, cfg["paths"]["artifacts_dir"]) / (
        "calib_images_smoke" if smoke else "calib_images"
    )

    shutil.copy2(PROJECT_ROOT / "config.yaml", out_dir / "config.yaml")
    shutil.copy2(PROJECT_ROOT / "requirements-linux-rknn.txt", out_dir / "requirements-linux-rknn.txt")
    copy_tree_clean(PROJECT_ROOT / "common", out_dir / "common")
    copy_tree_clean(PROJECT_ROOT / "rknn_convert", out_dir / "rknn_convert")

    if exports_onnx.exists():
        copy_tree_clean(exports_onnx, out_dir / "exports" / "onnx")
    else:
        print(f"[警告] 未找到 {exports_onnx}，请先运行 pc/05_export_rknn_onnx.py --all")

    if calib_dir.exists():
        copy_tree_clean(calib_dir, out_dir / "artifacts" / "calib_images")
    else:
        print(f"[警告] 未找到 {calib_dir}，请先运行 pc/01_prepare_visdrone.py")

    print(f"[完成] 已打包 Linux 转 RKNN 所需文件 -> {out_dir}")
    print("       拷到 Linux 后执行: python3 rknn_convert/convert_to_rknn.py")


def pack_to_rk3588(cfg: dict, out_dir: Path, rknn_dir: Path | None = None, smoke: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_rknn = rknn_dir if rknn_dir else resolve_path(cfg, cfg["paths"]["exports_dir"]) / "rknn"
    artifacts_dir = resolve_path(cfg, cfg["paths"]["artifacts_dir"])

    if smoke:
        val_images = resolve_path(cfg, "datasets/VisDrone_smoke/images/val")
        gt_json = artifacts_dir / "visdrone_smoke_val_coco_gt.json"
    else:
        val_images = resolve_path(cfg, cfg["dataset"]["root"]) / "images" / "val"
        gt_json = artifacts_dir / "visdrone_val_coco_gt.json"

    shutil.copy2(PROJECT_ROOT / "config.yaml", out_dir / "config.yaml")
    shutil.copy2(PROJECT_ROOT / "requirements-rk3588.txt", out_dir / "requirements-rk3588.txt")
    copy_tree_clean(PROJECT_ROOT / "common", out_dir / "common")
    copy_tree_clean(PROJECT_ROOT / "rk3588", out_dir / "rk3588")

    if src_rknn.exists():
        copy_tree_clean(src_rknn, out_dir / "rknn_models")
    else:
        print(f"[提示] 尚未检测到 {src_rknn}，你可以在 Linux 转好 .rknn 后直接放进 {out_dir / 'rknn_models'}")
        (out_dir / "rknn_models").mkdir(parents=True, exist_ok=True)

    if val_images.exists():
        copy_tree_clean(val_images, out_dir / "val_images")
    else:
        print(f"[警告] 未找到验证集图片目录: {val_images}")

    if gt_json.exists():
        shutil.copy2(gt_json, out_dir / "visdrone_val_coco_gt.json")
    else:
        print(f"[警告] 未找到 COCO GT JSON: {gt_json}")

    print(f"[完成] 已打包 RK3588 板端测评包 -> {out_dir}")
    print("       拷到 RK3588 后执行: python3 rk3588/benchmark_rk3588.py --rknn-dir rknn_models --val-dir val_images --gt-json visdrone_val_coco_gt.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="打包跨端文件（PC -> Linux 转模型 / Linux -> RK3588 实测）")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--stage", type=str, choices=["to-linux", "to-rk3588", "both"], required=True)
    parser.add_argument("--rknn-dir", type=str, default=None, help="指定已转换好的 .rknn 目录")
    parser.add_argument("--smoke-test", action="store_true", help="使用冒烟验证集打包")
    args = parser.parse_args()

    cfg = load_config(args.config)
    transfer_root = resolve_path(cfg, "transfer")

    if args.stage in ("to-linux", "both"):
        pack_to_linux(cfg, transfer_root / "to_linux", smoke=args.smoke_test)
    if args.stage in ("to-rk3588", "both"):
        pack_to_rk3588(
            cfg,
            transfer_root / "to_rk3588",
            rknn_dir=Path(args.rknn_dir).resolve() if args.rknn_dir else None,
            smoke=args.smoke_test,
        )


if __name__ == "__main__":
    main()
