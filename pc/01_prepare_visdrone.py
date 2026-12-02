"""步骤 1：准备 VisDrone2019-DET 数据集、统一 COCO 真值 JSON 与 INT8 校准集。

功能：
1. 自动通过 Ultralytics 下载并转换 VisDrone2019-DET（或指向你已下载的目录）；
2. 生成本地 datasets/VisDrone.yaml，供所有训练/蒸馏/微调脚本共享；
3. 将 val 验证集（548张）导出为标准 COCO GT JSON（artifacts/visdrone_val_coco_gt.json），
   让 PC 端与 RK3588 板端使用完全相同的 mAP 评测口径；
4. 严格从 train 训练集固定随机抽取 200 张图作为 INT8 静态量化校准集（杜绝 val 泄露），
   并复制到 artifacts/calib_images/（方便一起打包给 Linux 转 RKNN）。

附加：支持 --smoke-test 生成极小合成数据集用于快速验证整套流水线代码无报错。
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.coco_eval import build_coco_gt_from_yolo
from common.config_utils import load_config, resolve_path, seed_everything


def create_smoke_dataset(dataset_root: Path, class_names: list[str], seed: int = 42) -> None:
    """生成用于端到端代码冒烟测试的微型 YOLO 数据集（24 张训练 + 8 张验证）。"""
    rng = np.random.default_rng(seed)
    for split, count in (("train", 24), ("val", 8)):
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            img = rng.integers(30, 220, size=(480, 640, 3), dtype=np.uint8)
            lines = []
            for _ in range(rng.integers(2, 6)):
                cls_id = int(rng.integers(0, len(class_names)))
                x1 = int(rng.integers(20, 500))
                y1 = int(rng.integers(20, 360))
                bw = int(rng.integers(30, 120))
                bh = int(rng.integers(30, 100))
                x2 = min(639, x1 + bw)
                y2 = min(479, y1 + bh)
                color = (int((cls_id * 53) % 255), int((cls_id * 97) % 255), int((cls_id * 151) % 255))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                xc = (x1 + x2) / 2.0 / 640.0
                yc = (y1 + y2) / 2.0 / 480.0
                wn = (x2 - x1) / 640.0
                hn = (y2 - y1) / 480.0
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

            cv2.imwrite(str(img_dir / f"smoke_{split}_{i:03d}.jpg"), img)
            (lbl_dir / f"smoke_{split}_{i:03d}.txt").write_text("".join(lines), encoding="utf-8")


def download_visdrone_via_ultralytics(dataset_root: Path) -> None:
    """调用 Ultralytics 内置 VisDrone.yaml 脚本自动下载并转换为 YOLO 标签。"""
    import ultralytics
    from ultralytics.data.utils import check_det_dataset

    builtin_yaml = Path(ultralytics.__file__).parent / "cfg/datasets/VisDrone.yaml"
    data = yaml.safe_load(builtin_yaml.read_text(encoding="utf-8"))
    data["path"] = str(dataset_root.resolve())

    tmp_yaml = dataset_root.parent / "_download_visdrone_tmp.yaml"
    tmp_yaml.parent.mkdir(parents=True, exist_ok=True)
    tmp_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(f"[1/4] 正在通过 Ultralytics 自动下载并转换 VisDrone2019-DET 到: {dataset_root}")
    try:
        check_det_dataset(str(tmp_yaml))
    finally:
        if tmp_yaml.exists():
            tmp_yaml.unlink()


def write_local_dataset_yaml(dataset_root: Path, yaml_path: Path, class_names: list[str]) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path.write_text(
        yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print(f"[2/4] 已生成本地数据集配置: {yaml_path}")


def sample_calibration_set(
    train_images_dir: Path,
    calib_dir: Path,
    calib_list_path: Path,
    num_images: int,
    seed: int,
) -> list[Path]:
    """严格从 train 集固定随机抽取校准图片并复制保存（避免 val 数据泄露）。"""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    train_imgs = sorted(p for p in train_images_dir.iterdir() if p.suffix.lower() in exts)
    if not train_imgs:
        raise FileNotFoundError(f"训练集图片目录为空: {train_images_dir}")

    rng = random.Random(seed)
    k = min(num_images, len(train_imgs))
    selected = sorted(rng.sample(train_imgs, k))

    if calib_dir.exists():
        shutil.rmtree(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)

    rel_lines = []
    abs_lines = []
    for p in selected:
        dst = calib_dir / p.name
        shutil.copy2(p, dst)
        rel_lines.append(f"calib_images/{p.name}")
        abs_lines.append(str(dst.resolve()))

    calib_list_path.write_text("\n".join(abs_lines) + "\n", encoding="utf-8")
    rel_list_path = calib_list_path.with_name("calib_list_rel.txt")
    rel_list_path.write_text("\n".join(rel_lines) + "\n", encoding="utf-8")

    print(f"[4/4] 已严格从 train 集抽取 {k} 张 INT8 校准图 -> {calib_dir}")
    print(f"      绝对路径清单: {calib_list_path}")
    print(f"      相对路径清单: {rel_list_path} (供 Linux 转 RKNN 使用)")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="准备 VisDrone 数据集、COCO GT JSON 与 INT8 校准集")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="若本机已有 VisDrone YOLO 格式目录，可直接指定以跳过下载",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="生成微型合成数据集（24训/8验）用于快速端到端冒烟验证",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    class_names: list[str] = cfg["dataset"]["class_names"]
    artifacts_dir = resolve_path(cfg, cfg["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        dataset_root = resolve_path(cfg, "datasets/VisDrone_smoke")
        yaml_path = resolve_path(cfg, "datasets/VisDrone_smoke.yaml")
        create_smoke_dataset(dataset_root, class_names, seed=cfg["seed"])
        print(f"[1/4] 已生成冒烟测试微型数据集: {dataset_root}")
    else:
        dataset_root = (
            Path(args.dataset_dir).resolve()
            if args.dataset_dir
            else resolve_path(cfg, cfg["dataset"]["root"])
        )
        yaml_path = resolve_path(cfg, cfg["dataset"]["yaml"])
        if not (dataset_root / "images" / "val").exists() or not (dataset_root / "images" / "train").exists():
            download_visdrone_via_ultralytics(dataset_root)
        else:
            print(f"[1/4] 检测到已有 VisDrone 数据集: {dataset_root}")

    write_local_dataset_yaml(dataset_root, yaml_path, class_names)

    gt_json_name = "visdrone_smoke_val_coco_gt.json" if args.smoke_test else "visdrone_val_coco_gt.json"
    gt_json_path = artifacts_dir / gt_json_name
    coco_dict = build_coco_gt_from_yolo(
        images_dir=dataset_root / "images" / "val",
        labels_dir=dataset_root / "labels" / "val",
        class_names=class_names,
        output_json_path=gt_json_path,
    )
    print(
        f"[3/4] 已生成统一 COCO 真值 JSON: {gt_json_path} "
        f"(图像数={len(coco_dict['images'])}, 标注框数={len(coco_dict['annotations'])})"
    )

    calib_num = 8 if args.smoke_test else int(cfg["dataset"]["calib_num_images"])
    calib_dir = artifacts_dir / ("calib_images_smoke" if args.smoke_test else "calib_images")
    calib_list = artifacts_dir / ("calib_list_smoke.txt" if args.smoke_test else "calib_list.txt")
    sample_calibration_set(
        train_images_dir=dataset_root / "images" / "train",
        calib_dir=calib_dir,
        calib_list_path=calib_list,
        num_images=calib_num,
        seed=cfg["seed"],
    )


if __name__ == "__main__":
    main()
