"""PC 与 RK3588 统一 COCO 评测器（mAP@0.5, mAP@0.5:0.95, Precision, Recall）。

完全不依赖 PyTorch / Ultralytics，只需 numpy + pycocotools，
确保 PC 端和 RK3588 板端算出的精度数字 100% 同一口径可横向比较。
"""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def build_coco_gt_from_yolo(
    images_dir: str | Path,
    labels_dir: str | Path,
    class_names: list[str],
    output_json_path: str | Path,
) -> dict[str, Any]:
    """将 YOLO 格式的验证集 (images/val + labels/val) 转换为标准 COCO GT JSON。"""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)

    images = []
    annotations = []
    categories = [{"id": idx, "name": name} for idx, name in enumerate(class_names)]

    ann_id = 1
    for img_id, img_path in enumerate(image_paths, start=1):
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": int(w),
                "height": int(h),
            }
        )

        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            box_w = bw * w
            box_h = bh * h
            x1 = (xc - bw / 2.0) * w
            y1 = (yc - bh / 2.0) * h
            if box_w <= 0 or box_h <= 0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x1, 3), round(y1, 3), round(box_w, 3), round(box_h, 3)],
                    "area": round(box_w * box_h, 3),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    output_json_path.write_text(json.dumps(coco_dict, indent=2), encoding="utf-8")
    return coco_dict


def _box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """计算两组 xyxy 框的两两 IoU 矩阵 (N, M)。"""
    if boxes1.size == 0 or boxes2.size == 0:
        return np.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=np.float32)
    inter_x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    return inter / np.maximum(area1[:, None] + area2[None, :] - inter, 1e-9)


def compute_precision_recall(
    gt_dict: dict[str, Any],
    predictions: list[dict[str, Any]],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> tuple[float, float]:
    """按部署置信度与 IoU=0.5 计算按类别宏平均的 Precision 和 Recall。"""
    # 按 (image_id, category_id) 索引真值框 [x1, y1, x2, y2]
    gt_by_img_cls: dict[tuple[int, int], list[list[float]]] = defaultdict(list)
    gt_count_by_cls: dict[int, int] = defaultdict(int)
    for ann in gt_dict["annotations"]:
        x, y, w, h = ann["bbox"]
        cid = int(ann["category_id"])
        gt_by_img_cls[(int(ann["image_id"]), cid)].append([x, y, x + w, y + h])
        gt_count_by_cls[cid] += 1

    pred_by_img_cls: dict[tuple[int, int], list[tuple[float, list[float]]]] = defaultdict(list)
    for pred in predictions:
        sc = float(pred["score"])
        if sc < conf_thresh:
            continue
        x, y, w, h = pred["bbox"]
        pred_by_img_cls[(int(pred["image_id"]), int(pred["category_id"]))].append(
            (sc, [x, y, x + w, y + h])
        )

    tp_by_cls: dict[int, int] = defaultdict(int)
    fp_by_cls: dict[int, int] = defaultdict(int)

    for (img_id, cid), preds in pred_by_img_cls.items():
        preds.sort(key=lambda item: -item[0])
        gt_list = gt_by_img_cls.get((img_id, cid), [])
        if not gt_list:
            fp_by_cls[cid] += len(preds)
            continue

        gt_boxes = np.asarray(gt_list, dtype=np.float32)
        pred_boxes = np.asarray([p[1] for p in preds], dtype=np.float32)
        iou_mat = _box_iou_matrix(pred_boxes, gt_boxes)
        matched_gt = np.zeros(len(gt_list), dtype=bool)

        for i in range(len(preds)):
            best_j = int(np.argmax(iou_mat[i]))
            if iou_mat[i, best_j] >= iou_thresh and not matched_gt[best_j]:
                tp_by_cls[cid] += 1
                matched_gt[best_j] = True
            else:
                fp_by_cls[cid] += 1

    precisions = []
    recalls = []
    for cid, n_gt in gt_count_by_cls.items():
        if n_gt == 0:
            continue
        tp = tp_by_cls[cid]
        fp = fp_by_cls[cid]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / n_gt
        precisions.append(p)
        recalls.append(r)

    mean_p = float(np.mean(precisions)) if precisions else 0.0
    mean_r = float(np.mean(recalls)) if recalls else 0.0
    return mean_p, mean_r


def evaluate_coco_predictions(
    gt_json_path: str | Path,
    predictions: list[dict[str, Any]],
    conf_pr: float = 0.25,
    iou_pr: float = 0.50,
    save_preds_path: str | Path | None = None,
) -> dict[str, float]:
    """统一评测入口：返回 mAP@0.5、mAP@0.5:0.95、Precision、Recall。"""
    gt_json_path = Path(gt_json_path)
    gt_dict = json.loads(gt_json_path.read_text(encoding="utf-8"))

    if save_preds_path is not None:
        save_preds_path = Path(save_preds_path)
        save_preds_path.parent.mkdir(parents=True, exist_ok=True)
        save_preds_path.write_text(json.dumps(predictions), encoding="utf-8")

    if not predictions or not gt_dict.get("annotations"):
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_json_path))
        coco_dt = coco_gt.loadRes(predictions)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    map50_95 = float(max(0.0, coco_eval.stats[0]))
    map50 = float(max(0.0, coco_eval.stats[1]))
    precision, recall = compute_precision_recall(
        gt_dict, predictions, conf_thresh=conf_pr, iou_thresh=iou_pr
    )

    return {
        "mAP50": round(map50, 5),
        "mAP50_95": round(map50_95, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
    }


def dets_to_coco_records(
    image_id: int, dets_orig_xyxy: np.ndarray
) -> list[dict[str, Any]]:
    """将单张图的原图坐标检测结果 (M, 6) 转为 COCO prediction dict 列表。"""
    records = []
    for row in dets_orig_xyxy:
        x1, y1, x2, y2, score, cls_id = row.tolist()
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        if w <= 0.0 or h <= 0.0:
            continue
        records.append(
            {
                "image_id": int(image_id),
                "category_id": int(round(cls_id)),
                "bbox": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                "score": round(float(score), 6),
            }
        )
    return records
