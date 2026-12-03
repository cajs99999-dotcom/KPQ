"""PC 与 RK3588 严格共享的前后处理模块（纯 NumPy + OpenCV，零 PyTorch 依赖）。

核心职责：
1. Letterbox 等比缩放填充（对齐 Ultralytics YOLOv8 推理预处理）；
2. 解码拆分检测头的 6 输出 YOLOv8 张量（reg_p3, cls_p3, reg_p4, cls_p4, reg_p5, cls_p5），
   保证 PC ONNX Runtime（FP32/INT8）与 RK3588 RKNN（FP16/INT8）使用 100% 相同的解码与 NMS 逻辑；
3. 同时支持标准融合后输出 (1, 4+nc, 8400) 的解码，供 PyTorch 推理统一走同一套 NMS 与 COCO 评测。
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def letterbox(
    img_bgr: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """保持长宽比的 Letterbox 缩放与居中填充。

    Returns:
        img_padded: 填充后的 BGR 图像 (H, W, 3)
        ratio: 缩放比例
        (pad_left, pad_top): 左、上填充像素数（浮点均值或整数像素起点）
    """
    h, w = img_bgr.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    target_h, target_w = new_shape

    ratio = min(target_h / h, target_w / w)
    new_unpad_w = int(round(w * ratio))
    new_unpad_h = int(round(h * ratio))

    dw = (target_w - new_unpad_w) / 2.0
    dh = (target_h - new_unpad_h) / 2.0

    if (w, h) != (new_unpad_w, new_unpad_h):
        img_resized = cv2.resize(img_bgr, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return img_padded, ratio, (float(left), float(top))


def preprocess_nchw_fp32(
    img_bgr: np.ndarray, imgsz: int = 640
) -> tuple[np.ndarray, float, tuple[float, float], tuple[int, int]]:
    """供 PyTorch / ONNX Runtime 使用的标准预处理：RGB + float32(/255) + NCHW。"""
    orig_h, orig_w = img_bgr.shape[:2]
    padded, ratio, pad = letterbox(img_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))
    tensor = np.ascontiguousarray(chw, dtype=np.float32) / 255.0
    return tensor[None, ...], ratio, pad, (orig_h, orig_w)


def preprocess_nhwc_uint8(
    img_bgr: np.ndarray, imgsz: int = 640
) -> tuple[np.ndarray, float, tuple[float, float], tuple[int, int]]:
    """供 RK3588 RKNN 使用的预处理：RGB + uint8 + NHWC（归一化由 RKNN mean/std 硬件完成）。"""
    orig_h, orig_w = img_bgr.shape[:2]
    padded, ratio, pad = letterbox(img_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)[None, ...], ratio, pad, (orig_h, orig_w)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def nms_boxes_class_aware(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
    max_nms: int = 30000,
) -> np.ndarray:
    """按类别隔离的高效精确 NMS（小候选集走 OpenCV C++ NMSBoxes，大候选集走全局降序早停精确 NMS，结果 100% 等价）。

    Returns:
        np.ndarray of shape (M, 6): [x1, y1, x2, y2, score, cls_id]
    """
    if boxes_xyxy.shape[0] == 0:
        return np.empty((0, 6), dtype=np.float32)

    if scores.shape[0] > 1000:
        # mAP 低阈值（如 0.001）场景候选框可达数万个：按置信度降序做类别隔离精确 NMS，
        # 累计保留满 max_det 即安全早停（数学结果与全量 NMS 后截断 top-max_det 100% 一致，ARM 上快 100x+）
        order = np.argsort(-scores)
        if order.size > max_nms:
            order = order[:max_nms]
        b_ord = boxes_xyxy[order]
        s_ord = scores[order]
        c_ord = class_ids[order]

        x1, y1, x2, y2 = b_ord[:, 0], b_ord[:, 1], b_ord[:, 2], b_ord[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        kept_idx: list[int] = []
        kept_by_cls: dict[int, tuple[list[float], list[float], list[float], list[float], list[float]]] = {}
        for i in range(s_ord.shape[0]):
            if s_ord[i] <= conf_thresh:
                break
            c = int(c_ord[i])
            bx1, by1, bx2, by2, barea = float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(areas[i])
            prev = kept_by_cls.get(c)
            if prev is not None:
                px1, py1, px2, py2, parea = prev
                suppressed = False
                for j in range(len(px1)):
                    ix1 = bx1 if bx1 > px1[j] else px1[j]
                    iy1 = by1 if by1 > py1[j] else py1[j]
                    ix2 = bx2 if bx2 < px2[j] else px2[j]
                    iy2 = by2 if by2 < py2[j] else py2[j]
                    iw = ix2 - ix1
                    if iw > 0.0:
                        ih = iy2 - iy1
                        if ih > 0.0:
                            inter = iw * ih
                            if inter > iou_thresh * (barea + parea[j] - inter):
                                suppressed = True
                                break
                if suppressed:
                    continue
                px1.append(bx1)
                py1.append(by1)
                px2.append(bx2)
                py2.append(by2)
                parea.append(barea)
            else:
                kept_by_cls[c] = ([bx1], [by1], [bx2], [by2], [barea])
            kept_idx.append(i)
            if len(kept_idx) >= max_det:
                break

        if not kept_idx:
            return np.empty((0, 6), dtype=np.float32)
        ki = np.asarray(kept_idx, dtype=np.int64)
        return np.concatenate(
            [
                b_ord[ki].astype(np.float32),
                s_ord[ki, None].astype(np.float32),
                c_ord[ki, None].astype(np.float32),
            ],
            axis=1,
        )

    # 部署常规阈值（如 0.25）候选框较少，直接调用 OpenCV C++ NMSBoxes
    max_wh = 7680.0
    offsets = class_ids.astype(np.float32) * max_wh

    x1 = boxes_xyxy[:, 0] + offsets
    y1 = boxes_xyxy[:, 1] + offsets
    w = np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
    h = np.maximum(0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    xywh = np.stack([x1, y1, w, h], axis=1).tolist()

    keep = cv2.dnn.NMSBoxes(xywh, scores.astype(float).tolist(), conf_thresh, iou_thresh)
    if len(keep) == 0:
        return np.empty((0, 6), dtype=np.float32)

    keep_idx = np.asarray(keep, dtype=np.int64).reshape(-1)
    # 按置信度降序并截断至 max_det
    keep_idx = keep_idx[np.argsort(-scores[keep_idx])][:max_det]

    return np.concatenate(
        [
            boxes_xyxy[keep_idx].astype(np.float32),
            scores[keep_idx, None].astype(np.float32),
            class_ids[keep_idx, None].astype(np.float32),
        ],
        axis=1,
    )


def decode_split_outputs(
    outputs: Sequence[np.ndarray],
    strides: tuple[int, ...] = (8, 16, 32),
    reg_max: int = 16,
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
    max_nms: int = 30000,
    multi_label: bool = True,
) -> np.ndarray:
    """解码拆分检测头的 6 输出 YOLOv8 特征图（PC ONNX 与 RK3588 RKNN 共用）。

    Args:
        outputs: 长度为 6 的数组序列 [reg_p3, cls_p3, reg_p4, cls_p4, reg_p5, cls_p5]
                 其中 reg_i 形状为 (1, 4*reg_max, H, W)，cls_i 形状为 (1, nc, H, W) 且已过 sigmoid。
    Returns:
        dets: (M, 6) [x1, y1, x2, y2, score, cls_id]（位于 letterbox 640x640 坐标系）
    """
    assert len(outputs) == 2 * len(strides), (
        f"期望 {2 * len(strides)} 个拆头输出，实际收到 {len(outputs)} 个"
    )

    bins = np.arange(reg_max, dtype=np.float32)
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []

    for level_idx, stride in enumerate(strides):
        reg = np.asarray(outputs[2 * level_idx], dtype=np.float32)  # (1, 4*reg_max, H, W)
        cls = np.asarray(outputs[2 * level_idx + 1], dtype=np.float32)  # (1, nc, H, W)

        reg = reg[0]  # (4*reg_max, H, W)
        cls = cls[0]  # (nc, H, W)
        _, h, w = cls.shape

        # 先按最大类别分数过滤，避免对大量背景网格做无意义的 DFL softmax
        max_cls_map = cls.max(axis=0)  # (H, W)
        ys, xs = np.nonzero(max_cls_map > conf_thresh)
        if ys.size == 0:
            continue

        # 仅提取激活位置的 reg (N, 4, reg_max) 做 DFL 积分
        reg_sel = reg[:, ys, xs].T.reshape(-1, 4, reg_max)
        dfl_prob = _softmax(reg_sel, axis=2)
        ltrb = np.sum(dfl_prob * bins[None, None, :], axis=2)  # (N, 4)

        anchor_x = xs.astype(np.float32) + 0.5
        anchor_y = ys.astype(np.float32) + 0.5
        x1 = (anchor_x - ltrb[:, 0]) * stride
        y1 = (anchor_y - ltrb[:, 1]) * stride
        x2 = (anchor_x + ltrb[:, 2]) * stride
        y2 = (anchor_y + ltrb[:, 3]) * stride
        boxes = np.stack([x1, y1, x2, y2], axis=1)  # (N, 4)

        cls_sel = cls[:, ys, xs].T  # (N, nc)
        if multi_label:
            n_idx, c_idx = np.nonzero(cls_sel > conf_thresh)
            if n_idx.size == 0:
                continue
            all_boxes.append(boxes[n_idx])
            all_scores.append(cls_sel[n_idx, c_idx])
            all_cls.append(c_idx.astype(np.int32))
        else:
            c_idx = np.argmax(cls_sel, axis=1)
            sc = cls_sel[np.arange(cls_sel.shape[0]), c_idx]
            all_boxes.append(boxes)
            all_scores.append(sc)
            all_cls.append(c_idx.astype(np.int32))

    if not all_boxes:
        return np.empty((0, 6), dtype=np.float32)

    return nms_boxes_class_aware(
        boxes_xyxy=np.concatenate(all_boxes, axis=0),
        scores=np.concatenate(all_scores, axis=0),
        class_ids=np.concatenate(all_cls, axis=0),
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        max_det=max_det,
        max_nms=max_nms,
    )


def decode_fused_output(
    pred: np.ndarray,
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
    max_nms: int = 30000,
    multi_label: bool = True,
) -> np.ndarray:
    """解码标准融合后 YOLOv8 输出 (1, 4+nc, N_anchors)，用于 PyTorch 推理走同一套 NMS 评测。"""
    p = np.asarray(pred, dtype=np.float32)
    if p.ndim == 3:
        p = p[0]
    p = p.T  # (N_anchors, 4+nc)

    cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    cls_scores = p[:, 4:]
    keep_mask = cls_scores.max(axis=1) > conf_thresh
    if not np.any(keep_mask):
        return np.empty((0, 6), dtype=np.float32)

    cx, cy, bw, bh = cx[keep_mask], cy[keep_mask], bw[keep_mask], bh[keep_mask]
    cls_scores = cls_scores[keep_mask]
    boxes = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)

    if multi_label:
        n_idx, c_idx = np.nonzero(cls_scores > conf_thresh)
        if n_idx.size == 0:
            return np.empty((0, 6), dtype=np.float32)
        return nms_boxes_class_aware(
            boxes_xyxy=boxes[n_idx],
            scores=cls_scores[n_idx, c_idx],
            class_ids=c_idx.astype(np.int32),
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            max_det=max_det,
            max_nms=max_nms,
        )
    c_idx = np.argmax(cls_scores, axis=1)
    sc = cls_scores[np.arange(cls_scores.shape[0]), c_idx]
    return nms_boxes_class_aware(
        boxes_xyxy=boxes,
        scores=sc,
        class_ids=c_idx.astype(np.int32),
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        max_det=max_det,
        max_nms=max_nms,
    )


def scale_boxes_to_orig(
    dets: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    orig_shape: tuple[int, int],
) -> np.ndarray:
    """将 letterbox 坐标下的检测结果 (M, 6) 映射回原图坐标系并做越界裁剪。"""
    if dets.shape[0] == 0:
        return dets
    out = dets.copy()
    pad_x, pad_y = pad
    orig_h, orig_w = orig_shape
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad_x) / ratio, 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad_y) / ratio, 0.0, float(orig_h))
    return out
