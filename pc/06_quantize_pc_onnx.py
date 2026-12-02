"""步骤 6：PC 端静态 INT8 量化（ONNX Runtime QDQ 静态校准）。

说明：
- 使用与 RK3588 完全同一份从 VisDrone train 抽取的 200 张校准图（artifacts/calib_list.txt），
  杜绝验证集泄露；
- 产出 PC 端 INT8 量化模型（exports/onnx_int8/*_int8.onnx），用于填充表 1 中的 ⑥ Quant-INT8 和 ⑦ Combo。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import onnx
from onnx import version_converter
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import get_file_size_mb, load_config, resolve_path
from common.postprocess import preprocess_nchw_fp32


class VisDroneCalibDataReader(CalibrationDataReader):
    """按统一 Letterbox + RGB + /255.0 预处理读取校准图，供 ONNX Runtime 静态量化校准。"""

    def __init__(self, image_paths: list[Path], input_name: str, imgsz: int = 640):
        self.image_paths = image_paths
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = None

    def get_next(self) -> dict | None:
        if self._iter is None:
            self._iter = iter(self.image_paths)
        while True:
            try:
                p = next(self._iter)
            except StopIteration:
                return None
            img = cv2.imread(str(p))
            if img is None:
                continue
            tensor, _, _, _ = preprocess_nchw_fp32(img, imgsz=self.imgsz)
            return {self.input_name: tensor}

    def rewind(self) -> None:
        self._iter = None


def quantize_one_onnx(
    fp32_onnx: Path,
    int8_onnx: Path,
    calib_images: list[Path],
    imgsz: int = 640,
    method: str = "minmax",
) -> Path:
    int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    prep_onnx = int8_onnx.with_name(f"{fp32_onnx.stem}_prep_tmp.onnx")

    print(f"\n[量化] {fp32_onnx.name} ({get_file_size_mb(fp32_onnx):.2f} MB) -> INT8 ...")
    # ORT per-channel QDQ 量化需要 DequantizeLinear 支持 axis 属性（ONNX opset >= 13）
    # 原始 RKNN 用 FP32 ONNX 保持 opset 12 不变，仅在 PC 端 INT8 副本中升级至 opset 13
    opset_tmp = int8_onnx.with_name(f"{fp32_onnx.stem}_op13_tmp.onnx")
    model_proto = onnx.load(str(fp32_onnx))
    cur_opset = max((op.version for op in model_proto.opset_import if op.domain in ("", "ai.onnx")), default=12)
    src_for_prep = fp32_onnx
    if cur_opset < 13:
        try:
            converted = version_converter.convert_version(model_proto, 13)
            onnx.save(converted, str(opset_tmp))
            src_for_prep = opset_tmp
        except Exception:
            for op in model_proto.opset_import:
                if op.domain in ("", "ai.onnx"):
                    op.version = 13
            onnx.save(model_proto, str(opset_tmp))
            src_for_prep = opset_tmp

    try:
        quant_pre_process(str(src_for_prep), str(prep_onnx), skip_symbolic_shape=False)
        model_for_quant = prep_onnx
    except Exception as e:
        print(f"  [提示] quant_pre_process 跳过，直接量化原 ONNX: {e}")
        model_for_quant = src_for_prep

    sess = ort.InferenceSession(str(model_for_quant), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = VisDroneCalibDataReader(calib_images, input_name=input_name, imgsz=imgsz)

    calib_method = (
        CalibrationMethod.Entropy if method == "entropy" else CalibrationMethod.MinMax
    )

    quantize_static(
        model_input=str(model_for_quant),
        model_output=str(int8_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=calib_method,
    )

    # 清理临时文件并做一次 ORT 加载自检
    for tmp_f in (prep_onnx, opset_tmp):
        if tmp_f.exists():
            tmp_f.unlink()
    _ = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])

    fp32_mb = get_file_size_mb(fp32_onnx)
    int8_mb = get_file_size_mb(int8_onnx)
    ratio = fp32_mb / max(int8_mb, 1e-6)
    print(f"[量化完成] {int8_onnx} ({int8_mb:.2f} MB, 相对 FP32 ONNX 压缩 {ratio:.2f}x)")
    return int8_onnx


def load_calib_paths(calib_list_path: Path) -> list[Path]:
    lines = [ln.strip() for ln in calib_list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    paths = [Path(ln) for ln in lines]
    valid = [p for p in paths if p.exists()]
    if not valid:
        raise FileNotFoundError(f"校准清单中没有有效图片: {calib_list_path}")
    return valid


def main() -> None:
    parser = argparse.ArgumentParser(description="PC 端 ONNX Runtime 静态 INT8 量化")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--onnx", type=str, default=None, help="单个待量化 FP32 ONNX 路径")
    parser.add_argument("--output", type=str, default=None, help="单个 INT8 ONNX 输出路径")
    parser.add_argument("--calib-list", type=str, default=None, help="校准图片路径清单文件")
    parser.add_argument("--imgsz", type=int, default=None, help="输入尺寸")
    parser.add_argument("--method", type=str, choices=["minmax", "entropy"], default="minmax", help="校准算法")
    parser.add_argument("--all", action="store_true", help="批量量化学生基准版、蒸馏版、剪枝版与三合一版")
    args = parser.parse_args()

    cfg = load_config(args.config)
    imgsz = args.imgsz if args.imgsz is not None else int(cfg["imgsz"])
    artifacts_dir = resolve_path(cfg, cfg["paths"]["artifacts_dir"])
    calib_list = Path(args.calib_list).resolve() if args.calib_list else artifacts_dir / "calib_list.txt"
    calib_images = load_calib_paths(calib_list)

    exports_dir = resolve_path(cfg, cfg["paths"]["exports_dir"])
    onnx_dir = exports_dir / "onnx"
    int8_dir = exports_dir / "onnx_int8"

    if args.onnx:
        src = Path(args.onnx).resolve()
        dst = Path(args.output).resolve() if args.output else int8_dir / f"{src.stem}_int8.onnx"
        quantize_one_onnx(src, dst, calib_images, imgsz=imgsz, method=args.method)
        return

    targets = [
        "02_student_base_yolov8s",
        "03_student_kd_yolov8s",
        "05_student_pruned_ft",
        "07_combo_kd_pruned_ft",
    ]
    done = 0
    for stem in targets:
        src = onnx_dir / f"{stem}.onnx"
        if not src.exists():
            print(f"[跳过] 未找到 FP32 ONNX: {src}")
            continue
        dst = int8_dir / f"{stem}_int8.onnx"
        quantize_one_onnx(src, dst, calib_images, imgsz=imgsz, method=args.method)
        done += 1
    if done == 0:
        print("[提示] 未找到待量化的 ONNX 文件，请先运行 pc/05_export_rknn_onnx.py --all")


if __name__ == "__main__":
    main()
