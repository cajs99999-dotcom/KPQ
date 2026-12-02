"""步骤 3：知识蒸馏训练（③ 教师 YOLOv8l -> 学生 YOLOv8s-KD）。

支持两种特征蒸馏实现：
1. --method native（默认，Ultralytics 8.4+ 原生支持）：
   自动钩取教师和学生 Detect 前的 Neck 三尺度特征（P3/P4/P5），通过 2 层 1x1 卷积投影对齐通道，
   使用教师前景置信度加权的 L2 特征蒸馏损失（Score-Weighted L2），并在保存最终 best.pt 时自动剥离
   教师与投影头，产出 100% 纯净的学生模型。
2. --method cwd（Channel-Wise Feature Distillation，Shu et al. ICCV 2021）：
   自定义通道蒸馏训练器（对每个通道在空间维度做 softmax 分布对齐 KL 散度），兼容更老版本 Ultralytics，
   同样只保存纯净的学生模型，推理时零额外开销。
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.torch_utils import strip_optimizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config_utils import load_config, resolve_path, seed_everything


class _FeaturePreHook:
    """顶层可序列化前向预钩子，捕获 Detect 模块接收到的 [P3, P4, P5] 特征列表。"""

    def __init__(self, store: list[torch.Tensor]):
        self.store = store

    def __call__(self, _mod, inputs):
        self.store.clear()
        self.store.extend(list(inputs[0]))


class CWDLoss(nn.Module):
    """Channel-Wise Distillation Loss（适合密集目标检测，重点对齐 P3/P4/P5 空间注意力分布）。"""

    def __init__(self, temperature: float = 4.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, y_s: torch.Tensor, y_t: torch.Tensor) -> torch.Tensor:
        b, c, h, w = y_s.shape
        s_flat = y_s.view(b, c, h * w)
        t_flat = y_t.view(b, c, h * w)
        log_p_s = F.log_softmax(s_flat / self.temperature, dim=-1)
        p_t = F.softmax(t_flat / self.temperature, dim=-1)
        kl = F.kl_div(log_p_s, p_t, reduction="sum") / (b * c)
        return kl * (self.temperature ** 2)


class CWDStudentWrapper(nn.Module):
    """包装学生模型 + 轻量 1x1 适配层，在训练时计算 DetectionLoss + CWD 特征蒸馏损失。"""

    def __init__(
        self,
        student_model: nn.Module,
        teacher_pt: str | Path,
        dis_weight: float = 1.0,
        temperature: float = 4.0,
        imgsz: int = 640,
    ):
        super().__init__()
        self.student_model = student_model
        self.dis_weight = dis_weight
        self.cwd = CWDLoss(temperature=temperature)

        teacher, _ = load_checkpoint(str(teacher_pt))
        teacher = teacher.float().eval()
        for p in teacher.parameters():
            p.requires_grad = False

        # 避免将 teacher 注册为普通子模块被优化器或 checkpoint 保存，改用内部容器列表持有
        self._teacher_holder = [teacher]
        self._t_feats: list[torch.Tensor] = []
        self._s_feats: list[torch.Tensor] = []
        self._hooks: list = []

        self._register_hooks()

        # 用一次假前向推断 P3/P4/P5 通道数并创建 1x1 通道适配层
        device = next(student_model.parameters()).device
        teacher.to(device)
        dummy = torch.zeros(1, 3, imgsz, imgsz, device=device)
        student_model.eval()
        with torch.no_grad():
            teacher(dummy)
            student_model(dummy)
        student_model.train()

        assert len(self._s_feats) == len(self._t_feats) and len(self._s_feats) > 0, (
            "未能成功钩取教师/学生 Neck 特征图，请确认两者均为 YOLOv8 检测模型"
        )
        self.adapters = nn.ModuleList(
            [
                nn.Conv2d(sf.shape[1], tf.shape[1], kernel_size=1, bias=False)
                for sf, tf in zip(self._s_feats, self._t_feats)
            ]
        ).to(device)

        # 透传 Ultralytics Trainer 所需的属性
        for attr in ("yaml", "names", "stride", "nc", "args", "model", "save", "end2end"):
            if hasattr(student_model, attr):
                setattr(self, attr, getattr(student_model, attr))

    def _find_detect(self, m: nn.Module) -> nn.Module:
        for mod in m.model:
            if isinstance(mod, Detect):
                return mod
        raise RuntimeError("未在模型中找到 Detect 检测头")

    def _register_hooks(self) -> None:
        self.remove_hooks()
        t_det = self._find_detect(self._teacher_holder[0])
        s_det = self._find_detect(self.student_model)
        self._hooks.append(t_det.register_forward_pre_hook(_FeaturePreHook(self._t_feats)))
        self._hooks.append(s_det.register_forward_pre_hook(_FeaturePreHook(self._s_feats)))

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if self._teacher_holder:
            self._teacher_holder[0].to(*args, **kwargs)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if self._teacher_holder:
            self._teacher_holder[0].eval()
        return self

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return self.loss(x, *args, **kwargs)
        return self.student_model(x, *args, **kwargs)

    def loss(self, batch, preds=None):
        if not self.training:
            return self.student_model.loss(batch, preds)

        self._t_feats.clear()
        self._s_feats.clear()
        imgs = batch["img"]

        teacher = self._teacher_holder[0]
        if next(teacher.parameters()).device != imgs.device:
            teacher.to(imgs.device)

        with torch.no_grad():
            teacher(imgs.float())

        if preds is None:
            preds = self.student_model(imgs)

        reg_loss, reg_loss_items = self.student_model.loss(batch, preds)

        cwd_loss = imgs.new_tensor(0.0, dtype=torch.float32)
        for sf, tf, adapter in zip(self._s_feats, self._t_feats, self.adapters):
            cwd_loss = cwd_loss + self.cwd(adapter(sf.float()), tf.float().detach())
        cwd_loss = (cwd_loss / max(len(self.adapters), 1)) * self.dis_weight

        total_loss = torch.cat([reg_loss, (cwd_loss * imgs.shape[0]).view(1)])
        return total_loss, reg_loss_items

    @property
    def criterion(self):
        return getattr(self.student_model, "criterion", None)

    @criterion.setter
    def criterion(self, value) -> None:
        self.student_model.criterion = value

    def init_criterion(self):
        return self.student_model.init_criterion()

    def fuse(self, verbose: bool = True):
        if hasattr(self.student_model, "fuse"):
            self.student_model.fuse(verbose=verbose)
        return self

    def set_head_attr(self, **kwargs):
        if hasattr(self.student_model, "set_head_attr"):
            self.student_model.set_head_attr(**kwargs)

    def _remove_feature_hooks(self):
        if hasattr(self, "remove_hooks"):
            self.remove_hooks()

    def __getstate__(self):
        self._t_feats.clear()
        self._s_feats.clear()
        state = self.__dict__.copy()
        state["_hooks"] = []
        state["_teacher_holder"] = []
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._hooks = []
        self._t_feats = []
        self._s_feats = []


class LDStudentWrapper(nn.Module):
    """YOLOv8 零投影头蒸馏包装器：CVPR 2022 Localization Distillation (LD) + 软标签分类蒸馏。

    专为“预训练学生短周期微调（如 20 epochs）”设计：
    - YOLOv8l 与 YOLOv8s 在 Detect 头输出完全对齐的 (B, 4*16, 8400) DFL 分布和 (B, nc, 8400) 分类 logits；
    - 无需随机初始化的卷积投影层，避免短周期内随机投影梯度破坏预训练主干；
    - 利用教师前景置信度加权，重点向小模型传递 VisDrone 密集小目标的边框不确定性与类别软标签。
    """

    def __init__(
        self,
        student_model: nn.Module,
        teacher_pt: str | Path,
        cls_kd_weight: float = 0.5,
        ld_weight: float = 0.5,
        temperature: float = 2.0,
    ):
        super().__init__()
        self.student_model = student_model
        self.cls_kd_weight = cls_kd_weight
        self.ld_weight = ld_weight
        self.temperature = temperature

        teacher, _ = load_checkpoint(str(teacher_pt))
        teacher = teacher.float().eval()
        for p in teacher.parameters():
            p.requires_grad = False
        self._teacher_holder = [teacher]

        for attr in ("yaml", "names", "stride", "nc", "args", "model", "save", "end2end"):
            if hasattr(student_model, attr):
                setattr(self, attr, getattr(student_model, attr))

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if self._teacher_holder:
            self._teacher_holder[0].to(*args, **kwargs)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if self._teacher_holder:
            self._teacher_holder[0].eval()
        return self

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return self.loss(x, *args, **kwargs)
        return self.student_model(x, *args, **kwargs)

    @staticmethod
    def _extract_head_dict(out) -> dict[str, torch.Tensor]:
        if isinstance(out, tuple):
            out = out[1]
        if isinstance(out, dict) and "one2many" in out:
            out = out["one2many"]
        return out

    def loss(self, batch, preds=None):
        if not self.training:
            return self.student_model.loss(batch, preds)

        imgs = batch["img"]
        teacher = self._teacher_holder[0]
        if next(teacher.parameters()).device != imgs.device:
            teacher.to(imgs.device)

        with torch.no_grad():
            t_out = teacher(imgs)
        t_dict = self._extract_head_dict(t_out)

        if preds is None:
            preds = self.student_model(imgs)
        s_dict = self._extract_head_dict(preds)

        reg_loss, reg_loss_items = self.student_model.loss(batch, preds)

        # 对齐的 (B, nc, A) 分类 logits 与 (B, 4*reg_max, A) DFL 分布 logits
        t_scores = t_dict["scores"].float().detach()
        s_scores = s_dict["scores"].float()
        t_boxes = t_dict["boxes"].float().detach()
        s_boxes = s_dict["boxes"].float()

        t_probs = t_scores.sigmoid()
        fg_weight = t_probs.max(dim=1).values  # (B, A), 前景目标处高、背景处接近 0
        fg_mask = (fg_weight > 0.15).float()
        norm_denom = (fg_weight * fg_mask).sum().clamp(min=1.0)

        # 1) 软标签分类蒸馏（聚焦教师前景与高响应困难负样本）
        bce = F.binary_cross_entropy_with_logits(s_scores, t_probs, reduction="none")  # (B, nc, A)
        cls_w = (fg_weight * fg_mask + 0.02).unsqueeze(1)
        loss_cls_kd = (bce * cls_w).sum() / norm_denom

        # 2) CVPR 2022 Localization Distillation (16-bin DFL 空间分布 KL 散度)
        b, ch, a = s_boxes.shape
        reg_max = ch // 4
        T = self.temperature
        s_dfl = s_boxes.view(b, 4, reg_max, a)
        t_dfl = t_boxes.view(b, 4, reg_max, a)
        kl = F.kl_div(
            F.log_softmax(s_dfl / T, dim=2),
            F.softmax(t_dfl / T, dim=2),
            reduction="none",
        ).sum(dim=(1, 2)) * (T * T)  # (B, A)
        loss_ld = (kl * fg_weight * fg_mask).sum() / norm_denom

        kd_loss = self.cls_kd_weight * loss_cls_kd + self.ld_weight * loss_ld
        total_loss = torch.cat([reg_loss, (kd_loss * b).view(1)])
        return total_loss, reg_loss_items

    @property
    def criterion(self):
        return getattr(self.student_model, "criterion", None)

    @criterion.setter
    def criterion(self, value) -> None:
        self.student_model.criterion = value

    def init_criterion(self):
        return self.student_model.init_criterion()

    def fuse(self, verbose: bool = True):
        if hasattr(self.student_model, "fuse"):
            self.student_model.fuse(verbose=verbose)
        return self

    def set_head_attr(self, **kwargs):
        if hasattr(self.student_model, "set_head_attr"):
            self.student_model.set_head_attr(**kwargs)

    def _remove_feature_hooks(self):
        if hasattr(self, "remove_hooks"):
            self.remove_hooks()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_teacher_holder"] = []
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._teacher_holder = []


def extract_clean_student_pt(src_pt: Path, dst_pt: Path) -> None:
    """将自定义蒸馏包装权重剥离为纯学生 DetectionModel（不含教师、适配层与前向钩子）。"""
    ckpt = torch.load(str(src_pt), map_location="cpu", weights_only=False)
    model_obj = ckpt.get("ema") or ckpt.get("model")
    if isinstance(model_obj, (CWDStudentWrapper, LDStudentWrapper)):
        student = deepcopy(model_obj.student_model).float()
        for mod in student.modules():
            mod._forward_pre_hooks.clear()
        student.criterion = None
        ckpt["model"] = student.half()
        ckpt["ema"] = None
        ckpt["optimizer"] = None
        ckpt["scaler"] = None
        ckpt["epoch"] = -1
        torch.save(ckpt, str(dst_pt))
    else:
        strip_optimizer(str(src_pt), str(dst_pt))


def run_native_distill(
    teacher_pt: Path,
    student_weights: str,
    data_yaml: Path,
    runs_dir: Path,
    run_name: str,
    cfg: dict,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    workers: int,
    dis_weight: float,
) -> Path:
    print(f"\n================ 开始蒸馏训练 (Ultralytics Native SL2): {run_name} ================")
    print(f"教师模型: {teacher_pt}")
    print(f"学生初始: {student_weights} | dis_weight={dis_weight}")

    model = YOLO(student_weights)
    model.train(
        data=str(data_yaml),
        distill_model=str(teacher_pt),
        dis=dis_weight,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        seed=int(cfg["seed"]),
        deterministic=True,
        amp=bool(cfg["train"]["amp"]) and device != "cpu",
        optimizer=cfg["train"]["optimizer"],
        lr0=float(cfg["train"]["lr0"]),
        patience=int(cfg["train"]["patience"]),
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        plots=True,
    )
    best_pt = runs_dir / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = runs_dir / run_name / "weights" / "last.pt"
    print(f"[完成] 蒸馏学生权重保存于: {best_pt}")
    return best_pt


def run_cwd_distill(
    teacher_pt: Path,
    student_weights: str,
    data_yaml: Path,
    runs_dir: Path,
    run_name: str,
    cfg: dict,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    workers: int,
    dis_weight: float,
    temperature: float,
) -> Path:
    print(f"\n================ 开始蒸馏训练 (Custom CWD): {run_name} ================")
    print(f"教师模型: {teacher_pt}")
    print(f"学生初始: {student_weights} | dis_weight={dis_weight} | T={temperature}")

    class CWDTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            student = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            student.args = self.args
            return CWDStudentWrapper(
                student_model=student,
                teacher_pt=teacher_pt,
                dis_weight=dis_weight,
                temperature=temperature,
                imgsz=imgsz,
            )

    overrides = {
        "model": student_weights,
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": workers,
        "seed": int(cfg["seed"]),
        "deterministic": True,
        "amp": bool(cfg["train"]["amp"]) and device != "cpu",
        "optimizer": cfg["train"]["optimizer"],
        "lr0": float(cfg["train"]["lr0"]),
        "patience": int(cfg["train"]["patience"]),
        "project": str(runs_dir),
        "name": run_name,
        "exist_ok": True,
        "plots": True,
    }
    trainer = CWDTrainer(overrides=overrides)
    trainer.train()

    wdir = runs_dir / run_name / "weights"
    raw_best = wdir / "best.pt" if (wdir / "best.pt").exists() else wdir / "last.pt"
    clean_best = wdir / "best_clean.pt"
    extract_clean_student_pt(raw_best, clean_best)
    clean_best.replace(wdir / "best.pt")
    print(f"[完成] 已剥离适配层，纯净蒸馏学生权重保存于: {wdir / 'best.pt'}")
    return wdir / "best.pt"


def run_ld_distill(
    teacher_pt: Path,
    student_weights: str,
    data_yaml: Path,
    runs_dir: Path,
    run_name: str,
    cfg: dict,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    workers: int,
    dis_weight: float,
    temperature: float = 2.0,
) -> Path:
    print(f"\n================ 开始蒸馏训练 (LD + Soft-Label Cls KD): {run_name} ================")
    print(f"教师模型: {teacher_pt}")
    print(f"学生初始: {student_weights} | weight={dis_weight} | T={temperature}")

    class LDTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            student = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            student.args = self.args
            return LDStudentWrapper(
                student_model=student,
                teacher_pt=teacher_pt,
                cls_kd_weight=0.5 * dis_weight,
                ld_weight=0.5 * dis_weight,
                temperature=temperature,
            )

    overrides = {
        "model": student_weights,
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": workers,
        "seed": int(cfg["seed"]),
        "deterministic": True,
        "amp": bool(cfg["train"]["amp"]) and device != "cpu",
        "optimizer": cfg["train"]["optimizer"],
        "lr0": float(cfg["train"]["lr0"]),
        "patience": int(cfg["train"]["patience"]),
        "project": str(runs_dir),
        "name": run_name,
        "exist_ok": True,
        "plots": True,
    }
    trainer = LDTrainer(overrides=overrides)
    trainer.train()

    wdir = runs_dir / run_name / "weights"
    raw_best = wdir / "best.pt" if (wdir / "best.pt").exists() else wdir / "last.pt"
    clean_best = wdir / "best_clean.pt"
    extract_clean_student_pt(raw_best, clean_best)
    clean_best.replace(wdir / "best.pt")
    print(f"[完成] 已剥离教师包装，纯净蒸馏学生权重保存于: {wdir / 'best.pt'}")
    return wdir / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="知识蒸馏训练：YOLOv8l -> YOLOv8s")
    parser.add_argument("--config", type=str, default=None, help="config.yaml 路径")
    parser.add_argument("--teacher", type=str, default=None, help="已训练好的教师权重 (.pt)")
    parser.add_argument("--student", type=str, default=None, help="学生初始权重（默认 yolov8s.pt）")
    parser.add_argument("--data", type=str, default=None, help="覆盖数据集 yaml 路径")
    parser.add_argument("--method", type=str, choices=["native", "cwd", "ld"], default=None, help="蒸馏方法")
    parser.add_argument("--dis-weight", type=float, default=None, help="蒸馏损失权重")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--batch", type=int, default=None, help="覆盖 batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="覆盖输入尺寸")
    parser.add_argument("--workers", type=int, default=None, help="覆盖 workers")
    parser.add_argument("--device", type=str, default=None, help="设备，如 0 或 cpu")
    parser.add_argument("--name", type=str, default="03_student_kd_yolov8s", help="实验目录名")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    runs_dir = resolve_path(cfg, cfg["paths"]["runs_dir"])
    data_yaml = Path(args.data).resolve() if args.data else resolve_path(cfg, cfg["dataset"]["yaml"])
    teacher_pt = (
        Path(args.teacher).resolve()
        if args.teacher
        else runs_dir / "01_teacher_yolov8l" / "weights" / "best.pt"
    )
    if not teacher_pt.exists():
        raise FileNotFoundError(
            f"未找到教师权重: {teacher_pt}\n请先运行 pc/02_train_baseline.py --role teacher 或通过 --teacher 指定路径。"
        )

    student_w = args.student or cfg["models"]["student"]
    method = args.method or cfg["distill"]["method"]
    dis_weight = args.dis_weight if args.dis_weight is not None else float(cfg["distill"]["dis_weight"])
    epochs = args.epochs if args.epochs is not None else int(cfg["train"]["epochs"])
    batch = args.batch if args.batch is not None else int(cfg["train"]["batch"])
    imgsz = args.imgsz if args.imgsz is not None else int(cfg["imgsz"])
    workers = args.workers if args.workers is not None else int(cfg["train"]["workers"])
    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    if method == "ld":
        run_ld_distill(
            teacher_pt=teacher_pt,
            student_weights=student_w,
            data_yaml=data_yaml,
            runs_dir=runs_dir,
            run_name=args.name,
            cfg=cfg,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            workers=workers,
            dis_weight=dis_weight,
            temperature=2.0,
        )
        return

    if method == "native":
        try:
            import ultralytics.nn.distill_model  # noqa: F401

            run_native_distill(
                teacher_pt=teacher_pt,
                student_weights=student_w,
                data_yaml=data_yaml,
                runs_dir=runs_dir,
                run_name=args.name,
                cfg=cfg,
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                device=device,
                workers=workers,
                dis_weight=dis_weight,
            )
            return
        except ImportError:
            print("[提示] 当前 Ultralytics 版本不含内置 DistillationModel，自动切换为 --method cwd")

    run_cwd_distill(
        teacher_pt=teacher_pt,
        student_weights=student_w,
        data_yaml=data_yaml,
        runs_dir=runs_dir,
        run_name=args.name,
        cfg=cfg,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        dis_weight=dis_weight,
        temperature=float(cfg["distill"]["cwd_temperature"]),
    )


if __name__ == "__main__":
    main()
