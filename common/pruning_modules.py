"""面向结构化通道剪枝的 YOLOv8 C2f 等价替换模块（兼容 torch-pruning DepGraph）。

背景：
Ultralytics 原生 C2f 使用 `self.cv1(x).chunk(2, 1)` 将单个 1x1 Conv 的输出沿通道拆半，
torch-pruning 在追踪 Split/Chunk 与残差 Bottleneck 的复合依赖时容易产生通道索引越界。
本模块将 `cv1(c1, 2*c)` 数学上 100% 无损拆分为两个独立卷积 `cv0(c1, c)` 和 `cv1(c1, c)`：
- 权重、BN 参数与前向输出与原 C2f 完全等价（误差 < 1e-6）；
- 剪枝时 skip 分支与 bottleneck 分支解耦，无 chunk 依赖冲突，且导出 ONNX / RKNN 时还省去了 Split 算子。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from ultralytics.nn.modules.block import Bottleneck, C2f
from ultralytics.nn.modules.conv import Conv


class C2f_v2(nn.Module):
    """无 chunk 切分的 C2f 数学等价模块（用于 YOLOv8 结构化通道剪枝）。"""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv0 = Conv(c1, self.c, 1, 1)
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def _transfer_conv_slice(src_conv: Conv, dst_conv: Conv, start: int, end: int) -> None:
    """将 src_conv 的 [start:end] 输出通道权重与 BN 参数无损复制到 dst_conv。"""
    with torch.no_grad():
        dst_conv.conv.weight.copy_(src_conv.conv.weight[start:end])
        if src_conv.conv.bias is not None and dst_conv.conv.bias is not None:
            dst_conv.conv.bias.copy_(src_conv.conv.bias[start:end])
        if hasattr(src_conv, "bn") and hasattr(dst_conv, "bn"):
            dst_conv.bn.weight.copy_(src_conv.bn.weight[start:end])
            dst_conv.bn.bias.copy_(src_conv.bn.bias[start:end])
            dst_conv.bn.running_mean.copy_(src_conv.bn.running_mean[start:end])
            dst_conv.bn.running_var.copy_(src_conv.bn.running_var[start:end])
            dst_conv.bn.num_batches_tracked.copy_(src_conv.bn.num_batches_tracked)


def convert_c2f_to_v2(module: C2f) -> C2f_v2:
    """将单个 Ultralytics C2f 无损转换为 C2f_v2。"""
    c1 = module.cv1.conv.in_channels
    c2 = module.cv2.conv.out_channels
    n = len(module.m)
    c_half = module.cv1.conv.out_channels // 2
    shortcut = bool(module.m[0].add) if n > 0 else False
    g = module.m[0].cv2.conv.groups if n > 0 else 1

    v2 = C2f_v2(c1=c1, c2=c2, n=n, shortcut=shortcut, g=g, e=c_half / max(c2, 1))
    # 确保精确通道数（避免浮点 e 舍入误差）
    if v2.c != c_half:
        v2.c = c_half
        v2.cv0 = Conv(c1, c_half, 1, 1)
        v2.cv1 = Conv(c1, c_half, 1, 1)
        v2.cv2 = Conv((2 + n) * c_half, c2, 1)

    _transfer_conv_slice(module.cv1, v2.cv0, 0, c_half)
    _transfer_conv_slice(module.cv1, v2.cv1, c_half, 2 * c_half)
    v2.cv2 = module.cv2
    v2.m = module.m

    # 保留 Ultralytics DetectionModel 图拓扑属性 (i, f, type, np)
    for attr in ("i", "f", "type", "np"):
        if hasattr(module, attr):
            setattr(v2, attr, getattr(module, attr))
    return v2


def replace_c2f_with_v2(model: nn.Module) -> int:
    """递归替换模型中所有 C2f 为无 chunk 的 C2f_v2，返回替换数量。"""
    replaced = 0
    for name, child in list(model.named_children()):
        if isinstance(child, C2f):
            setattr(model, name, convert_c2f_to_v2(child))
            replaced += 1
        else:
            replaced += replace_c2f_with_v2(child)
    return replaced
