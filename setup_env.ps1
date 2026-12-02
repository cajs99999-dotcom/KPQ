# Windows 一键配置 RTX 4060 CUDA 虚拟环境脚本
# 用法：在 PowerShell 中进入项目根目录运行：  .\setup_env.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== 1. 创建独立虚拟环境 (.venv) ===" -ForegroundColor Cyan
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "检测到 uv，使用 uv 创建 .venv ..."
    uv venv .venv --python 3.11
    $installer = "uv pip install --python .venv\Scripts\python.exe"
} else {
    Write-Host "未检测到 uv，使用 python -m venv 创建 .venv ..."
    python -m venv .venv
    $installer = ".venv\Scripts\python.exe -m pip install"
}

Write-Host "`n=== 2. 安装 CUDA 版 PyTorch（启用 RTX 4060 GPU 加速）===" -ForegroundColor Cyan
# 默认使用 cu126（兼容 CUDA 12.6+ 及 13.x 驱动），若网络较慢可换国内镜像
$torchCmd = "$installer torch torchvision --index-url https://download.pytorch.org/whl/cu126"
Write-Host "执行: $torchCmd"
Invoke-Expression $torchCmd

Write-Host "`n=== 3. 安装实验所需依赖 (requirements-pc.txt) ===" -ForegroundColor Cyan
$reqCmd = "$installer -r requirements-pc.txt"
Write-Host "执行: $reqCmd"
Invoke-Expression $reqCmd

Write-Host "`n=== 4. 验证 GPU 与核心依赖 ===" -ForegroundColor Cyan
.\.venv\Scripts\python.exe -c "
import torch, ultralytics, torch_pruning, onnx, onnxruntime, pycocotools
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('Ultralytics:', ultralytics.__version__)
print('torch-pruning:', torch_pruning.__version__)
print('ONNX Runtime providers:', onnxruntime.get_available_providers())
"

Write-Host "`n环境准备完成！后续请先激活虚拟环境再运行脚本：" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
