[CmdletBinding()]
param(
    [switch]$DryRun,
    [int]$Steps = 15,
    [int]$Warmup = 5,
    [string]$Arms = '*'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$runner = Join-Path $repo 'testing/bench_h3_krea_compile_350w.py'
$python = 'C:\Users\someb\AI\apps\ai-toolkit\.venv\Scripts\python.exe'
$env:MODELS_PATH = 'E:/ai_models/comfyUI/models'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$benchArgs = @('-B', $runner, '--steps', $Steps, '--warmup', $Warmup, '--arms', $Arms)
if ($DryRun) {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    & $python @benchArgs --dry-run --out (Join-Path $PSScriptRoot 'dry-run')
    exit $LASTEXITCODE
}
$shared = @(Get-Volume -FileSystemLabel 'Shared' -ErrorAction Stop)
if ($shared.Count -ne 1 -or $shared[0].DriveLetter -ne 'E') {
    throw 'This benchmark requires the volume labelled Shared at E:.'
}
Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
$env:ACCELERATE_USE_CPU = 'false'
# Put compiler artifacts on the short physical path too (including Triton scratch).
$env:TORCHINDUCTOR_CACHE_DIR = 'E:\ai_training\compile-350w\inductor'
$env:TRITON_CACHE_DIR = 'E:\ai_training\compile-350w\triton'
$benchArgs += @('--out', 'E:\ai_training\compile-350w')
if ($env:RES_RESOURCE -eq 'gpu0' -and $env:RES_TICKET_ID) {
    & $python @benchArgs
} else {
    & gpu status
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & gpu run --yieldable --who conquer2-compile -- $python @benchArgs
}
exit $LASTEXITCODE
