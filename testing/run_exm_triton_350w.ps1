param([switch]$DryRun, [switch]$VerifyOnly, [switch]$Trace)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = if ($env:AITK_PYTHON) { $env:AITK_PYTHON } else { Join-Path $repoRoot '.venv/Scripts/python.exe' }
$runner = Join-Path $PSScriptRoot 'bench_foreach_exm_gpu.py'
$env:PYTHONDONTWRITEBYTECODE = '1'
if (-not $env:AITK_WAVE3_BENCH) { $env:AITK_WAVE3_BENCH = Join-Path $repoRoot 'testing/bench_out' }
$benchArgs = @('--arms', 'moss-exm-opt', '--steps', '15', '--warmup', '5', '--exm-triton-ab')
if ($Trace) { $benchArgs += '--trace' }
if ($DryRun) {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    $env:ACCELERATE_USE_CPU = 'true'
    & $python -B -X utf8 $runner @benchArgs --dry-run
    exit $LASTEXITCODE
}
if ($env:RES_RESOURCE -ne 'gpu0' -or -not $env:RES_TICKET_ID) {
    gpu status
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $childArgs = @('-NoProfile', '-ExecutionPolicy', 'RemoteSigned', '-File', $PSCommandPath)
    if ($VerifyOnly) { $childArgs += '-VerifyOnly' }
    if ($Trace) { $childArgs += '-Trace' }
    gpu run --yieldable --who exm2-350w -- powershell @childArgs
    exit $LASTEXITCODE
}

$shared = @(Get-Volume -FileSystemLabel 'Shared' -ErrorAction Stop)
if ($shared.Count -ne 1 -or -not $shared[0].DriveLetter) { throw 'Expected one mounted volume labelled Shared' }
$drive = $shared[0].DriveLetter
$out = "${drive}:\ai_training\exm2-350w"
if ($Trace) { $out += '-trace' }
$env:MODELS_PATH = "${drive}:/ai_models/comfyUI/models"
$env:ACCELERATE_USE_CPU = 'false'
Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:TRANSFORMERS_OFFLINE, Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
$power = & nvidia-smi -i 0 --query-gpu=power.limit --format=csv,noheader,nounits
if ($LASTEXITCODE -or [double]::Parse($power.Trim(), [cultureinfo]::InvariantCulture) -ne 350) {
    throw "Expected GPU 0 at 350 W, observed '$power'"
}
if ($VerifyOnly) {
    $log = "$out-verify-$(Get-Date -Format yyyyMMdd-HHmmss).jsonl"
    & $python -B -X utf8 (Join-Path $PSScriptRoot 'verify_exm_triton_cuda.py') | Tee-Object $log
    exit $LASTEXITCODE
}
& $python -B -X utf8 $runner @benchArgs --out $out
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$results = Get-Content -Raw -LiteralPath (Join-Path $out 'results.json') | ConvertFrom-Json
$candidate = $results.rows | Where-Object arm -eq 'moss-exm-opt'
if (-not $candidate -or $null -eq $candidate.whole_slice_memory.peak_dedicated_vram_mib) {
    throw 'Candidate VRAM telemetry is missing'
}
$peakMiB = $candidate.whole_slice_memory.peak_dedicated_vram_mib
Write-Output "Candidate $($candidate.seconds_per_step) s/step, $($candidate.speedup)x Wave 1, whole-slice peak $peakMiB MiB"
if ($peakMiB -gt (15.5 * 1024)) { throw 'Candidate exceeded 15.5 GiB of dedicated VRAM' }
