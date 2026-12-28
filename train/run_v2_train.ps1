# One-click local GPU training, quantization & hold-out comparison for SIRAG-Arabic-OCR v2.onnx
# Runs locally on NVIDIA GeForce RTX 3060 Ti (8 GB VRAM) using the isolated .venv-train environment.
# NOTE (P1, 2026-12-27): this is the legacy trainer over data\v2_pack (no cleaned pack / negatives /
# audited holdout). For the reproducible cleaned + leak-gated workflow see train\clean_v2_pack.py,
# train\build_holdout_audited.py and the "Local v2 Clean-Pack and Audited-Holdout Checks" section in
# BENCHMARKS.md.
param(
    [int]$TrainCount = 18000,
    [int]$ValCount = 1000,
    [int]$Epochs = 8,
    [double]$Lr = 1.2e-4,
    [switch]$SkipSynthGen
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv-train\Scripts\python.exe"
$BaseCkpt = Join-Path $Root "checkpoints\v1.safetensors"
$PackDir = Join-Path $Root "data\v2_pack"
$RunDir = Join-Path $Root "runs\v2"

if (-not (Test-Path $Py)) {
    throw "Missing .venv-train at $Py. Create it first (see train/V2_TRAINING_PLAN.md)."
}
if (-not (Test-Path $BaseCkpt)) {
    throw "Missing warm-start checkpoint at $BaseCkpt."
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

if (-not $SkipSynthGen -or -not (Test-Path (Join-Path $PackDir "synth_train\labels.tsv"))) {
    Write-Host "[1/4] Generating targeted v2 synthetic dataset ($TrainCount train / $ValCount val)..." -ForegroundColor Cyan
    $CorpusArgs = @()
    $NatCorpus = Join-Path $PackDir "natural_corpus.txt"
    if (Test-Path $NatCorpus) { $CorpusArgs = @("--corpus", $NatCorpus) }
    & $Py (Join-Path $Root "train\build_v2_dataset.py") generate-synth `
        --out $PackDir --holdout-dir (Join-Path $PackDir "holdout_real") `
        @CorpusArgs --train-count $TrainCount --val-count $ValCount --seed 42
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$DataDirs = @((Join-Path $PackDir "synth_train"))
if (Test-Path (Join-Path $PackDir "real_replay\labels.tsv")) {
    $DataDirs += (Join-Path $PackDir "real_replay")
}

$ExtraValArgs = @()
$RealHoldoutLabels = Join-Path $PackDir "holdout_real\labels.tsv"
if (Test-Path $RealHoldoutLabels) {
    $ExtraValArgs = @("--extra-val", (Join-Path $PackDir "holdout_real"))
}

Write-Host "[2/4] Fine-tuning SIRAG-Arabic-OCR v2 on local GPU (warm-start from v1.safetensors)..." -ForegroundColor Cyan
$Fp32Out = Join-Path $RunDir "sirag_ocr_v2_fp32.onnx"
& $Py (Join-Path $Root "train\reader.py") `
    --base $BaseCkpt `
    --data @DataDirs `
    --val-data (Join-Path $PackDir "synth_val") `
    @ExtraValArgs `
    --d 384 --heads 6 --layers 6 --line-height 64 `
    --epochs $Epochs --lr $Lr --warmup-steps 250 `
    --max-pixels 24576 --grad-accum 4 --ema-decay 0.998 --amp `
    --out $Fp32Out --name v2
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/4] Quantizing to compact FP16-weight (v2.onnx) and INT8 (v2-int8.onnx)..." -ForegroundColor Cyan
$V2Fp16 = Join-Path $RunDir "v2.onnx"
$V2Int8 = Join-Path $RunDir "v2-int8.onnx"
& $Py (Join-Path $Root "train\quantize.py") --src $Fp32Out --out $V2Fp16 --mode fp16w --version v2
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py (Join-Path $Root "train\quantize.py") --src $Fp32Out --out $V2Int8 --mode int8 --version v2-int8
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/4] Running v1.onnx vs v2.onnx Hold-out Benchmark comparison..." -ForegroundColor Cyan
$BenchDir = if (Test-Path $RealHoldoutLabels) { Join-Path $PackDir "holdout_real" } else { Join-Path $PackDir "synth_val" }
$V1 = Join-Path $Root "build_models\models\v1.onnx"
if (-not (Test-Path $V1)) { $V1 = Join-Path $Root "checkpoints\v1.onnx" }
if (-not (Test-Path $V1)) { throw "Missing baseline v1.onnx (looked in build_models\models and checkpoints)." }
& $Py (Join-Path $Root "train\build_v2_dataset.py") eval-compare `
    --benchmark $BenchDir `
    --v1 $V1 `
    --v2 $V2Fp16
