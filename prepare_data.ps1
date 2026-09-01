# LGDS Data Preparation Script (PowerShell - using Python API)
# Runs all data preparation steps on Modal.com with skip-if-exists logic
# Usage: .\prepare_data.ps1

param()

$ErrorActionPreference = "Stop"

# Modal app name
$APP = "lgds-data-prep"

# Data directory on Modal volume
$DATA_DIR = "/vol/checkpoints/data"

function Write-Info { param($msg) Write-Host "[INFO] $msg" -ForegroundColor Green }
function Write-Warn { param($msg) Write-Host "[WARN] $msg" -ForegroundColor Yellow }
function Write-ErrorMsg { param($msg) Write-Host "[ERROR] $msg" -ForegroundColor Red }

# Run modal command via Python API (avoids CLI deprecation warning)
function Run-ModalPython {
    param($functionName, $args)
    $argList = $args -join '", "'
    $pythonCmd = @"
from modal import Function
fn = Function.from_name('$APP', '$functionName')
result = fn.remote($argList)
print(result)
"@
    Write-Info "Running: $functionName($argList)"
    try {
        $output = python -c $pythonCmd 2>&1
        Write-Info "Completed: $functionName"
        return $output
    } catch {
        Write-ErrorMsg "Failed: $functionName"
        Write-ErrorMsg $_
        return $null
    }
}

# List data files via Python
function Get-ModalFiles {
    $pythonCmd = @"
from modal import Function
fn = Function.from_name('$APP', 'list_data')
result = fn.remote()
import json
print(json.dumps(result))
"@
    $output = python -c $pythonCmd 2>&1
    return $output | ConvertFrom-Json
}

# Check if file exists and get size
function Get-ModalFileInfo {
    param($path)
    $files = Get-ModalFiles
    foreach ($f in $files.files) {
        if ($f.path -eq $path) { return $f }
    }
    return $null
}

Write-Host "============================================"
Write-Host "LGDS Data Preparation Pipeline"
Write-Host "============================================"
Write-Host ""

# ============================================
# STEP 1: Download GSM8K
# ============================================
$GSM8K_TRAIN = "${DATA_DIR}/gsm8k_train.jsonl"
$file = Get-ModalFileInfo $GSM8K_TRAIN
if ($file) {
    Write-Info "GSM8K already exists ($($file.size) bytes), skipping download"
} else {
    Write-Info "Downloading GSM8K..."
    Run-ModalPython "prepare_gsm8k_data" @($DATA_DIR)
}

# ============================================
# STEP 2: Generate GSM8K Teacher Traces
# ============================================
$GSM8K_ENRICHED = "${DATA_DIR}/gsm8k_enriched.jsonl"
$file = Get-ModalFileInfo $GSM8K_ENRICHED
if ($file -and $file.size -gt 1000000) {
    Write-Info "GSM8K enriched already exists ($($file.size) bytes), skipping generation"
} else {
    Write-Info "Generating GSM8K teacher traces (8 rollouts, T=6)..."
    Write-Warn "This takes 4-6 hours on A100. Monitor with: modal container logs <container_id>"
    Run-ModalPython "generate_teacher_traces" @($GSM8K_TRAIN, $GSM8K_ENRICHED, "Qwen/Qwen3-1.7B", 6, 8, 1)
}

# ============================================
# STEP 3: Build GSM8K Vocabulary
# ============================================
$VOCAB = "${DATA_DIR}/vocab.json"
$file = Get-ModalFileInfo $VOCAB
if ($file) {
    Write-Info "Vocabulary already exists ($($file.size) bytes), skipping build"
} else {
    Write-Info "Building restricted vocabulary (|Σ|=8192)..."
    Run-ModalPython "build_vocab" @($GSM8K_ENRICHED, $VOCAB, 8192, "Qwen/Qwen3-1.7B")
}

# ============================================
# STEP 4: Encode GSM8K Records
# ============================================
$GSM8K_ENCODED = "${DATA_DIR}/gsm8k_encoded.jsonl"
$file = Get-ModalFileInfo $GSM8K_ENCODED
if ($file) {
    Write-Info "GSM8K encoded already exists ($($file.size) bytes), skipping encoding"
} else {
    Write-Info "Encoding GSM8K records with restricted vocabulary..."
    Run-ModalPython "encode_records" @($GSM8K_ENRICHED, $VOCAB, $GSM8K_ENCODED, "Qwen/Qwen3-1.7B", 16)
}

# ============================================
# STEP 5: Download MATH
# ============================================
$MATH_TRAIN = "${DATA_DIR}/math_train.jsonl"
$file = Get-ModalFileInfo $MATH_TRAIN
if ($file) {
    Write-Info "MATH already exists ($($file.size) bytes), skipping download"
} else {
    Write-Info "Downloading MATH (HuggingFaceH4/MATH-500)..."
    Run-ModalPython "prepare_math_data" @($DATA_DIR)
}

# ============================================
# STEP 6: Generate MATH Teacher Traces
# ============================================
$MATH_ENRICHED = "${DATA_DIR}/math_enriched.jsonl"
$file = Get-ModalFileInfo $MATH_ENRICHED
if ($file -and $file.size -gt 100000) {
    Write-Info "MATH enriched already exists ($($file.size) bytes), skipping generation"
} else {
    Write-Info "Generating MATH teacher traces..."
    Run-ModalPython "generate_teacher_traces" @($MATH_TRAIN, $MATH_ENRICHED, "Qwen/Qwen3-1.7B", 6, 8, 1)
}

# ============================================
# STEP 7: Build MATH Vocabulary
# ============================================
$MATH_VOCAB = "${DATA_DIR}/math_vocab.json"
$file = Get-ModalFileInfo $MATH_VOCAB
if ($file) {
    Write-Info "MATH vocabulary already exists ($($file.size) bytes), skipping build"
} else {
    Write-Info "Building MATH vocabulary..."
    Run-ModalPython "build_vocab" @($MATH_ENRICHED, $MATH_VOCAB, 8192, "Qwen/Qwen3-1.7B")
}

# ============================================
# STEP 8: Encode MATH Records
# ============================================
$MATH_ENCODED = "${DATA_DIR}/math_encoded.jsonl"
$file = Get-ModalFileInfo $MATH_ENCODED
if ($file) {
    Write-Info "MATH encoded already exists ($($file.size) bytes), skipping encoding"
} else {
    Write-Info "Encoding MATH records..."
    Run-ModalPython "encode_records" @($MATH_ENRICHED, $MATH_VOCAB, $MATH_ENCODED, "Qwen/Qwen3-1.7B", 16)
}

# ============================================
# FINAL: List all data files
# ============================================
Write-Host ""
Write-Host "============================================"
Write-Host "Data Preparation Complete - File Summary"
Write-Host "============================================"
$files = Get-ModalFiles
foreach ($f in $files.files) {
    $sizeMB = [math]::Round($f.size / 1MB, 2)
    Write-Host "  $($f.path): $sizeMB MB"
}

Write-Host ""
Write-Info "All data preparation steps completed!"
Write-Host ""
Write-Host "Expected training-ready files:"
Write-Host "  - $GSM8K_ENCODED  (GSM8K training data)"
Write-Host "  - $MATH_ENCODED   (MATH training data)"
Write-Host "  - $VOCAB          (GSM8K vocabulary, |Σ|=8192)"
Write-Host "  - $MATH_VOCAB     (MATH vocabulary, |Σ|=8192)"