# One-command setup for Windows.
#   powershell -ExecutionPolicy Bypass -File setup.ps1            # everything
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -SkipModels  # skip the ~4 GB Ollama downloads
param([switch]$SkipModels)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# 1. prerequisites -----------------------------------------------------------
Step "Checking Python (3.10+ needed)"
$py = $null
foreach ($cand in @("python", "py")) {
    if (Get-Command $cand -ErrorAction SilentlyContinue) {
        $v = & $cand -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($v -and [version]$v -ge [version]"3.10") { $py = $cand; break }
    }
}
if (-not $py) { throw "Python 3.10+ not found. Install it from https://www.python.org/downloads/ (tick 'Add to PATH')." }
Write-Host "Using $py $v"

Step "Checking Ollama"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw "Ollama not found. Install it with:  winget install Ollama.Ollama   (or https://ollama.com/download), then re-run."
}

# 2. Python environments -------------------------------------------------------
foreach ($proj in @("plastify-vision-agent", "plasticpay-rag-app")) {
    Step "Creating virtual environment for $proj (first time takes a few minutes)"
    $dir = Join-Path $root $proj
    if (-not (Test-Path (Join-Path $dir ".venv"))) { & $py -m venv (Join-Path $dir ".venv") }
    $vpy = Join-Path $dir ".venv\Scripts\python.exe"
    & $vpy -m pip install --upgrade pip --quiet
    & $vpy -m pip install -r (Join-Path $dir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install failed for $proj" }
}

# 3. local models --------------------------------------------------------------
if (-not $SkipModels) {
    Step "Downloading local Qwen models via Ollama (~4 GB, resumes if interrupted)"
    foreach ($m in @("qwen3-vl:4b", "qwen3-embedding:0.6b")) {
        for ($i = 1; $i -le 5; $i++) {
            ollama pull $m
            if ($LASTEXITCODE -eq 0) { break }
            Write-Host "Download interrupted, retrying ($i/5)..."; Start-Sleep 5
        }
        if ($LASTEXITCODE -ne 0) { throw "Could not download $m. Check your internet and re-run setup." }
    }

    Step "Building the chatbot knowledge base"
    Push-Location (Join-Path $root "plasticpay-rag-app")
    & .\.venv\Scripts\python.exe ingest.py
    Pop-Location
} else {
    Write-Host "`nSkipped models. Later run:  ollama pull qwen3-vl:4b; ollama pull qwen3-embedding:0.6b"
    Write-Host "then:  cd plasticpay-rag-app; .\.venv\Scripts\python ingest.py"
}

Step "Done. Start everything with:  powershell -ExecutionPolicy Bypass -File start.ps1"
