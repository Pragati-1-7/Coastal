# One-command setup for Windows.
#   powershell -ExecutionPolicy Bypass -File setup.ps1            # everything
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -SkipModels  # skip the ~4 GB Ollama downloads
param([switch]$SkipModels)
# Native tools (pip, ollama) write progress to stderr; in Windows PowerShell 5.1 that must not be fatal,
# so failures are detected with $LASTEXITCODE and explicit throws instead of ErrorActionPreference=Stop.
$ErrorActionPreference = "Continue"
trap { Write-Host "`nSETUP FAILED: $_" -ForegroundColor Red; exit 1 }
$root = $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# 1. prerequisites -----------------------------------------------------------
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}

function Install-WithWinget($id, $what) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { return $false }
    $ans = Read-Host "$what is not installed. Install it now with winget? [Y/n]"
    if ($ans -and $ans -notmatch '^[Yy]') { return $false }
    winget install --id $id -e --source winget
    Refresh-Path
    return $true
}

function Find-Python {
    foreach ($cand in @("python", "py")) {
        if (Get-Command $cand -ErrorAction SilentlyContinue) {
            $v = & $cand -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($v -and [version]$v -ge [version]"3.10") { return @($cand, $v) }
        }
    }
    return $null
}

Step "Checking Python (3.10+ needed)"
$found = Find-Python
if (-not $found -and (Install-WithWinget "Python.Python.3.12" "Python 3.12")) { $found = Find-Python }
if (-not $found) { throw "Python 3.10+ not found. Install it from https://www.python.org/downloads/ (tick 'Add to PATH'), then re-run." }
$py, $v = $found
Write-Host "Using $py $v"

Step "Checking Ollama"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Install-WithWinget "Ollama.Ollama" "Ollama (runs the local AI models)" | Out-Null
    $local = Join-Path $env:LOCALAPPDATA "Programs\Ollama"
    if (Test-Path $local) { $env:Path += ";$local" }
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw "Ollama not found. Install it from https://ollama.com/download, then re-run."
}
ollama list *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Starting the Ollama server..."
    Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep 5
}

# 2. Python environments -------------------------------------------------------
foreach ($proj in @("plastify-vision-agent", "plasticpay-rag-app")) {
    Step "Creating virtual environment for $proj (first time takes a few minutes)"
    $dir = Join-Path $root $proj
    if (-not (Test-Path (Join-Path $dir ".venv\Scripts\python.exe"))) { & $py -m venv (Join-Path $dir ".venv") }
    $vpy = Join-Path $dir ".venv\Scripts\python.exe"
    if (-not (Test-Path $vpy)) { throw "Could not create the Python environment for $proj" }
    & $vpy -m pip install --upgrade pip --quiet --disable-pip-version-check
    & $vpy -m pip install -r (Join-Path $dir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install failed for $proj" }
}

# chatbot cloud keys template (optional; the app works without keys, just slower)
$envFile = Join-Path $root "plasticpay-rag-app\.env"
if (-not (Test-Path $envFile)) { Copy-Item (Join-Path $root "plasticpay-rag-app\.env.example") $envFile }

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
    $ok = $LASTEXITCODE -eq 0
    Pop-Location
    if (-not $ok) { throw "Building the knowledge base failed (is Ollama running? try: ollama list)" }
} else {
    Write-Host "`nSkipped models. Later run:  ollama pull qwen3-vl:4b; ollama pull qwen3-embedding:0.6b"
    Write-Host "then:  cd plasticpay-rag-app; .\.venv\Scripts\python ingest.py"
}

Step "Done. Start everything: double-click start.bat  (or: powershell -ExecutionPolicy Bypass -File start.ps1)"
