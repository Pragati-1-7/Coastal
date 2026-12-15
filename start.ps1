# Start both apps on Windows (each in its own window).
#   powershell -ExecutionPolicy Bypass -File start.ps1
$root = $PSScriptRoot
$vision = Join-Path $root "plastify-vision-agent"
$rag = Join-Path $root "plasticpay-rag-app"

foreach ($d in @($vision, $rag)) {
    if (-not (Test-Path (Join-Path $d ".venv\Scripts\python.exe"))) { throw "Run setup.ps1 first." }
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { throw "Ollama not found: install it and run setup.ps1." }
ollama list *> $null   # wakes the Ollama server if it is not running

Start-Process powershell -WorkingDirectory $rag -ArgumentList "-NoExit", "-Command",
    "& '.\.venv\Scripts\python.exe' -m uvicorn app.main:app --port 8000"
Start-Process powershell -WorkingDirectory $vision -ArgumentList "-NoExit", "-Command",
    "& '.\.venv\Scripts\python.exe' main.py dashboard --port 8100"

Write-Host ""
Write-Host "PlasticPay chat app   : http://localhost:8000" -ForegroundColor Green
Write-Host "Plastify control room : http://localhost:8100" -ForegroundColor Green
Write-Host ""
Write-Host "Sample all cameras once :  cd plastify-vision-agent; .\.venv\Scripts\python main.py once"
Write-Host "Run the camera scheduler:  cd plastify-vision-agent; .\.venv\Scripts\python main.py run"
foreach ($url in @("http://localhost:8000", "http://localhost:8100")) {
    Write-Host "Waiting for $url ..." -NoNewline
    for ($i = 0; $i -lt 90; $i++) {
        try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 }
    }
    Write-Host " ready"
    Start-Process $url
}
