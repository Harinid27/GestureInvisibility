Set-Location $PSScriptRoot
if (Test-Path ".\.venv\Scripts\python.exe") {
    & ".\.venv\Scripts\python.exe" main.py @args
} else {
    Write-Host "[ERROR] Virtual environment .venv not found." -ForegroundColor Red
    Write-Host "Please create it first: py -3.11 -m venv .venv" -ForegroundColor Yellow
}
