$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if ($env:VISITRACK_PYTHON) {
    & $env:VISITRACK_PYTHON -c "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))"
    if ($LASTEXITCODE -ne 0) { throw "VISITRACK_PYTHON must point to Python 3.10 to 3.12." }
    & $env:VISITRACK_PYTHON -m venv .venv
} else {
    $version = $null
    foreach ($candidate in @("3.12", "3.11", "3.10")) {
        & py "-$candidate" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $version = $candidate
            break
        }
    }
    if (!$version) { throw "Install Python 3.10 to 3.12 or set VISITRACK_PYTHON to its executable." }
    & py "-$version" -m venv .venv
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$torchIndex = $env:VISITRACK_TORCH_INDEX
if (!$torchIndex) {
    $torchIndex = "https://download.pytorch.org/whl/cpu"
    if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
        & nvidia-smi.exe -L *> $null
        if ($LASTEXITCODE -eq 0) { $torchIndex = "https://download.pytorch.org/whl/cu121" }
    }
}
& .venv/Scripts/python.exe -m pip install torch==2.2.2 torchvision==0.17.2 --index-url $torchIndex
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .venv/Scripts/python.exe -m pip install -r requirements.txt -e .
exit $LASTEXITCODE
