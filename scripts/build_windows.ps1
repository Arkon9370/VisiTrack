$ErrorActionPreference = 'Stop'
$BuildScript = Join-Path $PSScriptRoot 'build.py'
if ($env:VISITRACK_BUILD_PYTHON) {
    & $env:VISITRACK_BUILD_PYTHON $BuildScript @args
} else {
    & py -3.11 $BuildScript @args
}
exit $LASTEXITCODE
