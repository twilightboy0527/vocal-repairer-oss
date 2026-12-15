[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$vrRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$vrCache = Join-Path $vrRoot '.uv-cache'
$vrUv = Get-Command uv -ErrorAction SilentlyContinue
$vrPython = Join-Path $vrRoot '.venv\Scripts\python.exe'

Push-Location $vrRoot
try {
    if ($vrUv) {
        & $vrUv.Source --cache-dir $vrCache run --offline --frozen python -m unittest discover -s tests -v
    }
    elseif (Test-Path -LiteralPath $vrPython) {
        & $vrPython -m unittest discover -s tests -v
    }
    else {
        throw 'uv is required for setup, or an existing .venv is required for offline tests.'
    }
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
