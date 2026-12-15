[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$vrRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$vrCache = Join-Path $vrRoot '.uv-cache'
$vrUv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $vrUv) {
    throw 'uv is required for setup. Install a trusted uv release, then rerun this script.'
}

Push-Location $vrRoot
try {
    & $vrUv.Source --cache-dir $vrCache sync --frozen
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
