[CmdletBinding()]
param(
    [int]$Port = 8765,
    [string]$DataDir = '.local-data',
    [switch]$NoOpen
)

$ErrorActionPreference = 'Stop'
$vrRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$vrCache = Join-Path $vrRoot '.uv-cache'
$vrUv = Get-Command uv -ErrorAction SilentlyContinue
$vrPython = Join-Path $vrRoot '.venv\Scripts\python.exe'

Push-Location $vrRoot
try {
    if ($vrUv) {
        $vrArguments = @('--cache-dir', $vrCache, 'run', '--offline', '--frozen', 'vocal-repairer', '--port', "$Port", '--data-dir', $DataDir)
        if (-not $NoOpen) { $vrArguments += '--open' }
        & $vrUv.Source @vrArguments
    }
    elseif (Test-Path -LiteralPath $vrPython) {
        $vrArguments = @('-m', 'vocal_repairer', '--port', "$Port", '--data-dir', $DataDir)
        if (-not $NoOpen) { $vrArguments += '--open' }
        & $vrPython @vrArguments
    }
    else {
        throw 'uv is required for setup, or an existing .venv is required for offline startup.'
    }
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
