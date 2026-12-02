<#
.SYNOPSIS
Launch the local research GUI over the existing radedge workflows.
No Docker, CUDA, package installation or model downloads are performed.
#>
[CmdletBinding()]
param(
    [string]$Python,
    [string]$DataRoot = $(if ($env:RADEDGE_DATA_ROOT) { $env:RADEDGE_DATA_ROOT } else { 'D:\radiation-edge-ai-data' }),
    [switch]$Advanced,
    [switch]$Discover
)
$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$PreviousPythonPath = $env:PYTHONPATH
$PreviousIOEncoding = $env:PYTHONIOENCODING
$PreviousRoot = $env:RADEDGE_REPO_ROOT
$PreviousBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    if (-not $Python) {
        $installed = Join-Path $DataRoot 'envs\research-workspace\Scripts\python.exe'
        $Python = if (Test-Path -LiteralPath $installed) { $installed } else { 'python' }
    }
    $env:RADEDGE_REPO_ROOT = $RepoRoot
    $env:PYTHONPATH = Join-Path $RepoRoot 'src'
    $env:PYTHONIOENCODING = 'utf-8:backslashreplace'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $options = @('--data-root', $DataRoot)
    if ($Advanced) { $options += '--advanced' }
    if ($Discover) { $options += '--discover' }
    & $Python -m radiation_edge_ai.desktop @options
    if ($LASTEXITCODE -ne 0) {
        throw 'Desktop launcher failed. Keep console output; do not change frozen models or SDK.'
    }
} finally {
    $env:PYTHONPATH = $PreviousPythonPath
    $env:RADEDGE_REPO_ROOT = $PreviousRoot
    $env:PYTHONIOENCODING = $PreviousIOEncoding
    $env:PYTHONDONTWRITEBYTECODE = $PreviousBytecode
}
