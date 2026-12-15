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
# The upstream research tools also use RADEDGE_DATA_ROOT for the images
# directory. Only infer its parent for an unambiguous, configured workspace.
if (-not $PSBoundParameters.ContainsKey('DataRoot') -and $env:RADEDGE_DATA_ROOT) {
    $images = [IO.DirectoryInfo]::new([IO.Path]::GetFullPath($DataRoot))
    if ($images.Name -eq 'data' -and $images.Parent -and
        -not (Test-Path -LiteralPath (Join-Path $images.FullName 'models')) -and
        -not (Test-Path -LiteralPath (Join-Path $images.FullName 'envs')) -and
        (Test-Path -LiteralPath (Join-Path $images.Parent.FullName 'models') -PathType Container) -and
        (Test-Path -LiteralPath (Join-Path $images.Parent.FullName 'envs\research-workspace\Scripts\python.exe') -PathType Leaf)) {
        $DataRoot = $images.Parent.FullName
    }
}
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
