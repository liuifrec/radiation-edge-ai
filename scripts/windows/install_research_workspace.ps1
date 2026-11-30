<# Install the GUI into its own external environment. Existing scientific and PLUS interpreters stay separate. #>
[CmdletBinding()]
param(
    [string]$Python = 'python',
    [string]$DataRoot = $(if ($env:RADEDGE_DATA_ROOT) { $env:RADEDGE_DATA_ROOT } else { 'D:\radiation-edge-ai-data' }),
    [switch]$WithSpotiflow,
    [string]$Wheelhouse
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$external = [IO.Path]::GetFullPath($DataRoot)
if ($external -eq $repo -or $external.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a data root outside the source checkout.'
}
$dest = Join-Path $external 'envs\research-workspace'
$hostPython = Join-Path $dest 'Scripts\python.exe'
$marker = Join-Path $dest 'radedge-workspace.txt'
if (Test-Path -LiteralPath $dest) {
    if (-not (Test-Path -LiteralPath $marker -PathType Leaf)) {
        throw "An unmanaged environment already exists at $dest. Choose another external root."
    }
} else {
    & $Python -c "import sys, tkinter; assert sys.version_info >= (3, 9), 'Requires Python 3.9+ with Tk'"
    if ($LASTEXITCODE) { throw 'Install a Windows Python distribution with Tk.' }
    & $Python -m venv $dest
    if ($LASTEXITCODE) { throw 'Failed to create the workspace environment.' }
    [IO.File]::WriteAllText($marker, "Radiation Edge AI research workspace")
}
$pipSource = @()
if ($Wheelhouse) {
    $localWheels = (Resolve-Path -LiteralPath $Wheelhouse).Path
    if (-not (Test-Path -LiteralPath $localWheels -PathType Container)) { throw 'Supply a local wheelhouse directory.' }
    $pipSource = @('--no-index', '--find-links', $localWheels)
}
& $hostPython -m pip install @pipSource ($repo + '[analysis]')
if ($LASTEXITCODE) { throw 'Installation failed. Re-run this command after resolving the pip error.' }
& $hostPython -m pip check
if ($LASTEXITCODE) { throw 'The desktop environment has a dependency conflict.' }
& $hostPython -c "import tkinter, numpy, PIL, radiation_edge_ai.research_desktop"
if ($LASTEXITCODE) { throw 'The installed desktop or a required dependency could not be imported.' }
if ($WithSpotiflow) {
    & $hostPython -m pip install @pipSource ($repo + '[spotiflow]')
    if ($LASTEXITCODE) { throw 'Spotiflow dependency installation failed. Check the Python version and wheel availability.' }
    & $hostPython -c "import onnxruntime, spotiflow, torch; from spotiflow.model import Spotiflow"
    if ($LASTEXITCODE) { throw 'Spotiflow or an inference dependency could not be imported.' }
    [IO.File]::WriteAllText((Join-Path $dest 'spotiflow-runtime.txt'), 'Spotiflow CPU enabled')
}
Write-Output "Start with .\scripts\windows\start_radedge_desktop.ps1 -DataRoot `"$external`""
