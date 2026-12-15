<# Install the lightweight GUI in its own external environment. Scientific and PLUS runtimes stay separate. #>
[CmdletBinding()]
param(
    [string]$Python,
    [string]$DataRoot = $(if ($env:RADEDGE_DATA_ROOT) { $env:RADEDGE_DATA_ROOT } else { 'D:\radiation-edge-ai-data' }),
    [switch]$WithSpotiflow,
    [string]$Wheelhouse,
    [string]$SourceRoot,
    [switch]$ReuseExisting,
    [switch]$RequireExisting,
    [switch]$Repair
)
$ErrorActionPreference = 'Stop'
$repo = if ($SourceRoot) { (Resolve-Path -LiteralPath $SourceRoot).Path } else {
    (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
}
if (-not (Test-Path -LiteralPath (Join-Path $repo 'pyproject.toml') -PathType Leaf)) {
    throw 'The source directory does not contain the application package.'
}
$external = [IO.Path]::GetFullPath($DataRoot)
if ($external -eq $repo -or $external.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a data root outside the source checkout.'
}
$dest = Join-Path $external 'envs\research-workspace'
$hostPython = Join-Path $dest 'Scripts\python.exe'
$marker = Join-Path $dest 'radedge-workspace.txt'
$managedText = 'Radiation Edge AI research workspace'
if ($RequireExisting -and (
    -not $ReuseExisting -or $Repair -or $WithSpotiflow -or
    -not (Test-Path -LiteralPath $hostPython -PathType Leaf))) {
    throw 'A candidate requires the current managed GUI environment. No changes made.'
}
$pipSource = @()
if ($Wheelhouse) {
    $localWheels = (Resolve-Path -LiteralPath $Wheelhouse).Path
    if (-not (Test-Path -LiteralPath $localWheels -PathType Container)) { throw 'Supply a local wheelhouse directory.' }
    $pipSource = @('--no-index', '--find-links', $localWheels)
}
if (Test-Path -LiteralPath $dest) {
    if (-not (Test-Path -LiteralPath $marker -PathType Leaf) -or
        (Get-Content -LiteralPath $marker -Raw).Trim() -ne $managedText) {
        throw "An unmanaged environment already exists at $dest. Select another data root; this environment was not changed."
    }
}
if (-not (Test-Path -LiteralPath $hostPython -PathType Leaf)) {
    $candidates = @()
    if ($Python) {
        $candidates += @{program = $Python; arguments = @()}
    } else {
        if (Get-Command py -ErrorAction SilentlyContinue) { $candidates += @{program = 'py'; arguments = @('-3')} }
        $command = Get-Command python -ErrorAction SilentlyContinue
        if ($command -and $command.Source -notlike '*\WindowsApps\*') {
            $candidates += @{program = $command.Source; arguments = @()}
        }
    }
    $selected = $null
    foreach ($candidate in $candidates) {
        $program = $candidate.program
        $arguments = @($candidate.arguments)
        try {
            $probe = & $program @arguments -c "import sys, tkinter; assert sys.version_info >= (3, 9); print(sys.executable)" 2>&1
            if ($LASTEXITCODE -eq 0) { $selected = $candidate; break }
        } catch { }
    }
    if (-not $selected) {
        throw 'Python 3.9 or newer with Tk was not found. Install Windows Python with Tcl/Tk, or rerun with -Python C:\path\to\python.exe.'
    }
    [IO.Directory]::CreateDirectory($dest) | Out-Null
    [IO.File]::WriteAllText($marker, $managedText)
    $program = $selected.program
    $arguments = @($selected.arguments)
    & $program @arguments -m venv $dest
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $hostPython -PathType Leaf)) {
        throw "Could not create the managed GUI environment at $dest. Resolve the Python error and rerun setup."
    }
}

$previousPath = $env:PYTHONPATH
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    # Stable launchers execute this identified source; the host environment supplies GUI dependencies.
    $env:PYTHONPATH = Join-Path $repo 'src'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $healthy = $false
    if ($ReuseExisting -and -not $Repair) {
        try {
            $probe = & $hostPython -c "import sys, tkinter, numpy, PIL; assert sys.version_info >= (3, 9); import radiation_edge_ai.research_desktop" 2>&1
            if ($LASTEXITCODE -eq 0) {
                $probe = & $hostPython -m pip check 2>&1
                $healthy = $LASTEXITCODE -eq 0
            }
        } catch { $healthy = $false }
    }
    if ($healthy) {
        Write-Output "Using the verified GUI environment: $hostPython"
    } else {
        if ($RequireExisting) { throw 'GUI import or pip check failed. Candidate setup cannot repair the shared runtime.' }
        & $hostPython -m pip install @pipSource ($repo + '[analysis]')
        if ($LASTEXITCODE -ne 0) {
            throw 'GUI dependency installation failed. Resolve the pip error and rerun setup; use -Wheelhouse for offline installation.'
        }
        & $hostPython -m pip check
        if ($LASTEXITCODE -ne 0) { throw 'The managed GUI environment has a dependency conflict. Resolve the reported conflict before launching.' }
        & $hostPython -c "import sys, tkinter, numpy, PIL; assert sys.version_info >= (3, 9); import radiation_edge_ai.research_desktop"
        if ($LASTEXITCODE -ne 0) { throw 'The GUI or a required dependency could not be imported.' }
    }
    if ($WithSpotiflow) {
        & $hostPython -m pip install @pipSource ($repo + '[spotiflow]')
        if ($LASTEXITCODE -ne 0) { throw 'Spotiflow dependency installation failed. Check Python compatibility and wheel availability.' }
        & $hostPython -m pip check
        if ($LASTEXITCODE -ne 0) { throw 'Spotiflow installation left a GUI-environment dependency conflict.' }
        & $hostPython -c "import onnxruntime, spotiflow, torch; from spotiflow.model import Spotiflow"
        if ($LASTEXITCODE -ne 0) { throw 'Spotiflow or an inference dependency could not be imported.' }
        [IO.File]::WriteAllText((Join-Path $dest 'spotiflow-runtime.txt'), 'Spotiflow CPU enabled')
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
}
Write-Output "GUI ready: $hostPython"
Write-Output 'The application discovers scientific interpreters, qualified model artifacts and the PLUS runtime separately.'
