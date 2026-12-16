<#
.SYNOPSIS
Stage an identified local application, check its GUI runtime, and create a permanent launcher.
.DESCRIPTION
Run from a reviewed checkout. The default revision is its committed HEAD. Scientific model
files, PLUS, firmware and scientific Python environments are discovered separately.
-Candidate stages a separate, revision-specific development launcher. It never creates
a shortcut or installs packages into the shared environment.
#>
[CmdletBinding()]
param(
    [ValidatePattern('^$|^[0-9a-f]{40}$')][string]$Commit,
    [string]$DataRoot = $(if ($env:RADEDGE_DATA_ROOT) { $env:RADEDGE_DATA_ROOT } else { 'D:\radiation-edge-ai-data' }),
    [string]$ReleaseRoot,
    [string]$Python,
    [string]$Wheelhouse,
    [Alias('Repair')][switch]$RepairHostRuntime,
    [switch]$Candidate,
    [switch]$NoShortcut,
    [string]$ShortcutDirectory,
    [switch]$Launch
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$DataRoot = [IO.Path]::GetFullPath($DataRoot)
if (-not $Commit) {
    $Commit = & git -C $repo -c "safe.directory=$($repo.Replace('\','/'))" rev-parse --verify HEAD
    if ($LASTEXITCODE -ne 0 -or $Commit -notmatch '^[0-9a-f]{40}$') { throw 'Cannot identify the committed checkout revision.' }
}
if ($Candidate) {
    if ($ReleaseRoot -or $RepairHostRuntime -or $Python -or $Wheelhouse -or $ShortcutDirectory) {
        throw 'Candidate staging requires the existing environment and a dedicated release root.'
    }
    $NoShortcut = $true
    $ReleaseRoot = Join-Path $DataRoot ('candidates\kl720-' + $Commit.Substring(0,12))
} elseif (-not $ReleaseRoot) {
    $ReleaseRoot = Join-Path $DataRoot 'research-software'
}
$ReleaseRoot = [IO.Path]::GetFullPath($ReleaseRoot)
Write-Output "Setting up committed revision $Commit"

$stableScript = Join-Path $ReleaseRoot 'Start Radiation Edge AI.ps1'
$stableCommand = Join-Path $ReleaseRoot 'Start Radiation Edge AI.cmd'
$activation = Join-Path $ReleaseRoot 'active-workspace.json'
$ownedFiles = @($stableScript, $stableCommand)
if (@($ownedFiles | Where-Object { Test-Path -LiteralPath $_ }).Count -gt 0 -or
    (Test-Path -LiteralPath $activation)) {
    if (-not (Test-Path -LiteralPath $activation -PathType Leaf)) {
        throw 'A launcher already exists without a setup receipt. Keep it and select another -ReleaseRoot.'
    }
    $previous = Get-Content -LiteralPath $activation -Raw | ConvertFrom-Json
    if ($previous.schema -ne 'local_npu_setup_v1') { throw 'The existing launcher receipt is not managed by this setup command.' }
    foreach ($pair in @(@($stableScript, $previous.script_sha256), @($stableCommand, $previous.command_sha256))) {
        if (-not (Test-Path -LiteralPath $pair[0] -PathType Leaf) -or
            (Get-FileHash -LiteralPath $pair[0] -Algorithm SHA256).Hash.ToLowerInvariant() -ne $pair[1]) {
            throw 'A permanent launcher was modified or is missing. Keep it and select another -ReleaseRoot.'
        }
    }
}

& (Join-Path $PSScriptRoot 'stage_research_release.ps1') -Commit $Commit -ReleaseRoot $ReleaseRoot
$source = Join-Path (Join-Path $ReleaseRoot $Commit) 'source'
$installer = @{
    DataRoot = $DataRoot
    SourceRoot = $source
    ReuseExisting = $true
    Repair = [bool]$RepairHostRuntime
    RequireExisting = [bool]$Candidate
}
if ($Python) { $installer.Python = $Python }
if ($Wheelhouse) { $installer.Wheelhouse = $Wheelhouse }
& (Join-Path $PSScriptRoot 'install_research_workspace.ps1') @installer
$hostPython = Join-Path $DataRoot 'envs\research-workspace\Scripts\python.exe'
$sourceLauncher = Join-Path $source 'scripts\windows\start_radedge_desktop.ps1'

if ($Candidate) {
    # A commit can predate isolation even when setup itself supports -Candidate.
    # Check the selected source with no inherited Python path before activation.
    $probe = @'
import os, sys
from pathlib import Path
source, data, revision = sys.argv[1:]
sys.path.insert(0, source)
os.environ['RADEDGE_CANDIDATE_COMMIT'] = revision
from radiation_edge_ai import research_preferences as prefs
config = Path(data).resolve() / 'config'
if (not hasattr(prefs, 'advanced_preferences_path')
        or prefs.preferences_path(data) != config / f'research_workspace-{revision}.json'
        or prefs.advanced_preferences_path(data) != config / f'desktop-{revision}.json'):
    sys.exit(1)
'@
    & $hostPython -I -B -c $probe (Join-Path $source 'src') $DataRoot $Commit
    if ($LASTEXITCODE -ne 0) {
        throw 'Selected revision cannot isolate candidate settings. No candidate launcher was activated.'
    }
}

# Paths are PowerShell literals, not interpolated command text.
$scriptBody = @'
# Managed by scripts/windows/setup_local_npu.ps1.
[CmdletBinding()]
param([switch]$Advanced, [switch]$Discover)
$ErrorActionPreference = 'Stop'
$options = @{Python = '__PYTHON__'; DataRoot = '__DATA__'; Advanced = [bool]$Advanced}
if ($Discover) {
    if (-not (Get-Command '__LAUNCHER__').Parameters.ContainsKey('Discover')) {
        throw 'This selected source revision predates launcher discovery. Open its workspace to inspect available runtimes.'
    }
    $options.Discover = $true
}
$savedRevision = $env:RADEDGE_CANDIDATE_COMMIT
try {
    $env:RADEDGE_CANDIDATE_COMMIT = '__CANDIDATE__'
    & '__LAUNCHER__' @options
} finally {
    $env:RADEDGE_CANDIDATE_COMMIT = $savedRevision
}
'@
$candidateRevision = if ($Candidate) { $Commit } else { '' }
$scriptBody = $scriptBody.Replace('__CANDIDATE__', $candidateRevision)
$scriptBody = $scriptBody.Replace('__LAUNCHER__', $sourceLauncher.Replace("'", "''"))
$scriptBody = $scriptBody.Replace('__PYTHON__', $hostPython.Replace("'", "''"))
$scriptBody = $scriptBody.Replace('__DATA__', $DataRoot.Replace("'", "''"))
$commandBody = @'
@echo off
setlocal
set "DISCOVER="
if /i "%~1"=="-Discover" set "DISCOVER=-Discover"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start Radiation Edge AI.ps1" %DISCOVER%
if errorlevel 1 (
  echo The workspace could not start. Keep the message above for troubleshooting.
  pause
  exit /b 1
)
'@
$commandBody = $commandBody -replace '\r?\n', [Environment]::NewLine
$temporary = Join-Path $ReleaseRoot ('.activate-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($temporary) | Out-Null
$activated = $false
try {
    $newScript = Join-Path $temporary 'launch.ps1'
    $newCommand = Join-Path $temporary 'launch.cmd'
    [IO.File]::WriteAllText($newScript, $scriptBody, (New-Object Text.UTF8Encoding($true)))
    [IO.File]::WriteAllText($newCommand, $commandBody, [Text.Encoding]::ASCII)
    $receipt = [ordered]@{
        schema = 'local_npu_setup_v1'
        commit = $Commit
        development_candidate = [bool]$Candidate
        data_root = $DataRoot
        source = $source
        gui_python = $hostPython
        script_sha256 = (Get-FileHash -LiteralPath $newScript -Algorithm SHA256).Hash.ToLowerInvariant()
        command_sha256 = (Get-FileHash -LiteralPath $newCommand -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $newReceipt = Join-Path $temporary 'receipt.json'
    $receipt | ConvertTo-Json | Out-File -Encoding utf8 $newReceipt
    foreach ($pair in @(@($newScript, $stableScript), @($newCommand, $stableCommand), @($newReceipt, $activation))) {
        if (Test-Path -LiteralPath $pair[1]) {
            # Windows PowerShell 5.1 passes $null as an empty backup path to .NET.
            $backup = Join-Path $temporary ([IO.Path]::GetFileName($pair[1]) + '.previous')
            [IO.File]::Replace($pair[0], $pair[1], $backup)
        } else {
            [IO.File]::Move($pair[0], $pair[1])
        }
    }
    $activated = $true
} finally {
    if (Test-Path -LiteralPath $temporary) {
        if ($activated) {
            Remove-Item -LiteralPath $temporary -Recurse -Force
        } else {
            Write-Warning "Launcher activation did not finish. Recovery files remain at $temporary."
        }
    }
}

if (-not $NoShortcut) {
    if (-not $ShortcutDirectory) { $ShortcutDirectory = [Environment]::GetFolderPath('DesktopDirectory') }
    if ($ShortcutDirectory) {
        try {
            [IO.Directory]::CreateDirectory($ShortcutDirectory) | Out-Null
            $shortcutPath = Join-Path $ShortcutDirectory 'Radiation Edge AI.lnk'
            $shell = New-Object -ComObject WScript.Shell
            $shortcut = $shell.CreateShortcut($shortcutPath)
            if ((Test-Path -LiteralPath $shortcutPath) -and $shortcut.TargetPath -ne $stableCommand) {
                Write-Warning "An unrelated desktop shortcut was preserved: $shortcutPath"
            } else {
                $shortcut.TargetPath = $stableCommand
                $shortcut.WorkingDirectory = $ReleaseRoot
                $shortcut.Description = 'Radiation Edge AI local microscopy workspace'
                $shortcut.Save()
                Write-Output "Desktop shortcut: $shortcutPath"
            }
        } catch {
            Write-Warning "The application is ready, but the desktop shortcut could not be created: $($_.Exception.Message)"
        }
    } else {
        Write-Warning 'The desktop location is unavailable. Use the permanent launcher below.'
    }
}
if ($Candidate) { Write-Output "Development candidate launcher: $stableCommand" }
else { Write-Output "Permanent launcher: $stableCommand" }
Write-Output "Installed source: $Commit"
Write-Output 'Open the workspace to check model files, scientific runtimes and the KL720 connection.'
if ($Launch) { & $stableScript }
