<# Native Windows setup contracts. The fixture desktop only reports arguments; no USB is opened. #>
[CmdletBinding()]
param([Parameter(Mandatory = $true)][string]$Python)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$root = Join-Path ([IO.Path]::GetTempPath()) ('radedge setup ' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($root) | Out-Null

function Assert-True([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw "FAILED: $Message" }
    Write-Output "PASS: $Message"
}
function Must-Fail([scriptblock]$Action, [string]$Expected) {
    $message = $null
    try { & $Action | Out-Null } catch { $message = $_.Exception.Message }
    Assert-True ($message -and $message -like "*$Expected*") "Refuses $Expected"
}
function Git-Checked([string[]]$Arguments) {
    & git -C $fixture @Arguments | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Fixture Git command failed: $Arguments" }
}
try {
    foreach ($name in @('install_research_workspace.ps1', 'stage_research_release.ps1',
                       'start_radedge_desktop.ps1', 'setup_local_npu.ps1')) {
        $tokens = $null
        $errors = $null
        [Management.Automation.Language.Parser]::ParseFile(
            (Join-Path $repo "scripts\windows\$name"), [ref]$tokens, [ref]$errors) | Out-Null
        Assert-True ($errors.Count -eq 0) "$name parses in Windows PowerShell"
    }
    $fixture = Join-Path $root "source checkout's path"
    [IO.Directory]::CreateDirectory($fixture) | Out-Null
    foreach ($name in @('src', 'scripts', 'docs', 'pyproject.toml', 'README.md', 'LICENSE')) {
        Copy-Item -LiteralPath (Join-Path $repo $name) -Destination $fixture -Recurse
    }
    @(Get-ChildItem -LiteralPath $fixture -Recurse -Directory -Filter '__pycache__') |
        Remove-Item -Recurse -Force
    $desktop = @'
import json, os, sys
from pathlib import Path
print(json.dumps({"argv": sys.argv[1:], "python": sys.executable,
                 "source": str(Path(__file__).resolve().parents[2]),
                 "repo_env": os.environ.get("RADEDGE_REPO_ROOT"),
                 "no_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE")}))
'@
    [IO.File]::WriteAllText((Join-Path $fixture 'src\radiation_edge_ai\desktop.py'), $desktop)
    Git-Checked -Arguments @('init', '--quiet')
    Git-Checked -Arguments @('config', 'user.name', 'Setup contract test')
    Git-Checked -Arguments @('config', 'user.email', 'setup-test@example.invalid')
    Git-Checked -Arguments @('config', 'core.autocrlf', 'false')
    Git-Checked -Arguments @('add', '.')
    Git-Checked -Arguments @('commit', '--quiet', '-m', 'Fixture application')
    $firstCommit = (& git -C $fixture rev-parse HEAD).Trim()
    $setup = Join-Path $fixture 'scripts\windows\setup_local_npu.ps1'
    $data = Join-Path $root "microscopy data's folder"
    $releases = Join-Path $root "installed app's releases"
    $shortcutDirectory = Join-Path $root 'test desktop'
    $gui = Join-Path $data 'envs\research-workspace'
    & $Python -m venv --system-site-packages $gui
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated test GUI environment.' }
    [IO.File]::WriteAllText((Join-Path $gui 'radedge-workspace.txt'), 'Radiation Edge AI research workspace')
    $guiPython = Join-Path $gui 'Scripts\python.exe'
    # Nested venvs inherit base Python's site packages, which can differ from the caller's.
    # Establish the healthy fixture before measuring whether setup reuses it.
    & $guiPython -m pip install 'numpy>=1.23' 'Pillow>=9'
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the temporary GUI test dependencies.' }
    $packagesBefore = @(& $guiPython -m pip freeze)
    foreach ($name in @('nasa39', 'plus')) {
        [IO.Directory]::CreateDirectory((Join-Path $data "envs\$name")) | Out-Null
        [IO.File]::WriteAllText((Join-Path $data "envs\$name\keep.txt"), 'scientific runtime untouched')
    }

    & $setup -DataRoot $data -ReleaseRoot $releases -Python $Python -ShortcutDirectory $shortcutDirectory
    $activePath = Join-Path $releases 'active-workspace.json'
    $active = Get-Content -LiteralPath $activePath -Raw | ConvertFrom-Json
    Assert-True ($active.commit -eq $firstCommit) 'Default setup pins committed HEAD'
    Assert-True (Test-Path -LiteralPath (Join-Path $shortcutDirectory 'Radiation Edge AI.lnk')) 'Creates a user shortcut'
    $stable = Join-Path $releases 'Start Radiation Edge AI.ps1'
    $launched = (& $stable -Discover) | ConvertFrom-Json
    $expectedSource = Join-Path (Join-Path $releases $firstCommit) 'source'
    Assert-True ($launched.source -eq $expectedSource -and $launched.repo_env -eq $expectedSource) 'Launches staged source outside checkout'
    Assert-True ($launched.argv[0] -eq '--data-root' -and $launched.argv[1] -eq $data) 'Preserves data paths containing spaces and apostrophes'
    Assert-True ($launched.argv -contains '--discover') 'Forwards explicit discovery without opening the GUI'
    Assert-True ($launched.python -eq $guiPython -and $launched.no_bytecode -eq '1') 'Uses isolated GUI Python without writing source bytecode'

    $archivePath = Join-Path (Join-Path $releases $firstCommit) 'source.zip'
    $archiveSha = (Get-FileHash -LiteralPath $archivePath).Hash
    & $setup -DataRoot $data -ReleaseRoot $releases -NoShortcut
    Assert-True ((Get-FileHash -LiteralPath $archivePath).Hash -eq $archiveSha) 'Repeated setup reuses the identified release'
    $packagesAfter = @(& $guiPython -m pip freeze)
    Assert-True (($packagesBefore -join '|') -eq ($packagesAfter -join '|')) 'Healthy GUI reuse changes no installed package'
    foreach ($name in @('nasa39', 'plus')) {
        Assert-True ((Get-Content -LiteralPath (Join-Path $data "envs\$name\keep.txt") -Raw) -eq 'scientific runtime untouched') "Preserves $name environment"
    }

    $activeBytes = [IO.File]::ReadAllBytes($activePath)
    $readme = Join-Path $expectedSource 'README.md'
    $originalReadme = [IO.File]::ReadAllBytes($readme)
    [IO.File]::AppendAllText($readme, 'modified')
    Must-Fail { & $setup -DataRoot $data -ReleaseRoot $releases -NoShortcut } 'Staged source was modified'
    Assert-True ((Get-Content -LiteralPath $activePath -Raw) -eq [Text.Encoding]::UTF8.GetString($activeBytes).TrimStart([char]0xFEFF)) 'Failed validation leaves active release unchanged'
    [IO.File]::WriteAllBytes($readme, $originalReadme)

    $stableBytes = [IO.File]::ReadAllBytes($stable)
    [IO.File]::AppendAllText($stable, '# custom change')
    Must-Fail { & $setup -DataRoot $data -ReleaseRoot $releases -NoShortcut } 'permanent launcher was modified'
    [IO.File]::WriteAllBytes($stable, $stableBytes)

    $unmanaged = Join-Path $root 'unmanaged data'
    [IO.Directory]::CreateDirectory((Join-Path $unmanaged 'envs\research-workspace')) | Out-Null
    Must-Fail { & $setup -DataRoot $unmanaged -ReleaseRoot $releases -NoShortcut } 'unmanaged environment'
    Assert-True ((Get-Content -LiteralPath $activePath -Raw) -eq [Text.Encoding]::UTF8.GetString($activeBytes).TrimStart([char]0xFEFF)) 'Unmanaged runtime refusal preserves the working launcher'
    $fresh = Join-Path $root 'fresh data'
    Must-Fail { & $setup -DataRoot $fresh -ReleaseRoot $releases -Python (Join-Path $root 'absent python.exe') -NoShortcut } 'Python 3.9 or newer with Tk was not found'

    [IO.File]::AppendAllText((Join-Path $fixture 'README.md'), 'Next reviewed revision')
    Git-Checked -Arguments @('add', 'README.md')
    Git-Checked -Arguments @('commit', '--quiet', '-m', 'Next fixture revision')
    $secondCommit = (& git -C $fixture rev-parse HEAD).Trim()
    & $setup -DataRoot $data -ReleaseRoot $releases -NoShortcut
    $active = Get-Content -LiteralPath $activePath -Raw | ConvertFrom-Json
    Assert-True ($active.commit -eq $secondCommit) 'Updating activates the selected committed revision'
    Assert-True (Test-Path -LiteralPath $archivePath) 'Updating preserves the earlier source release'
    $launched = (& $stable) | ConvertFrom-Json
    Assert-True ($launched.source -eq (Join-Path (Join-Path $releases $secondCommit) 'source')) 'Permanent launcher follows the successfully installed revision'
    Write-Output 'All Windows local NPU setup contracts passed. No models or USB device were used.'
} finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
