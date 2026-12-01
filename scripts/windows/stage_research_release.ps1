<# Stage an identified local Git revision into a fresh read-only-source release directory. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[0-9a-f]{40}$')][string]$Commit,
    [Parameter(Mandatory = $true)][string]$ReleaseRoot
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$resolved = [IO.Path]::GetFullPath($ReleaseRoot)
if ($resolved -eq $repo -or $resolved.StartsWith($repo + '\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a release directory outside the source checkout.'
}
$identity = & git -C $repo -c "safe.directory=$($repo.Replace('\','/'))" rev-parse --verify "$Commit^{commit}"
if ($LASTEXITCODE -or $identity -ne $Commit) { throw 'The exact commit is unavailable in the local repository.' }
[IO.Directory]::CreateDirectory($resolved) | Out-Null
$destination = Join-Path $resolved $Commit
if (Test-Path -LiteralPath $destination) { throw 'This release already exists. Inspect its recorded source identity.' }
$staging = Join-Path $resolved ('.staging-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($staging) | Out-Null
$archive = Join-Path $staging 'source.zip'
$releaseFiles = @('src', 'scripts', 'docs', 'pyproject.toml', 'README.md', 'LICENSE')
# Earlier releases predate the citation and public manuscript evidence index.
$extraFiles = & git -C $repo -c "safe.directory=$($repo.Replace('\','/'))" ls-tree -r --name-only $Commit -- CITATION.cff manuscript/EVIDENCE_INDEX.md manuscript/OUTLINE.md
if ($LASTEXITCODE) { throw 'Could not inspect release metadata.' }
$releaseFiles += @($extraFiles | Where-Object { $_ })
& git -C $repo -c "safe.directory=$($repo.Replace('\','/'))" archive --format=zip "--output=$archive" $Commit -- @releaseFiles
if ($LASTEXITCODE) { throw "Local source archive failed. Inspect $staging" }
Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $staging 'source')
$launcher = 'source\scripts\windows\start_radedge_desktop.ps1'
if (-not (Test-Path -LiteralPath (Join-Path $staging $launcher) -PathType Leaf)) { throw 'Release lacks the research launcher.' }
$receipt = [ordered]@{schema='local_research_source_release_v1'; commit=$Commit;
    source_zip_sha256=(Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    launcher=$launcher; runtime='Uses configured locally installed Python environments and external assets'}
$receipt | ConvertTo-Json | Out-File -Encoding utf8 (Join-Path $staging 'release.json')
[IO.Directory]::Move($staging,$destination)
Write-Output "Release $Commit staged at $destination"
Write-Output "Launch: & '$destination\$launcher' -DataRoot 'D:\radiation-edge-ai-data'"
