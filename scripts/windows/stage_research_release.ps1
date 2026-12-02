<# Stage an exact committed revision. Reuse an existing release only after checking its source. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[0-9a-f]{40}$')][string]$Commit,
    [Parameter(Mandatory = $true)][string]$ReleaseRoot
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$resolved = [IO.Path]::GetFullPath($ReleaseRoot)
if ($resolved -eq $repo -or $resolved.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a release directory outside the source checkout.'
}
$gitOptions = @('-C', $repo, '-c', "safe.directory=$($repo.Replace('\','/'))")
$identity = & git @gitOptions rev-parse --verify "$Commit^{commit}"
if ($LASTEXITCODE -ne 0 -or $identity -ne $Commit) {
    throw 'The exact commit is unavailable locally. Fetch the reviewed revision, then rerun setup.'
}

function Test-ExtractedSource([string]$Archive, [string]$Source) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($Archive)
    try {
        foreach ($entry in $zip.Entries) {
            if ($entry.FullName.EndsWith('/')) { continue }
            $path = Join-Path $Source $entry.FullName.Replace('/', [IO.Path]::DirectorySeparatorChar)
            if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                throw "Staged source is incomplete: $($entry.FullName). Keep this release and use a new release root."
            }
            $stream = $entry.Open()
            $hasher = [Security.Cryptography.SHA256]::Create()
            try {
                $expected = [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
            } finally {
                $hasher.Dispose()
                $stream.Dispose()
            }
            if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
                throw "Staged source was modified: $($entry.FullName). Keep this release and use a new release root."
            }
        }
    } finally {
        $zip.Dispose()
    }
}

[IO.Directory]::CreateDirectory($resolved) | Out-Null
$destination = Join-Path $resolved $Commit
$staging = Join-Path $resolved ('.staging-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($staging) | Out-Null
try {
    $archive = Join-Path $staging 'source.zip'
    $releaseFiles = @('src', 'scripts', 'docs', 'pyproject.toml', 'README.md', 'LICENSE')
    $extraFiles = & git @gitOptions ls-tree -r --name-only $Commit -- CITATION.cff manuscript/EVIDENCE_INDEX.md manuscript/OUTLINE.md
    if ($LASTEXITCODE -ne 0) { throw 'Could not inspect release metadata.' }
    $releaseFiles += @($extraFiles | Where-Object { $_ })
    & git @gitOptions archive --format=zip "--output=$archive" $Commit -- @releaseFiles
    if ($LASTEXITCODE -ne 0) { throw 'Local source archive failed.' }
    $archiveSha = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    $launcher = 'source\scripts\windows\start_radedge_desktop.ps1'
    if (Test-Path -LiteralPath $destination) {
        $receiptPath = Join-Path $destination 'release.json'
        $existingArchive = Join-Path $destination 'source.zip'
        if (-not (Test-Path -LiteralPath $receiptPath -PathType Leaf) -or
            -not (Test-Path -LiteralPath $existingArchive -PathType Leaf)) {
            throw 'An incomplete or unmanaged release already exists. Keep it and choose a new release root.'
        }
        $receipt = Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
        $actualSha = (Get-FileHash -LiteralPath $existingArchive -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($receipt.schema -ne 'local_research_source_release_v1' -or
            $receipt.commit -ne $Commit -or $receipt.source_zip_sha256 -ne $archiveSha -or
            $actualSha -ne $archiveSha -or $receipt.launcher -ne $launcher) {
            throw 'Existing release identity differs from the committed source. Keep it and choose a new release root.'
        }
        Test-ExtractedSource $archive (Join-Path $destination 'source')
        Write-Output "Verified existing release $Commit at $destination"
    } else {
        Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $staging 'source')
        if (-not (Test-Path -LiteralPath (Join-Path $staging $launcher) -PathType Leaf)) {
            throw 'The selected revision lacks the research launcher.'
        }
        Test-ExtractedSource $archive (Join-Path $staging 'source')
        $receipt = [ordered]@{
            schema = 'local_research_source_release_v1'
            commit = $Commit
            source_zip_sha256 = $archiveSha
            launcher = $launcher
            runtime = 'Uses configured locally installed Python environments and external assets'
        }
        $receipt | ConvertTo-Json | Out-File -Encoding utf8 (Join-Path $staging 'release.json')
        [IO.Directory]::Move($staging, $destination)
        Write-Output "Release $Commit staged at $destination"
    }
    Write-Output "Launch: & '$destination\$launcher' -DataRoot 'D:\radiation-edge-ai-data'"
} finally {
    if (Test-Path -LiteralPath $staging) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
}
