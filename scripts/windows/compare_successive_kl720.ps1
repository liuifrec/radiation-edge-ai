<#
.SYNOPSIS
Verify the archived matched measurement tools on the campaign workstation.
-Execute starts a fresh, sequential 40-submission comparison and verifies all results.
#>
[CmdletBinding()]
param([switch]$Execute)

$ErrorActionPreference = 'Stop'
$Checkout = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Data = 'D:\radiation-edge-ai-data'
$Evidence = Join-Path $Data 'scratch\kl720_successive_20261215'
$Python = Join-Path $Data 'envs\research-workspace\Scripts\python.exe'
$Protocol = Join-Path $Evidence 'matched01\protocol.json'
$Expected = 'cbb223cc2f2dc5d83b28b19c4d029d76566038ee4d4f4b1da30fdf445a4147a1'
if ((Get-FileHash -LiteralPath $Protocol).Hash -ne $Expected) {
    throw 'The archived measurement protocol changed.'
}
$Plan = Get-Content -LiteralPath $Protocol -Raw -Encoding UTF8 | ConvertFrom-Json
$Checks = @{
    'summarize.py' = '3b04c381562163be18bfe1780e09337576037cdab738f48c085be064faca1136'
    'panel\manifest.json' = $Plan.panel
    'baseline.zip' = $Plan.archive
}
foreach ($Tool in $Plan.tools.PSObject.Properties) {
    $Checks[$Tool.Name] = $Tool.Value
}
foreach ($File in $Checks.Keys) {
    if ((Get-FileHash -LiteralPath (Join-Path $Evidence $File)).Hash -ne $Checks[$File]) {
        throw "Changed local evidence file $File"
    }
}
foreach ($File in $Plan.source.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath (Join-Path $Checkout $File.Name)).Hash -ne $File.Value) {
        throw "The measured application source changed in $($File.Name)"
    }
}
Write-Output "Verified measurement package for $($Plan.candidate)"
if (-not $Execute) {
    Write-Output 'Offline check complete. Use -Execute on an idle workstation with exclusive KL720 access.'
    return
}
$Destination = Join-Path $Evidence ("replay-" + [guid]::NewGuid().ToString('N'))
Push-Location -LiteralPath $Checkout
try {
    $env:PYTHONPATH = Join-Path $Checkout 'src'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8:backslashreplace'
    $env:NO_ALBUMENTATIONS_UPDATE = '1'
    & $Python -B -u (Join-Path $Evidence 'match.py') --output $Destination --execute
    if ($LASTEXITCODE) { throw "Physical comparison stopped. Preserve $Destination" }
    & $Python -B -u (Join-Path $Evidence 'summarize.py') $Destination
    if ($LASTEXITCODE) { throw "Evidence audit failed. Preserve $Destination" }
    Write-Output $Destination
}
finally {
    Pop-Location
}
