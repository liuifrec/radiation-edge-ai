<# One-crop research workflow smoke. Preparation is entirely offline. #>
[CmdletBinding(DefaultParameterSetName='Prepare')]
param(
    [string]$DataRoot = 'D:\radiation-edge-ai-data',
    [string]$Python,
    [string]$PlusPython,
    [Parameter(Mandatory=$true)][string]$Out,
    [Parameter(Mandatory=$true,ParameterSetName='Prepare')][string]$InputManifest,
    [Parameter(Mandatory=$true,ParameterSetName='Execute')][switch]$Execute,
    [Parameter(Mandatory=$true,ParameterSetName='Execute')][string]$Receipt,
    [Parameter(Mandatory=$true,ParameterSetName='Execute')][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$Sha256
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $Python) {
    $Python=if ($env:RADEDGE_NASA_PYTHON) { $env:RADEDGE_NASA_PYTHON } else { Join-Path $DataRoot 'envs\nasa39\Scripts\python.exe' }
}
if (-not $PlusPython) {
    $PlusPython=if ($env:RADEDGE_KL720_PYTHON) { $env:RADEDGE_KL720_PYTHON } else { Join-Path $env:USERPROFILE 'venvs\kneron720\Scripts\python.exe' }
}
$before=$env:PYTHONPATH
try {
    $env:PYTHONPATH=Join-Path $repo 'src'
    $options=if ($Execute) { @('execute','--preflight-receipt',$Receipt,'--preflight-sha256',$Sha256.ToLowerInvariant()) }
             else { @('prepare','--input',$InputManifest) }
    & $Python -B (Join-Path $PSScriptRoot 'research_resnet_acquisition_smoke.py') @options --data-root $DataRoot --out $Out --plus-python $PlusPython
    if ($LASTEXITCODE -ne 0) { throw "Research smoke stopped. Inspect the receipt under $Out." }
} finally {
    $env:PYTHONPATH=$before
}
