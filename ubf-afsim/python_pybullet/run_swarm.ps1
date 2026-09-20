param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot ('..\runs\swarm_search_' + (Get-Date -Format 'yyyyMMdd_HHmmss')))
)
$ErrorActionPreference = 'Stop'
& python -X utf8 (Join-Path $PSScriptRoot 'swarm.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Swarm simulation failed.' }
& python -X utf8 (Join-Path $PSScriptRoot 'compare_swarm.py') $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Swarm verification or figures failed.' }
Write-Host "Results: $OutputDirectory"
