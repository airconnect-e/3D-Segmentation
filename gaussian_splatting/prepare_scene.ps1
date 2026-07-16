<# Extract a COLMAP scene archive and report the valid gsplat scene directory. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [Parameter(Mandatory = $true)][string]$Destination,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$Archive = (Resolve-Path $Archive).Path

if ((Test-Path $Destination) -and -not $Force) {
    $existing = Get-ChildItem -Path $Destination -Recurse -Directory | Where-Object {
        (Test-Path (Join-Path $_.FullName "images")) -and (Test-Path (Join-Path $_.FullName "sparse"))
    }
    if ($existing) {
        Write-Host "A COLMAP scene already exists:" -ForegroundColor Yellow
        $existing | ForEach-Object { Write-Host $_.FullName }
        exit 0
    }
}

New-Item -ItemType Directory -Force $Destination | Out-Null
Expand-Archive -LiteralPath $Archive -DestinationPath $Destination -Force:$Force

$scenes = Get-ChildItem -Path $Destination -Recurse -Directory | Where-Object {
    (Test-Path (Join-Path $_.FullName "images")) -and (Test-Path (Join-Path $_.FullName "sparse\0"))
}
if ($scenes.Count -ne 1) {
    throw "Expected exactly one directory with images/ and sparse/0/ below '$Destination'; found $($scenes.Count)."
}

Write-Host "Scene ready: $($scenes[0].FullName)" -ForegroundColor Green
