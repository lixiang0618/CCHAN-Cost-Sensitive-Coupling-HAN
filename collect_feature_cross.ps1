param([switch]$HistoryOnly, [switch]$Publish)

$ErrorActionPreference = 'Stop'
if ($HistoryOnly -and $Publish) { throw 'Publication needs the completed feature-cross archive.' }
$workspace = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $workspace '.cchan-private-backups'
New-Item -ItemType Directory -Path $destination -Force | Out-Null
$env:SSH_ASKPASS = 'F:\kaggle\NameTheLLM\NameTheLLM\artifacts\nscc-access\NsccAskPass.exe'
$env:SSH_ASKPASS_REQUIRE = 'force'
$env:DISPLAY = 'nscc-local'
$remote = 'xiang014@aspire2antu.nscc.sg:/home/users/ntu/xiang014/cchan-private/'
$names = @('adaptive-results')
if (-not $HistoryOnly) { $names += 'feature-cross-results' }
$sources = @(foreach ($name in $names) {
    "$remote$name.tar.gz"
    "$remote$name.tar.gz.sha256"
})
& scp -o PreferredAuthentications=password -o NumberOfPasswordPrompts=1 @sources $destination
if ($LASTEXITCODE -ne 0) { throw 'SCP failed or an archive is not yet ready. Check the archive jobs.' }
foreach ($name in $names) {
    $archive = Join-Path $destination "$name.tar.gz"
    $checksum = Join-Path $destination "$name.tar.gz.sha256"
    $expected = ((Get-Content -LiteralPath $checksum -TotalCount 1) -split '\s+')[0]
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash
    if ($expected -ne $actual) { throw "SHA-256 does not match: $archive" }
    & tar.exe -xf $archive -C $destination
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $archive" }
    Write-Output "Verified and extracted $archive"
}
if ($HistoryOnly) { return }
$reportPath = Join-Path $destination 'feature-cross-results/README-feature-cross.md'
if (-not $Publish) { Write-Output $reportPath; return }

# Use a code-only clone. Private artifacts never enter its Git index.
$clone = Join-Path $workspace '.cchan-feature-cross-publish'
if (-not (Test-Path -LiteralPath (Join-Path $clone '.git'))) {
    & git clone --branch main https://github.com/lixiang0618/CCHAN-Cost-Sensitive-Coupling-HAN.git $clone
    if ($LASTEXITCODE -ne 0) { throw 'Git clone failed.' }
} else {
    & git -C $clone pull --ff-only origin main
    if ($LASTEXITCODE -ne 0) { throw 'Git pull failed.' }
}
$readme = Join-Path $clone 'README.md'
$before = [IO.File]::ReadAllText($readme)
$report = [IO.File]::ReadAllText($reportPath).Trim()
$start = '<!-- FEATURE_CROSS_RESULTS_BEGIN -->'
$end = '<!-- FEATURE_CROSS_RESULTS_END -->'
$lo = $before.IndexOf($start)
$hi = $before.IndexOf($end)
if ($lo -lt 0 -or $hi -le $lo) { throw 'README feature-cross markers are missing.' }
$newline = [Environment]::NewLine
$after = $before.Substring(0, $lo) + $start + $newline + $report + $newline + $before.Substring($hi)
if ($after -eq $before) { return }
[IO.File]::WriteAllText($readme, $after, [Text.UTF8Encoding]::new($false))
& git -C $clone add -- README.md
if ($LASTEXITCODE -ne 0) { throw 'Git add failed.' }
& git -C $clone commit -m 'Report NSCC feature-cross results' -- README.md
if ($LASTEXITCODE -ne 0) { throw 'Git commit failed.' }
& git -C $clone push origin main
if ($LASTEXITCODE -ne 0) { throw 'Git push failed. The aggregate README commit is retained in the code-only clone.' }
