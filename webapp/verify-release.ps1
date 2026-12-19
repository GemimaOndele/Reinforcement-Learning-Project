param([Parameter(Mandatory=$true)][string]$ArtifactRoot)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path $ArtifactRoot).Path
function Require-File([string]$relative) {
    $p = Join-Path $root $relative
    if (!(Test-Path -LiteralPath $p -PathType Leaf)) { throw "Missing: $relative" }
    return $p
}
$cnn = Require-File 'v2-cnn-frozen/resnet18_best.pt'
$manifest = Require-File 'v2-cnn-frozen/data_manifest.csv'
$cnnHash = (Get-FileHash $cnn -Algorithm SHA256).Hash
$manifestHash = (Get-FileHash $manifest -Algorithm SHA256).Hash
$null = Require-File 'v2-validation-freeze/frozen_selection.json'
foreach ($seed in 42,43,44) {
    $policy = Require-File "v2-policy-seed-$seed/best_reinforce_checkpoint.pt"
    $selection = Get-Content (Require-File "v2-policy-seed-$seed/validation_selection.json") -Raw | ConvertFrom-Json
    if ($selection.test_used_for_selection -isnot [bool] -or $selection.test_used_for_selection -ne $false -or $selection.classifier_sha256 -ne $cnnHash -or $selection.selected_policy_sha256 -ne (Get-FileHash $policy -Algorithm SHA256).Hash) { throw "Invalid policy provenance: $seed" }
    $r4 = Get-Content (Require-File "v2-r4-test-seed-$seed/r4_summary.json") -Raw | ConvertFrom-Json
    if ($r4.meta.policy_seed -ne $seed -or $r4.meta.split -ne 'test' -or $r4.meta.images -ne 3000 -or $r4.meta.classifier_sha256 -ne $cnnHash -or $r4.meta.manifest_sha256 -ne $manifestHash) { throw "Invalid R4 provenance: $seed" }
}
$aggregate = Get-Content (Require-File 'v2-r4-multi-seed-summary/r4_multi_seed_summary.json') -Raw | ConvertFrom-Json
$m = $aggregate.meta
if ($m.n_seeds -ne 3 -or (@($m.policy_seeds | Sort-Object) -join ',') -ne '42,43,44' -or $m.split -ne 'test' -or $m.images -ne 3000 -or $m.classifier_sha256 -ne $cnnHash -or $m.manifest_sha256 -ne $manifestHash -or $m.test_used_for_selection -isnot [bool] -or $m.test_used_for_selection -ne $false) { throw 'Invalid aggregate provenance' }
Write-Host 'Artifact presence and provenance checks passed for seeds 42, 43, 44.'
Write-Host 'Still required: successful source workflow, actual inference acceptance, report, video and ZIP inspection.'
