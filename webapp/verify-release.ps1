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
$freeze = Get-Content (Require-File 'v2-validation-freeze/frozen_selection.json') -Raw | ConvertFrom-Json
if ($freeze.scope -ne 'validation-only-freeze' -or $freeze.n_seeds -ne 3 -or (@($freeze.seeds | Sort-Object) -join ',') -ne '42,43,44' -or $freeze.cnn_sha256 -ne $cnnHash -or $freeze.manifest_sha256 -ne $manifestHash -or $freeze.test_used_for_selection -isnot [bool] -or $freeze.test_used_for_selection -ne $false -or $freeze.selected_seed -notin @(42,43,44)) { throw 'Invalid validation freeze' }
$reports = @()
foreach ($seed in 42,43,44) {
    $policy = Require-File "v2-policy-seed-$seed/best_reinforce_checkpoint.pt"
    $selection = Get-Content (Require-File "v2-policy-seed-$seed/validation_selection.json") -Raw | ConvertFrom-Json
    if ($selection.test_used_for_selection -isnot [bool] -or $selection.test_used_for_selection -ne $false -or $selection.classifier_sha256 -ne $cnnHash -or $selection.selected_policy_sha256 -ne (Get-FileHash $policy -Algorithm SHA256).Hash) { throw "Invalid policy provenance: $seed" }
    if ($selection.seed -ne $seed -or $selection.episodes -ne 5000 -or $selection.exploration_v2 -ne $true -or $selection.manifest_sha256 -ne $manifestHash) { throw "Invalid training metadata: $seed" }
    if ($seed -eq $freeze.selected_seed -and $freeze.selected_policy_sha256 -ne (Get-FileHash $policy -Algorithm SHA256).Hash) { throw 'Frozen policy hash mismatch' }
    if ($null -eq $selection.selection_indices -or @($selection.selection_indices).Count -eq 0 -or $null -eq $selection.full_validation.macro_f1 -or $null -eq $selection.full_validation.accuracy -or $null -eq $selection.full_validation.mean_steps) { throw "Missing validation evidence: $seed" }
    $reports += $selection
    $r4 = Get-Content (Require-File "v2-r4-test-seed-$seed/r4_summary.json") -Raw | ConvertFrom-Json
    if ($r4.meta.policy_seed -ne $seed -or $r4.meta.split -ne 'test' -or $r4.meta.images -ne 3000 -or $r4.meta.classifier_sha256 -ne $cnnHash -or $r4.meta.manifest_sha256 -ne $manifestHash -or $r4.meta.policy_sha256 -ne (Get-FileHash $policy -Algorithm SHA256).Hash) { throw "Invalid R4 provenance: $seed" }
}
$expected = $reports | Sort-Object -Property @{Expression={$_.full_validation.macro_f1};Descending=$true}, @{Expression={$_.full_validation.accuracy};Descending=$true}, @{Expression={$_.full_validation.mean_steps};Descending=$false}, @{Expression={$_.seed};Descending=$false} | Select-Object -First 1
if ($expected.seed -ne $freeze.selected_seed) { throw 'Frozen seed does not match validation ranking' }
$indices = @($reports[0].selection_indices) -join ','
foreach ($report in $reports) {
    if ((@($report.selection_indices) -join ',') -ne $indices) { throw 'Validation selection indices differ across seeds' }
}
$aggregate = Get-Content (Require-File 'v2-r4-multi-seed-summary/r4_multi_seed_summary.json') -Raw | ConvertFrom-Json
$m = $aggregate
if ($m.n_seeds -ne 3 -or (@($m.policy_seeds | Sort-Object) -join ',') -ne '42,43,44' -or $m.split -ne 'test' -or $m.images -ne 3000 -or $m.classifier_sha256 -ne $cnnHash -or $m.manifest_sha256 -ne $manifestHash -or $m.test_used_for_selection -isnot [bool] -or $m.test_used_for_selection -ne $false) { throw 'Invalid aggregate provenance' }
Write-Host 'Artifact presence and provenance checks passed for seeds 42, 43, 44.'
Write-Host 'Still required: successful source workflow, actual inference acceptance, report, video and ZIP inspection.'
