param(
 [Parameter(Mandatory=$true)][string]$CodeRoot,
 [Parameter(Mandatory=$true)][string]$ArtifactRoot,
 [Parameter(Mandatory=$true)][string]$Report,
 [Parameter(Mandatory=$true)][string]$Video,
 [Parameter(Mandatory=$true)][string]$OutputZip,
 [Parameter(Mandatory=$true)][long]$ScientificRunId,
 [string]$DemoEvidence
)
$ErrorActionPreference = 'Stop'
$repo = 'GemimaOndele/Reinforcement-Learning-Project'
$run = gh run view $ScientificRunId -R $repo --json conclusion,headBranch,workflowName,headSha | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $run.conclusion -ne 'success' -or $run.headBranch -ne 'integration-v2-exploration' -or $run.workflowName -ne 'SceneFocus exploration v2') { throw 'Scientific workflow not successful' }
& (Join-Path $PSScriptRoot 'verify-release.ps1') -ArtifactRoot $ArtifactRoot
foreach ($p in @($Report,$Video)) {
 if (!(Test-Path -LiteralPath $p -PathType Leaf) -or (Get-Item -LiteralPath $p).Length -eq 0) { throw "Missing or empty deliverable: $p" }
}
if ([IO.Path]::GetExtension($Report) -ne '.pdf' -or [IO.Path]::GetExtension($Video) -ne '.mp4') { throw 'Expected PDF report and MP4 video' }
$dest = [IO.Path]::GetFullPath($OutputZip)
if ([IO.Path]::GetExtension($dest) -ne '.zip' -or (Test-Path -LiteralPath $dest)) { throw 'Choose a new ZIP output path' }
$stage = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $stage | Out-Null
try {
 $dirty = git -C $CodeRoot status --porcelain --untracked-files=no
 if ($LASTEXITCODE -ne 0 -or $dirty) { throw 'Code checkout has uncommitted tracked changes' }
 $codeZip = Join-Path $stage 'code.zip'
 $sha = git -C $CodeRoot rev-parse HEAD
 if ($LASTEXITCODE -ne 0 -or !$sha) { throw 'Cannot identify code revision' }
 git -C $CodeRoot merge-base --is-ancestor $run.headSha $sha
 if ($LASTEXITCODE -ne 0) { throw 'Code checkout does not contain the scientific source revision' }
 git -C $CodeRoot archive --format=zip --output=$codeZip $sha
 if ($LASTEXITCODE -ne 0) { throw 'Git archive failed' }
 Add-Type -AssemblyName System.IO.Compression.FileSystem
 [IO.Compression.ZipFile]::ExtractToDirectory($codeZip, (Join-Path $stage 'code'))
 Remove-Item -LiteralPath $codeZip
 foreach ($signature in @(@{Path=$Report; Offset=0; Expected='%PDF-'},@{Path=$Video; Offset=4; Expected='ftyp'})) {
   $stream = [IO.File]::OpenRead((Resolve-Path -LiteralPath $signature.Path).Path)
   try {
     $stream.Position = $signature.Offset
     $bytes = [byte[]]::new($signature.Expected.Length)
     if ($stream.Read($bytes,0,$bytes.Length) -ne $bytes.Length -or [Text.Encoding]::ASCII.GetString($bytes) -ne $signature.Expected) { throw "Invalid deliverable signature: $($signature.Path)" }
   } finally { $stream.Dispose() }
 }
 Copy-Item -LiteralPath $Report -Destination (Join-Path $stage 'Rapport.pdf')
 Copy-Item -LiteralPath $Video -Destination (Join-Path $stage 'Demonstration.mp4')
 if ($DemoEvidence) {
   $evidence = Join-Path $stage 'demo-evidence'
   New-Item -ItemType Directory -Path $evidence | Out-Null
   foreach ($name in @('01-dashboard.png','02-analysis.png','03-history.png','04-science.png','demo-analysis.json','demo-live-events.json','demo-history.csv','video_provenance.json')) {
     $source = Join-Path $DemoEvidence $name
     if (!(Test-Path -LiteralPath $source -PathType Leaf) -or (Get-Item -LiteralPath $source).Length -eq 0) { throw "Missing demo evidence: $name" }
     Copy-Item -LiteralPath $source -Destination $evidence
   }
   foreach ($name in @('05-simulation.png','06-supervision.png','07-analysis-gallery.png','08-global-supervision.png','09-video-analysis.png','demo-video-observations.json','demo-simulation.json','real-video-provenance.json','mumbai-street.webm','aberffraw-beach.webm')) {
     $source = Join-Path $DemoEvidence $name
     if (Test-Path -LiteralPath $source -PathType Leaf) { Copy-Item -LiteralPath $source -Destination $evidence }
   }
   $renderedRoi = Join-Path $DemoEvidence 'demo-rendered-roi.json'
   if (Test-Path -LiteralPath $renderedRoi -PathType Leaf) { Copy-Item -LiteralPath $renderedRoi -Destination $evidence }
 }
 Set-Content -LiteralPath (Join-Path $stage 'CODE_COMMIT.txt') -Value $sha
 $run | Add-Member -NotePropertyName packagedCodeSha -NotePropertyValue $sha
 $run | Add-Member -NotePropertyName runId -NotePropertyValue $ScientificRunId
 $run | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $stage 'SCIENTIFIC_RUN.json') -Encoding UTF8
 $science = Join-Path $stage 'scientific-artifacts'
 New-Item -ItemType Directory -Path $science | Out-Null
 foreach ($name in @('v2-cnn-frozen','v2-policy-seed-42','v2-policy-seed-43','v2-policy-seed-44','v2-validation-freeze','v2-r4-test-seed-42','v2-r4-test-seed-43','v2-r4-test-seed-44','v2-r4-multi-seed-summary')) {
   $source = Join-Path $ArtifactRoot $name
   if (!(Test-Path -LiteralPath $source -PathType Container)) { throw "Missing artifact directory: $name" }
   Copy-Item -LiteralPath $source -Destination $science -Recurse
 }
 $inventory = @(Get-ChildItem -LiteralPath $stage -File -Recurse -Force | Sort-Object FullName | ForEach-Object {
   [pscustomobject]@{ path = $_.FullName.Substring($stage.Length + 1).Replace([char]92,[char]47); bytes = $_.Length; sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
 })
 ConvertTo-Json -InputObject $inventory -Depth 3 | Set-Content -LiteralPath (Join-Path $stage 'FILE_MANIFEST.json') -Encoding UTF8
 Add-Type -AssemblyName System.IO.Compression.FileSystem
 [IO.Compression.ZipFile]::CreateFromDirectory($stage, $dest, [IO.Compression.CompressionLevel]::Optimal, $false)
 $archive = [IO.Compression.ZipFile]::OpenRead($dest)
 try {
   $names = @($archive.Entries | ForEach-Object { $_.FullName.Replace([char]92,[char]47) })
   foreach ($seed in @(42,43,44)) {
     foreach ($required in @("scientific-artifacts/v2-policy-seed-$seed/best_reinforce_checkpoint.pt","scientific-artifacts/v2-policy-seed-$seed/validation_selection.json","scientific-artifacts/v2-r4-test-seed-$seed/r4_summary.json")) {
       if ($names -notcontains $required) { throw "ZIP missing $required" }
     }
   }
   foreach ($required in @('FILE_MANIFEST.json','Rapport.pdf','Demonstration.mp4','CODE_COMMIT.txt','SCIENTIFIC_RUN.json','code/README.md','code/.github/workflows/exploration-v2.yml','code/webapp/api.py','scientific-artifacts/v2-cnn-frozen/resnet18_best.pt','scientific-artifacts/v2-cnn-frozen/data_manifest.csv','scientific-artifacts/v2-validation-freeze/frozen_selection.json','scientific-artifacts/v2-r4-multi-seed-summary/r4_multi_seed_summary.json')) {
     if ($names -notcontains $required) { throw "ZIP missing $required" }
   }
 } finally { $archive.Dispose() }
 Get-FileHash -LiteralPath $dest -Algorithm SHA256
} catch {
 if (Test-Path -LiteralPath $dest -PathType Leaf) { Remove-Item -LiteralPath $dest -Force }
 throw
} finally {
 Remove-Item -LiteralPath $stage -Recurse -Force
}
