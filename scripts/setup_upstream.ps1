$ErrorActionPreference = 'Stop'
$repo = 'https://github.com/CZP-1/ACMMM-MEGC2022--Facial-Micro-Expression-Grand-Challenge.git'
$revision = 'b03fe41fad509ff1d6ae810797a2fff10457bf14'
$root = Split-Path -Parent $PSScriptRoot
$parent = Join-Path $root 'experiment_module1/third_party'
$upstream = Join-Path $parent 'MEGC2022'

function Invoke-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw 'Git command failed. See the output above.' }
}

if (-not (Test-Path -LiteralPath (Join-Path $upstream '.git'))) {
    if (Test-Path -LiteralPath $upstream) {
        throw "Upstream directory already exists. Verify its files against $revision or use a fresh checkout."
    }
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    Invoke-Git init $upstream
    Invoke-Git -C $upstream remote add origin $repo
}

$head = & git -C $upstream rev-parse --quiet --verify HEAD
if ($LASTEXITCODE -eq 0 -and $head -ne $revision) {
    throw "The current upstream checkout is $head. Use a fresh checkout of $revision."
}
if ($head -ne $revision) {
    Invoke-Git -C $upstream fetch --depth 1 origin $revision
    Invoke-Git -C $upstream checkout --detach $revision
}

foreach ($file in @('cas_util.py', 'shape_predictor_68_face_landmarks.dat')) {
    if (-not (Test-Path -LiteralPath (Join-Path $upstream $file))) { throw "Missing upstream file $file" }
}
Write-Output "Upstream ready at $upstream ($revision)"
