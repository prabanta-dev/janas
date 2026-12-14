# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Maurizio Cammalleri
#
# bench-windows.ps1 - the project's benchmarks on a Windows machine
# (docs/benchmarks/method.md): Janas-LLM against llama.cpp's official
# Windows builds (CPU, Vulkan, CUDA), the same weights and the same tokens,
# every file checked against its SHA-256. Run it from the folder of an
# unpacked Janas package for Windows (janas-perf.exe, bench_run.exe,
# janas-get.exe beside it):
#
#   powershell -ExecutionPolicy Bypass -File bench-windows.ps1
#   powershell -ExecutionPolicy Bypass -File bench-windows.ps1 -Models qwen3-4b
#
# Everything goes under -Work (default .\bench): llama.cpp's programs,
# the models, wikitext-2, and one folder of results per model. At the end
# bench-results-<computer>.zip holds the results (JSON lines and logs, no
# models): that is the file to send back. It asks nothing and installs
# nothing; a model already downloaded and checked is not downloaded again.
param(
    [string[]]$Models = @("qwen3-4b", "qwen3.5-9b", "gemma-4-12b",
                          "qwen3.6-35b-a3b", "qwen3-next-80b-a3b"),
    [string]$Work = ".\bench",
    [string]$LlamaTag = "b12939",
    [string]$Cuda = "12.4",
    [string]$Depths = "512,4096,16384",
    [int]$Rounds = 3
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue" # Invoke-WebRequest is far faster without its bar
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
foreach ($p in "janas-perf.exe", "bench_run.exe", "janas-get.exe") {
    if (-not (Test-Path (Join-Path $here $p))) { throw "$p is not beside this script: unpack the Janas package for Windows first" }
}
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$Work = (Resolve-Path $Work).Path
function Say($m) { Write-Host ("== {0} {1}" -f (Get-Date -Format HH:mm:ss), $m) }

# the models: their GGUF (repository, file, SHA-256: MODELS.md, the source of
# each JNS) and the JNS janas-get downloads converted from prabanta-dev
$catalog = @{
    "qwen3-4b"           = @("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5", "qwen3-4b-q4km.jns", "Qwen3-4B");
    "qwen3.5-9b"         = @("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8", "qwen3.5-9b-q4km.jns", "Qwen3.5-9B");
    "gemma-4-12b"        = @("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf", "0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42", "gemma-4-12b-it-q4km.jns", "Gemma-4-12B");
    "qwen3.6-35b-a3b"    = @("bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf", "b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772", "qwen3.6-35b-a3b-q4km.jns", "Qwen3.6-35B-A3B");
    "qwen3-next-80b-a3b" = @("Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF", "Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf", "d103b2733ec1012a52d01edda66b7e5c24ae50508c9f99f5297ea459ef3c061a", "qwen3-next-80b-a3b-q4km.jns", "Qwen3-Next-80B-A3B")
}
foreach ($m in $Models) { if (-not $catalog.ContainsKey($m)) { throw "unknown model $m (known: $($catalog.Keys -join ', '))" } }

function Get-Checked($url, $path, $sha) {
    if ((Test-Path $path) -and $sha -and ((Get-FileHash -Algorithm SHA256 $path).Hash.ToLower() -eq $sha)) { return }
    Say "downloading $url"
    $part = "$path.part"
    Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    if ($sha) {
        $got = (Get-FileHash -Algorithm SHA256 $part).Hash.ToLower()
        if ($got -ne $sha) { Remove-Item $part; throw "$path : SHA-256 $got, expected $sha" }
    }
    Move-Item -Force $part $path
}

# llama.cpp's official builds for Windows, one folder per backend
$llama = Join-Path $Work "llama"
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag"
$backends = [ordered]@{
    "cpu"    = @("llama-$LlamaTag-bin-win-cpu-x64.zip");
    "vulkan" = @("llama-$LlamaTag-bin-win-vulkan-x64.zip");
    "cuda"   = @("llama-$LlamaTag-bin-win-cuda-$Cuda-x64.zip", "cudart-llama-bin-win-cuda-$Cuda-x64.zip")
}
$llamaArgs = @()
foreach ($b in $backends.Keys) {
    $dir = Join-Path $llama $b
    if (-not (Test-Path (Join-Path $dir "llama-server.exe"))) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        foreach ($z in $backends[$b]) {
            $zp = Join-Path $llama $z
            Get-Checked "$base/$z" $zp $null
            Expand-Archive -Force $zp $dir
        }
    }
    # the programs may sit in a subfolder of the archive
    $srv = Get-ChildItem -Recurse -Filter llama-server.exe $dir | Select-Object -First 1
    if ($srv) { $llamaArgs += @("--llama", "$b=$($srv.DirectoryName)") }
}
# CUDA needs an NVIDIA card: left out where its server cannot start
$nv = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match "NVIDIA" }
if (-not $nv) { $llamaArgs = $llamaArgs | Where-Object { $_ -notmatch "^cuda=" } }

# wikitext-2's test text: the document of the prompts, and the perplexity's
$wt = Join-Path $Work "wikitext-2-raw"
$wtest = Join-Path $wt "wiki.test.raw"
if (-not (Test-Path $wtest)) {
    $zp = Join-Path $Work "wikitext-2-raw-v1.zip"
    Get-Checked "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip" $zp $null
    Expand-Archive -Force $zp $Work
}

$mdir = Join-Path $Work "models"
New-Item -ItemType Directory -Force -Path $mdir | Out-Null
$results = Join-Path $Work "results"
New-Item -ItemType Directory -Force -Path $results | Out-Null
foreach ($m in $Models) {
    $c = $catalog[$m]
    $gguf = Join-Path $mdir $c[1]
    $jns = Join-Path $mdir $c[3]
    Get-Checked "https://huggingface.co/$($c[0])/resolve/main/$($c[1])" $gguf $c[2]
    if (-not (Test-Path $jns)) {
        Say "janas-get $m"
        & (Join-Path $here "janas-get.exe") $m --dir $mdir
        if ($LASTEXITCODE -ne 0) { throw "janas-get $m failed" }
    }
    Say "benchmark of $($c[4])"
    & (Join-Path $here "bench_run.exe") --name $c[4] --jns $jns --gguf $gguf `
        --text $wtest --ppl-text $wtest @llamaArgs --depths $Depths --gen 256 `
        --rounds $Rounds --series "cpu,gpu,auto" --out (Join-Path $results $c[4]) 2>&1 |
        Tee-Object -FilePath (Join-Path $results "$($c[4]).log")
}

# the results alone, no models: the file to send back
$zip = Join-Path $Work ("bench-results-{0}.zip" -f $env:COMPUTERNAME)
Compress-Archive -Force -Path (Join-Path $results "*") -DestinationPath $zip
Say "done: $zip"
