# qwengine native Windows toolchain: a private CUDA toolkit from NVIDIA's pip wheels (the same pinned
# versions as runtime-manifest.json), CMake and Ninja in .toolchain\, plus cuBLAS import libraries
# (the Windows wheels ship only the DLLs). Nothing is installed system-wide.
# Needs: Python 3.10+ and Visual Studio 2022 Build Tools ("Desktop development with C++").
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$tc   = Join-Path $repo '.toolchain'
$manifest = Get-Content (Join-Path $repo 'runtime-manifest.json') -Raw | ConvertFrom-Json

if (-not (Test-Path "$tc\Scripts\python.exe")) {
    if (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -m venv $tc } else { & python -m venv $tc }
}
$pkgs = @($manifest.runtime.cuda_packages) + @($manifest.runtime.build_tools)
& "$tc\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check @pkgs
if ($LASTEXITCODE -ne 0) { throw 'pip install of the CUDA toolchain failed' }

$cuda = Join-Path $tc 'Lib\site-packages\nvidia\cu13'
if (-not (Test-Path "$cuda\bin\nvcc.exe")) { throw "nvcc.exe not found under $cuda" }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio 2022 Build Tools with the C++ workload are required' }
$msvc = Get-ChildItem "$vs\VC\Tools\MSVC" | Sort-Object Name | Select-Object -Last 1
$bin  = Join-Path $msvc.FullName 'bin\Hostx64\x64'

foreach ($dll in 'cublas64_13', 'cublasLt64_13') {
    $lib = Join-Path $cuda ('lib\x64\' + ($dll -replace '64_13', '') + '.lib')
    if (Test-Path $lib) { continue }
    $names = & "$bin\dumpbin.exe" /exports "$cuda\bin\x86_64\$dll.dll" |
        ForEach-Object { if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)') { $matches[1] } }
    $def = Join-Path $cuda "lib\x64\$dll.def"
    Set-Content -Encoding ascii $def (@("LIBRARY $dll.dll", 'EXPORTS') + $names)
    & "$bin\lib.exe" /nologo /machine:x64 /def:$def /out:$lib | Out-Null
}

Set-Content -Encoding ascii (Join-Path $tc 'env.bat') @"
@echo off
call "$vs\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=$cuda"
set "CUDAToolkit_ROOT=$cuda"
set "PATH=$tc\Scripts;$cuda\bin;$cuda\bin\x86_64;$cuda\nvvm\bin;%PATH%"
"@
Write-Host "Toolchain ready in $tc. Next: scripts\windows\build.bat"
