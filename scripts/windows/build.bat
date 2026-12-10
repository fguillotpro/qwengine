@echo off
rem Native Windows build of qwengine (run scripts\windows\setup-toolchain.ps1 once first).
rem Output: build\apps\*.exe plus the CUDA runtime DLLs copied next to them.
rem Optional: pass CUDA arch as arg (e.g. build.bat 86, 89, 120a) or set QWENGINE_CUDA_ARCH.
setlocal
set "REPO=%~dp0..\.."
if not exist "%REPO%\.toolchain\env.bat" (
  echo Run: powershell -ExecutionPolicy Bypass -File scripts\windows\setup-toolchain.ps1
  exit /b 1
)
call "%REPO%\.toolchain\env.bat"
if not "%~1"=="" set "QWENGINE_CUDA_ARCH=%~1"
if not defined QWENGINE_CUDA_ARCH (
  for /f "usebackq tokens=1,2 delims=. " %%A in (`nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2^>nul`) do (
    if not "%%A"=="" (
      if "%%A.%%B"=="12.0" (
        set "QWENGINE_CUDA_ARCH=120a"
      ) else if "%%A.%%B"=="10.0" (
        set "QWENGINE_CUDA_ARCH=100a"
      ) else if "%%A.%%B"=="9.0" (
        set "QWENGINE_CUDA_ARCH=90a"
      ) else (
        set "QWENGINE_CUDA_ARCH=%%A%%B"
      )
      goto :arch_done
    )
  )
)
:arch_done
if not defined QWENGINE_CUDA_ARCH set "QWENGINE_CUDA_ARCH=120a"
echo Building qwengine for CUDA architecture %QWENGINE_CUDA_ARCH%...
cd /d "%REPO%"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=%QWENGINE_CUDA_ARCH% -DCUDAToolkit_ROOT="%CUDA_PATH%" || exit /b 1
cmake --build build -j || exit /b 1
for %%D in (cublas64_13.dll cublasLt64_13.dll cudart64_13.dll) do copy /y "%CUDA_PATH%\bin\x86_64\%%D" build\apps\ >nul
echo Built: %REPO%\build\apps\qwengine-serve.exe
