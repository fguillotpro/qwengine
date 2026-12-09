@echo off
rem Native Windows build of qwengine (run scripts\windows\setup-toolchain.ps1 once first).
rem Output: build\apps\*.exe plus the CUDA runtime DLLs copied next to them.
setlocal
set "REPO=%~dp0..\.."
if not exist "%REPO%\.toolchain\env.bat" (
  echo Run: powershell -ExecutionPolicy Bypass -File scripts\windows\setup-toolchain.ps1
  exit /b 1
)
call "%REPO%\.toolchain\env.bat"
cd /d "%REPO%"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=120a -DCUDAToolkit_ROOT="%CUDA_PATH%" || exit /b 1
cmake --build build -j || exit /b 1
for %%D in (cublas64_13.dll cublasLt64_13.dll cudart64_13.dll) do copy /y "%CUDA_PATH%\bin\x86_64\%%D" build\apps\ >nul
echo Built: %REPO%\build\apps\qwengine-serve.exe
