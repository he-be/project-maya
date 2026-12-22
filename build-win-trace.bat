@echo off
rem Windows build of maya-nemochonk (MSVC + CUDA 13.3, sm_120 = RTX 5080). Adapted from xolotl-1216-win\build-win-trace.bat.
rem   build-win-trace.bat configure   - CMake configure into build-win-trace
rem   build-win-trace.bat [targets]   - build (default maya-nemochonk)
setlocal
cd /d "%~dp0"
if "%VCVARS%"=="" (
  for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
)
call "%VCVARS%" >nul || exit /b 1
if exist "C:\LLM\xolotl-1216-win\.venv-build\Scripts" set "PATH=C:\LLM\xolotl-1216-win\.venv-build\Scripts;%PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC=%CUDA_PATH:\=/%/bin/nvcc.exe"
for /f "tokens=2 delims=:." %%c in ('chcp') do set "OLDCP=%%c"
chcp 65001 >nul
if /i "%~1"=="configure" goto :configure
set "TARGETS=%*"
if "%TARGETS%"=="" set "TARGETS=maya-nemochonk"
if "%JOBS%"=="" set "JOBS=6"
ninja -C build-win-trace -j %JOBS% %TARGETS%
set "RC=%errorlevel%"
goto :done
:configure
cmake -S . -B build-win-trace -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DMAYA_NEMOCHONK_ONLY=ON -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=120 "-DCMAKE_CUDA_COMPILER=%NVCC%"
set "RC=%errorlevel%"
:done
if defined OLDCP chcp %OLDCP: =% >nul
exit /b %RC%
