@echo off
rem Build the GGUF dequantization kernel variants.
rem
rem   gguf_dequant_xpu_dg2.pyd     AOT for Xe-HPG (Arc A-series). Starts in ~9 ms
rem                                on DG2; elsewhere it falls back to the
rem                                embedded SPIR-V and costs the same as the
rem                                portable build.
rem   gguf_dequant_xpu_bmg.pyd     AOT for Xe2 (Arc B-series / Battlemage).
rem                                Same rule: ~9 ms on BMG, SPIR-V elsewhere.
rem   gguf_dequant_xpu_spir64.pyd  Plain SPIR-V. JIT-compiles on first call
rem                                (~2.7 s once) and runs on any Intel GPU.
rem
rem dequant.py picks the AOT build whose GPU IP version matches the device
rem (12.55 for DG2, 20.1 for BMG) and falls back to SPIR-V otherwise. Build every
rem variant the hardware you ship to needs; they are small and cost nothing when
rem the device does not match.
rem
rem Requires the Intel oneAPI compiler and a torch XPU build. Both are located
rem automatically; set ONEAPI_ROOT or TORCH_PATH to override.
setlocal

cd /d "%~dp0"

rem --- Locate oneAPI (checked without parentheses to keep cmd parsing simple) ---
if not defined ONEAPI_ROOT if exist "D:\Program Files (x86)\Intel\oneAPI\compiler\latest\env\vars.bat" set "ONEAPI_ROOT=D:\Program Files (x86)\Intel\oneAPI"
if not defined ONEAPI_ROOT if exist "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\env\vars.bat" set "ONEAPI_ROOT=C:\Program Files (x86)\Intel\oneAPI"
if not defined ONEAPI_ROOT if exist "E:\Program Files (x86)\Intel\oneAPI\compiler\latest\env\vars.bat" set "ONEAPI_ROOT=E:\Program Files (x86)\Intel\oneAPI"
if not defined ONEAPI_ROOT goto no_oneapi
echo Using oneAPI: %ONEAPI_ROOT%
call "%ONEAPI_ROOT%\compiler\latest\env\vars.bat" intel64 vs2022 >nul 2>&1
set "PATH=%ONEAPI_ROOT%\ocloc\latest\bin;%PATH%"

rem --- Locate torch ---
rem Ask python first: a portable build nests this node deeper than the fixed
rem relative paths below assume, so they miss it. Fall back to them when python
rem is not on PATH.
if not defined TORCH_PATH for /f "delims=" %%T in ('python -c "import torch,os;print(os.path.dirname(torch.__file__))" 2^>nul') do set "TORCH_PATH=%%T"
if not defined TORCH_PATH if exist "%~dp0..\..\..\..\python_embeded\Lib\site-packages\torch\include" set "TORCH_PATH=%~dp0..\..\..\..\python_embeded\Lib\site-packages\torch"
if not defined TORCH_PATH if exist "%~dp0..\..\..\..\..\python_embeded\Lib\site-packages\torch\include" set "TORCH_PATH=%~dp0..\..\..\..\..\python_embeded\Lib\site-packages\torch"
if not defined TORCH_PATH goto no_torch
echo Using torch: %TORCH_PATH%

set "COMMON=/nologo /O2 /std:c++20 /EHsc /fsycl /LD /MD"
set "INCLUDES=/I"%TORCH_PATH%\include" /I"%TORCH_PATH%\include\torch\csrc\api\include" /utf-8"
set "WARN=/wd4996 /wd4251 /wd4275 /wd4100"
rem /Brepro stops the linker writing the build time into the PE header. Without
rem it every rebuild changes the binary even when nothing else did, which makes
rem the shipped .pyd files unreviewable diffs.
set "LIBS=/link /Brepro /LIBPATH:"%TORCH_PATH%\lib" torch_cpu.lib c10.lib c10_xpu.lib torch_xpu.lib"

set "BUILD_FAILED=0"

echo === Building AOT variant for DG2 ===
icx-cl %COMMON% -fsycl-targets=spir64_gen -Xs "-device dg2" %INCLUDES% %WARN% ^
 gguf_dequant_xpu.cpp ^
 /Fe:gguf_dequant_xpu_dg2.pyd %LIBS% 2>&1
echo DG2_EXITCODE=%errorlevel%
if not "%errorlevel%"=="0" set "BUILD_FAILED=1"

echo === Building AOT variant for BMG (Xe2 / Arc B-series) ===
icx-cl %COMMON% -fsycl-targets=spir64_gen -Xs "-device bmg" %INCLUDES% %WARN% ^
 gguf_dequant_xpu.cpp ^
 /Fe:gguf_dequant_xpu_bmg.pyd %LIBS% 2>&1
echo BMG_EXITCODE=%errorlevel%
if not "%errorlevel%"=="0" set "BUILD_FAILED=1"

echo === Building portable SPIR-V variant ===
icx-cl %COMMON% -fsycl-targets=spir64 %INCLUDES% %WARN% ^
 gguf_dequant_xpu.cpp ^
 /Fe:gguf_dequant_xpu_spir64.pyd %LIBS% 2>&1
echo SPIR64_EXITCODE=%errorlevel%
if not "%errorlevel%"=="0" set "BUILD_FAILED=1"
if "%BUILD_FAILED%"=="1" goto failed
goto done

:no_oneapi
echo ERROR: oneAPI not found. Set ONEAPI_ROOT to your oneAPI install.
exit /b 1

:no_torch
echo ERROR: torch not found. Set TORCH_PATH to ...\site-packages\torch
exit /b 1

:failed
echo ERROR: at least one kernel variant failed to build.
endlocal
exit /b 1

:done
endlocal
exit /b 0