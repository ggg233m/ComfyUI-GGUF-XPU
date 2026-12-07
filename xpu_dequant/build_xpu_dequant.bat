@echo off
rem Build both variants of the GGUF dequantization kernel.
rem
rem   gguf_dequant_xpu_dg2.pyd     AOT for Xe-HPG (Arc A-series). Starts in ~9 ms
rem                                but only runs on DG2 hardware.
rem   gguf_dequant_xpu_spir64.pyd  Plain SPIR-V. JIT-compiles on first call
rem                                (~590 ms once) and runs on any Intel GPU.
rem
rem dequant.py prefers the AOT build when the device looks like DG2 and falls
rem back to SPIR-V otherwise. Ship both; they are small.
setlocal
call "D:\Program Files (x86)\Intel\oneAPI\compiler\2026.0\env\vars.bat" intel64 vs2022 >nul 2>&1
cd /d "%~dp0"
set "PATH=D:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
set "TORCH=G:\AI\ComfyUI_windows_portable\python_embeded\Lib\site-packages\torch"
set "COMMON=/nologo /O2 /std:c++20 /EHsc /fsycl /LD /MD"
set "INCLUDES=/I"%TORCH%\include" /I"%TORCH%\include\torch\csrc\api\include" /utf-8"
set "WARN=/wd4996 /wd4251 /wd4275 /wd4100"
set "LIBS=/link /LIBPATH:"%TORCH%\lib" torch_cpu.lib c10.lib c10_xpu.lib torch_xpu.lib"

echo === Building AOT variant for DG2 ===
icx-cl %COMMON% -fsycl-targets=spir64_gen -Xs "-device dg2" %INCLUDES% %WARN% ^
 gguf_dequant_xpu.cpp ^
 /Fe:gguf_dequant_xpu_dg2.pyd %LIBS% 2>&1
echo DG2_EXITCODE=%errorlevel%

echo === Building portable SPIR-V variant ===
icx-cl %COMMON% -fsycl-targets=spir64 %INCLUDES% %WARN% ^
 gguf_dequant_xpu.cpp ^
 /Fe:gguf_dequant_xpu_spir64.pyd %LIBS% 2>&1
echo SPIR64_EXITCODE=%errorlevel%

endlocal
