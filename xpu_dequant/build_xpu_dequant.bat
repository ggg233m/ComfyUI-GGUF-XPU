@echo off
setlocal
call "D:\Program Files (x86)\Intel\oneAPI\compiler\2026.0\env\vars.bat" intel64 vs2022 >nul 2>&1
cd /d "%~dp0"
set "PATH=D:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
set "TORCH=G:\AI\ComfyUI_windows_portable\python_embeded\Lib\site-packages\torch"
icx-cl /nologo /O2 /std:c++20 /EHsc /fsycl ^
 -fsycl-targets=spir64_gen -Xs "-device dg2" ^
 /LD /MD ^
 /I"%TORCH%\include" /I"%TORCH%\include\torch\csrc\api\include" /utf-8 ^
 /wd4996 /wd4251 /wd4275 /wd4100 ^
 gguf_dequant_xpu.cpp ^
 /Fe:gguf_dequant_xpu.pyd ^
 /link /LIBPATH:"%TORCH%\lib" torch_cpu.lib c10.lib c10_xpu.lib torch_xpu.lib 2>&1
echo LINK_EXITCODE=%errorlevel%
endlocal
