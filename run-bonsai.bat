@echo off
setlocal EnableExtensions
rem ===========================================================================
rem  llama.cpp 1-bit-turbo launcher - TheRock runtime, CPU only
rem
rem  Why CPU: with the TheRock runtime the Q1_0_g128 GPU path of this build
rem  aborts inside hipblasCreate on gfx1032. The MMVQ-only routing fix needs
rem  the ROCm 10.1 runtime - use run-hip10.bat for GPU inference.
rem
rem  Requires the TheRock runtime dir in run-hip\ (gitignored, not portable:
rem  DLLs/lib are machine specific). llama-cli.exe must sit in that dir.
rem
rem  Usage:
rem    run-bonsai.bat [extra llama-cli arguments...]
rem
rem  Environment overrides (all optional except MODEL / ROCM_CORE):
rem    MODEL      path to the .gguf to load                  (required)
rem    RUNDIR     TheRock runtime + llama-cli.exe            default: <script dir>\run-hip
rem    ROCM_CORE  _rocm_sdk_core directory (HIP/ROCM_PATH)   default: %RUNDIR% if it is self-contained
rem    NGL        layers offloaded to the GPU                default: 0 (CPU)
rem    THREADS    -t, CPU threads                            default: all logical CPUs
rem    CTX        -c, context size                           default: 4096
rem    NPREDICT   -n, tokens to generate                     default: 256
rem    QPROMPT    -p, prompt                                 default: short 1-bit explanation
rem    CONV       set to 1 to keep llama-cli in conversation mode (interactive);
rem               otherwise a single non-interactive turn is run and it exits
rem    ROCM_TMP   TEMP/TMP used by the HIP stack             default: %TEMP%\therock_tmp
rem    LLAMA_CLI  full path to the binary                    default: %RUNDIR%\llama-cli.exe
rem
rem  Per-machine defaults: create run-local.cmd next to this script
rem  (gitignored) containing e.g.  set "MODEL=D:\models\Bonsai-4B-Q1_0.gguf"
rem ===========================================================================

if exist "%~dp0run-local.cmd" call "%~dp0run-local.cmd"

if not defined RUNDIR    set "RUNDIR=%~dp0run-hip"
if not defined NGL       set "NGL=0"
if not defined THREADS   set "THREADS=%NUMBER_OF_PROCESSORS%"
if not defined CTX       set "CTX=4096"
if not defined NPREDICT  set "NPREDICT=256"
if not defined QPROMPT   set "QPROMPT=Q: What is 1-bit quantization, in one short sentence? A:"
if not defined ROCM_TMP  set "ROCM_TMP=%TEMP%\therock_tmp"
if not defined LLAMA_CLI set "LLAMA_CLI=%RUNDIR%\llama-cli.exe"

rem --- absolutise paths, the script chdir's into RUNDIR below ---
for %%I in ("%RUNDIR%") do set "RUNDIR=%%~fI"
for %%I in ("%LLAMA_CLI%") do set "LLAMA_CLI=%%~fI"
if defined MODEL for %%I in ("%MODEL%") do set "MODEL=%%~fI"

rem --- ROCM_CORE: a self-contained runtime (DLLs next to the binary) is enough ---
if not defined ROCM_CORE if exist "%RUNDIR%\amdhip64_7.dll" set "ROCM_CORE=%RUNDIR%"
if defined ROCM_CORE for %%I in ("%ROCM_CORE%") do set "ROCM_CORE=%%~fI"

rem --- validation ---
if not exist "%RUNDIR%\amdhip64_7.dll" (
    echo [error] TheRock runtime not found in "%RUNDIR%"
    echo         Extract it there, or set RUNDIR to an existing runtime directory.
    exit /b 2
)
if not exist "%LLAMA_CLI%" (
    echo [error] llama-cli.exe not found: "%LLAMA_CLI%"
    echo         Set LLAMA_CLI, or place the binary in "%RUNDIR%".
    exit /b 2
)
if not defined MODEL (
    echo [error] no model to run.
    echo         Set MODEL, e.g.:  set "MODEL=D:\models\Bonsai-4B-Q1_0.gguf"
    echo         or put it in run-local.cmd next to this script.
    exit /b 2
)
if not exist "%MODEL%" (
    echo [error] model not found: "%MODEL%"
    exit /b 2
)

rem --- runtime environment ---
set "PATH=%RUNDIR%;%PATH%"
if defined ROCM_CORE (
    if exist "%ROCM_CORE%\bin" set "PATH=%ROCM_CORE%\bin;%PATH%"
    set "HIP_PATH=%ROCM_CORE%"
    set "ROCM_PATH=%ROCM_CORE%"
) else (
    set "HIP_PATH=%RUNDIR%"
    set "ROCM_PATH=%RUNDIR%"
)
if exist "%RUNDIR%\rocblas\library" set "ROCBLAS_TENSILE_LIBPATH=%RUNDIR%\rocblas\library"
if not exist "%ROCM_TMP%" mkdir "%ROCM_TMP%" 2>nul
set "TEMP=%ROCM_TMP%"
set "TMP=%ROCM_TMP%"

rem --- -st: llama-cli always runs in conversation mode, so ask for a single
rem     turn and exit instead of looping on stdin ---
set "CONVFLAG=-st"
if "%CONV%"=="1" set "CONVFLAG="

cd /d "%RUNDIR%"
"%LLAMA_CLI%" -m "%MODEL%" -ngl %NGL% -t %THREADS% -c %CTX% -n %NPREDICT% --no-warmup %CONVFLAG% -p "%QPROMPT%" %*
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%
