@echo off
setlocal EnableExtensions
rem ===========================================================================
rem  llama.cpp 1-bit-turbo launcher - ROCm 10.1.0 runtime (gfx1032 native)
rem
rem  Requires a locally assembled ROCm 10.1.0 runtime in run-hip10\
rem  (gitignored: DLLs / .kpack are machine specific, see
rem   docs\rocm10-gfx1032-q1_0-gpu.md). llama-cli.exe must sit in the same dir.
rem
rem  Usage:
rem    run-hip10.bat [extra llama-cli arguments...]
rem
rem  Environment overrides (all optional except MODEL):
rem    MODEL      path to the .gguf to load                  (required)
rem    RUNDIR     ROCm 10.1 runtime + llama-cli.exe          default: <script dir>\run-hip10
rem    NGL        layers offloaded to the GPU                default: 99
rem    THREADS    -t, CPU threads                            default: all logical CPUs
rem    CTX        -c, context size                           default: 4096
rem    NPREDICT   -n, tokens to generate                     default: 256
rem    QPROMPT    -p, prompt                                 default: "Hello, introduce yourself"
rem    CONV       set to 1 to keep llama-cli in conversation mode (interactive);
rem               otherwise a single non-interactive turn is run and it exits
rem    ROCM_TMP   TEMP/TMP used by the HIP stack             default: %TEMP%\rocm10tmp
rem    LLAMA_CLI  full path to the binary                    default: %RUNDIR%\llama-cli.exe
rem
rem  Per-machine defaults: create run-local.cmd next to this script
rem  (gitignored) containing e.g.  set "MODEL=D:\models\Bonsai-4B-Q1_0.gguf"
rem
rem  Note: Q1_0 / Q1_0_g128 mul_mat is routed through MMVQ in this build, so
rem  there is no hipBLAS fallback and offloading is safe. The TheRock runtime
rem  in run-hip\ cannot do this - it aborts in hipblasCreate. Use this script
rem  for GPU, run-bonsai.bat for CPU-only.
rem ===========================================================================

if exist "%~dp0run-local.cmd" call "%~dp0run-local.cmd"

if not defined RUNDIR    set "RUNDIR=%~dp0run-hip10"
if not defined NGL       set "NGL=99"
if not defined THREADS   set "THREADS=%NUMBER_OF_PROCESSORS%"
if not defined CTX       set "CTX=4096"
if not defined NPREDICT  set "NPREDICT=256"
if not defined QPROMPT   set "QPROMPT=Hello, introduce yourself"
if not defined ROCM_TMP  set "ROCM_TMP=%TEMP%\rocm10tmp"
if not defined LLAMA_CLI set "LLAMA_CLI=%RUNDIR%\llama-cli.exe"

rem --- absolutise paths, the script chdir's into RUNDIR below ---
for %%I in ("%RUNDIR%") do set "RUNDIR=%%~fI"
for %%I in ("%LLAMA_CLI%") do set "LLAMA_CLI=%%~fI"
if defined MODEL for %%I in ("%MODEL%") do set "MODEL=%%~fI"

rem --- validation ---
if not exist "%RUNDIR%\amdhip64_7.dll" (
    echo [error] ROCm 10.1 runtime not found in "%RUNDIR%"
    echo         Build the runtime dir as described in docs\rocm10-gfx1032-q1_0-gpu.md,
    echo         or set RUNDIR to an existing runtime directory.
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
set "HIP_PATH=%RUNDIR%"
set "ROCM_PATH=%RUNDIR%"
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
