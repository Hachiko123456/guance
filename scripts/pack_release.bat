@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "GUANCE_PAUSE_IF_STANDALONE_CONSOLE=1"
set "SCRIPT_DIR=%~dp0"
set "PY_SCRIPT=%SCRIPT_DIR%pack_pt_release.py"

if not exist "%PY_SCRIPT%" (
    echo [ERROR] pack_pt_release.py not found: "%PY_SCRIPT%"
    exit /b 1
)

set "DEFAULT_ARGS=--no-bundled-models"
if "%~1"=="" (
    set "DEFAULT_ARGS=--no-bundled-models --open-output"
) else (
    for %%A in (%*) do (
        if /I "%%~A"=="--use-active" set "DEFAULT_ARGS="
        if /I "%%~A"=="--onnx-bundle" set "DEFAULT_ARGS="
        if /I "%%~A"=="--pt" set "DEFAULT_ARGS="
        if /I "%%~A"=="--no-bundled-models" set "DEFAULT_ARGS="
    )
    set "FIRST_ARG=%~1"
    if not "!FIRST_ARG:~0,1!"=="-" set "DEFAULT_ARGS="
)

where py >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    py -3.12 -c "import sys" >nul 2>&1
    if %ERRORLEVEL% EQU 0 (
        py -3.12 -B "%PY_SCRIPT%" %DEFAULT_ARGS% %*
        exit /b %ERRORLEVEL%
    )
)

where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    python -B "%PY_SCRIPT%" %DEFAULT_ARGS% %*
    exit /b %ERRORLEVEL%
)

echo [ERROR] Python 3.12 x64 not found on PATH.
exit /b 1
