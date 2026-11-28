@echo off
setlocal EnableExtensions

:: FullTide launcher for Windows (MIT / Apache-2.0)
:: Supports:
::   fulltide.cmd                Start server in Web UI / standby or configured mode and open browser
::   fulltide.cmd serve [...]    Start OpenAI-compatible HTTP server + Web UI
::   fulltide.cmd run [...]      Run one-shot CLI generation
::   fulltide.cmd probe          Verify AMD HIP runtime, GPU, and RDNA 4 kernels (gfx1201 / gfx1200)
::   fulltide.cmd build          Build release fulltide.exe from source
::   fulltide.cmd --help         Show this help message

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if /i "%~1"=="--help" goto :help
if /i "%~1"=="-h" goto :help
if /i "%~1"=="help" goto :help
if "%~1"=="/?" goto :help

if /i "%~1"=="build" goto :build

call :resolve_exe
if errorlevel 1 exit /b 1

pushd "%ROOT%" >nul
if "%~1"=="" (
    "%FULLTIDE_EXE%" serve --open
) else (
    "%FULLTIDE_EXE%" %*
)
set "ERR=%ERRORLEVEL%"
popd >nul
exit /b %ERR%

:build
if not exist "%ROOT%\Cargo.toml" (
    echo [fulltide] Cargo.toml not found. This looks like a pre-built release package.
    exit /b 1
)
where cargo >nul 2>&1
if errorlevel 1 (
    echo [fulltide] cargo not found on PATH. Install Rust and AMD ROCm HIP SDK to build from source.
    exit /b 1
)
pushd "%ROOT%" >nul
cargo build --release -p smalltide-cli
set "ERR=%ERRORLEVEL%"
popd >nul
exit /b %ERR%

:resolve_exe
set "FULLTIDE_EXE="
if exist "%ROOT%\fulltide.exe" (
    set "FULLTIDE_EXE=%ROOT%\fulltide.exe"
    exit /b 0
)
if exist "%ROOT%\target\release\fulltide.exe" (
    set "FULLTIDE_EXE=%ROOT%\target\release\fulltide.exe"
    exit /b 0
)
if exist "%ROOT%\Cargo.toml" (
    where cargo >nul 2>&1
    if not errorlevel 1 (
        echo [fulltide] No fulltide.exe found; building release binary from source...
        pushd "%ROOT%" >nul
        cargo build --release -p smalltide-cli
        set "BUILD_ERR=%ERRORLEVEL%"
        popd >nul
        if not "%BUILD_ERR%"=="0" exit /b 1
        if exist "%ROOT%\target\release\fulltide.exe" (
            set "FULLTIDE_EXE=%ROOT%\target\release\fulltide.exe"
            exit /b 0
        )
    )
)
echo [fulltide] Error: fulltide.exe not found next to fulltide.cmd or in target\release\.
echo [fulltide] Build from source with: fulltide.cmd build
exit /b 1

:help
echo FullTide - Native RDNA 4 (gfx1201 / gfx1200) Inference Engine for Inkling-2-Mini
echo.
echo Usage:
echo   fulltide.cmd                  Start server (port 8890) and open the Web UI in your browser
echo   fulltide.cmd serve [options]  Start OpenAI-compatible HTTP server + Web UI (--open, --port, .env)
echo   fulltide.cmd run [options]    Run one-shot CLI generation (e.g. fulltide.cmd run -p "Hello" -n 256)
echo   fulltide.cmd probe            Verify AMD HIP runtime, GPU, and embedded RDNA 4 kernels
echo   fulltide.cmd vram-probe       Measure on-card resident VRAM vs Windows shared memory
echo   fulltide.cmd build            Build target\release\fulltide.exe from source
echo   fulltide.cmd --help           Show this help message
echo.
exit /b 0
