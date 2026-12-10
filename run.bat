@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM Cross-platform JDK 17 runner for Windows (CMD / PowerShell)
REM Supports relative & absolute file paths (including paths with spaces).
REM Usage:
REM   run.bat                                                         (default: 42,7,123 all models)
REM   run.bat "C:\My Data\heart_disease.csv" 42,7,123                 (absolute path with spaces)
REM   run.bat data\raw\heart_disease.csv 42,7,123 xgboost,k-means
REM ============================================================================

set "SCRIPT_DIR=%~dp0"
set "FOUND_JDK17="
if defined JAVA_HOME (
    if exist "%JAVA_HOME%\bin\java.exe" (
        "%JAVA_HOME%\bin\java.exe" -version 2>&1 | findstr /R "version \"17\." >nul
        if !errorlevel! equ 0 set "FOUND_JDK17=%JAVA_HOME%"
    )
)
if not defined FOUND_JDK17 (
    for %%D in (
        "C:\Program Files\Eclipse Adoptium\jdk-17*"
        "C:\Program Files\Java\jdk-17*"
        "C:\Program Files\Microsoft\jdk-17*"
        "C:\Program Files\Zulu\zulu-17*"
        "C:\Program Files\Amazon Corretto\jdk17*"
    ) do (
        for /d %%P in (%%~D) do (
            if exist "%%~P\bin\java.exe" set "FOUND_JDK17=%%~P"
        )
    )
)
if defined FOUND_JDK17 (
    set "JAVA_HOME=!FOUND_JDK17!"
    set "PATH=!JAVA_HOME!\bin;%PATH%"
    echo [INFO] Using JDK 17 at JAVA_HOME=!JAVA_HOME!
)

set "MAVEN_OPTS=-Xmx4g -Dfile.encoding=UTF-8 --add-opens java.base/java.lang=ALL-UNNAMED"

if "%~1"=="" (
    set "ARGS='%SCRIPT_DIR%data\raw\heart_disease.csv' '42,7,123'"
) else (
    for %%F in ("%~1") do set "CSV_ABS=%%~fF"
    set "ARGS='!CSV_ABS!'"
    if not "%~2"=="" set "ARGS=!ARGS! '%~2'"
    if not "%~3"=="" set "ARGS=!ARGS! '%~3'"
    if not "%~4"=="" set "ARGS=!ARGS! '%~4'"
)

pushd "%SCRIPT_DIR%"
call mvn compile exec:java "-Dexec.args=%ARGS%"
popd
endlocal
