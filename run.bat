@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM Cross-platform JDK 17 runner for Windows (CMD / PowerShell)
REM Usage:
REM   run.bat                                                   (default: 42,7,123 all models)
REM   run.bat data/raw/heart_disease.csv 42,7,123               (all models, 3 seeds)
REM   run.bat data/raw/heart_disease.csv 42,7,123 xgboost,k-means,voting,tuned
REM ============================================================================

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
set "ARGS=%*"
if "%ARGS%"=="" set "ARGS=data/raw/heart_disease.csv 42,7,123"

call mvn compile exec:java "-Dexec.args=%ARGS%"
endlocal
