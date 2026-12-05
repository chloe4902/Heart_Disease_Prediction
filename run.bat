@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM Cross-platform JDK 17 runner for Windows (CMD / PowerShell)
REM Forces JAVA_HOME to JDK 17 if found, sets UTF-8 + Weka --add-opens,
REM and runs Maven compile + exec:java.
REM Usage:
REM   run.bat              (runs full pipeline: all)
REM   run.bat step1
REM   run.bat step2
REM   run.bat step3
REM   run.bat step4
REM ============================================================================

set "FOUND_JDK17="

REM 1. Check if JAVA_HOME already points to JDK 17
if defined JAVA_HOME (
    if exist "%JAVA_HOME%\bin\java.exe" (
        "%JAVA_HOME%\bin\java.exe" -version 2>&1 | findstr /R "version \"17\." >nul
        if !errorlevel! equ 0 (
            set "FOUND_JDK17=%JAVA_HOME%"
        )
    )
)

REM 2. Otherwise search common Windows JDK 17 installation paths
if not defined FOUND_JDK17 (
    for %%D in (
        "C:\Program Files\Eclipse Adoptium\jdk-17*"
        "C:\Program Files\Java\jdk-17*"
        "C:\Program Files\Microsoft\jdk-17*"
        "C:\Program Files\Zulu\zulu-17*"
        "C:\Program Files\Amazon Corretto\jdk17*"
    ) do (
        for /d %%P in (%%~D) do (
            if exist "%%~P\bin\java.exe" (
                set "FOUND_JDK17=%%~P"
            )
        )
    )
)

if defined FOUND_JDK17 (
    set "JAVA_HOME=!FOUND_JDK17!"
    set "PATH=!JAVA_HOME!\bin;%PATH%"
    echo [INFO] Using JDK 17 at JAVA_HOME=!JAVA_HOME!
) else (
    echo [WARN] JDK 17 not auto-detected. Set JAVA_HOME to your JDK 17 directory if build fails.
)

set "MAVEN_OPTS=-Xmx4g -Dfile.encoding=UTF-8 --add-opens java.base/java.lang=ALL-UNNAMED"

set "ARGS=%*"
if "%ARGS%"=="" set "ARGS=all"

echo [INFO] Running: mvn compile exec:java -Dexec.args="%ARGS%"
call mvn compile exec:java -Dexec.args="%ARGS%"
endlocal
