#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# Cross-platform JDK 17 runner for macOS / Linux
# Automatically sets JAVA_HOME to JDK 17 when installed, configures UTF-8 and
# Weka --add-opens flags, and runs Maven compile + exec:java.
# Usage:
#   ./run.sh              (runs full pipeline: all)
#   ./run.sh step1
#   ./run.sh step2
#   ./run.sh step3
#   ./run.sh step4
# ============================================================================

if [[ "$(uname -s)" == "Darwin" ]]; then
    if JDK17=$(/usr/libexec/java_home -v 17 2>/dev/null); then
        export JAVA_HOME="$JDK17"
        export PATH="$JAVA_HOME/bin:$PATH"
        echo "[INFO] Using macOS JDK 17 at JAVA_HOME=$JAVA_HOME"
    elif [[ -d "/opt/homebrew/opt/openjdk@17" ]]; then
        export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
        export PATH="$JAVA_HOME/bin:$PATH"
        echo "[INFO] Using Homebrew JDK 17 at JAVA_HOME=$JAVA_HOME"
    else
        echo "[WARN] JDK 17 not auto-detected; using current java ($(java -version 2>&1 | head -n 1))."
    fi
else
    for d in /usr/lib/jvm/java-17-openjdk* /usr/lib/jvm/temurin-17* /usr/lib/jvm/jdk-17*; do
        if [[ -x "$d/bin/java" ]]; then
            export JAVA_HOME="$d"
            export PATH="$JAVA_HOME/bin:$PATH"
            echo "[INFO] Using Linux JDK 17 at JAVA_HOME=$JAVA_HOME"
            break
        fi
    done
fi

export MAVEN_OPTS="-Xmx4g -Dfile.encoding=UTF-8 --add-opens java.base/java.lang=ALL-UNNAMED"

ARGS="${*:-all}"
echo "[INFO] Running: mvn compile exec:java -Dexec.args=\"$ARGS\""
mvn compile exec:java -Dexec.args="$ARGS"
