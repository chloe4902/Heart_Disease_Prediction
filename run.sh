#!/usr/bin/env bash
set -euo pipefail

# Cross-platform JDK 17 runner for macOS / Linux
# Supports relative & absolute file paths (including paths with spaces).
# Usage:
#   bash run.sh                                                      (default: 42,7,123 all models)
#   bash run.sh "/abs/path/with spaces/heart_disease.csv" 42,7,123
#   bash run.sh data/raw/heart_disease.csv 42,7,123 xgboost,k-means

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$(uname -s)" == "Darwin" ]]; then
    if JDK17=$(/usr/libexec/java_home -v 17 2>/dev/null); then
        export JAVA_HOME="$JDK17"
        export PATH="$JAVA_HOME/bin:$PATH"
        echo "[INFO] Using macOS JDK 17 at JAVA_HOME=$JAVA_HOME"
    elif [[ -d "/opt/homebrew/opt/openjdk@17" ]]; then
        export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
        export PATH="$JAVA_HOME/bin:$PATH"
        echo "[INFO] Using Homebrew JDK 17 at JAVA_HOME=$JAVA_HOME"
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

if [[ $# -eq 0 ]]; then
    ARGS="'$SCRIPT_DIR/data/raw/heart_disease.csv' '42,7,123'"
else
    # Resolve 1st arg (CSV path) against caller's working directory before invoking Maven
    CSV_ARG="$1"
    if [[ "$CSV_ARG" != /* && "$CSV_ARG" != ~* ]]; then
        CSV_ARG="$(pwd)/$CSV_ARG"
    fi
    ARGS="'$CSV_ARG'"
    shift
    for a in "$@"; do
        ARGS="$ARGS '$a'"
    done
fi

cd "$SCRIPT_DIR"
mvn compile exec:java -Dexec.args="$ARGS"
