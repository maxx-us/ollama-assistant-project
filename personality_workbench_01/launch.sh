
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

# Give each OS/Python version its own environment.
PY_VERSION=$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PLATFORM=$(uname -s | tr '[:upper:]' '[:lower:]')
VENV=".venv-${PLATFORM}-py${PY_VERSION}"

# Create the environment if it doesn't exist.
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "Creating Python environment: $VENV"
    rm -rf "$VENV"
    "$PYTHON" -m venv "$VENV"
fi

# Check whether dependencies need installing.
if [[ -f requirements.txt ]]; then
    HASH=$(sha256sum requirements.txt | cut -d ' ' -f 1)
    OLD_HASH=""
    [[ -f "$VENV/.requirements-hash" ]] && OLD_HASH=$(cat "$VENV/.requirements-hash")

    if [[ "$HASH" != "$OLD_HASH" ]]; then
        echo "Installing/updating dependencies..."
        "$VENV/bin/python" -m pip install --upgrade pip
        "$VENV/bin/python" -m pip install -r requirements.txt
        echo "$HASH" > "$VENV/.requirements-hash"
    fi
fi

echo "Starting Dex..."
exec "$VENV/bin/python" main.py "$@"
