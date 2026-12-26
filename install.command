#!/bin/bash
# Double-click (macOS) or run ./install.command to install Socratide.
# Creates .venv next to this file and installs requirements. Safe to run again.
cd "$(dirname "$0")" || exit 1

PY=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo
  echo "  Python 3.10 or newer was not found on this Mac."
  echo "  1. Download it from https://www.python.org/downloads/macos/"
  echo "  2. Run the installer, then double-click install.command again."
  echo
  open "https://www.python.org/downloads/macos/" 2>/dev/null
  read -r -p "Press Return to close..." _
  exit 1
fi

if [ -x .venv/bin/python ] && ! .venv/bin/python -c 'import sys' 2>/dev/null; then
  rm -rf .venv   # copied from another machine: rebuild it
fi
if [ ! -x .venv/bin/python ]; then
  echo "Creating the virtual environment in .venv ..."
  "$PY" -m venv .venv || { echo "Could not create .venv"; read -r -p "Press Return to close..." _; exit 1; }
fi

echo "Installing requirements. This can take a few minutes the first time (needs internet)..."
.venv/bin/python -m pip install --upgrade pip --disable-pip-version-check -q
if ! .venv/bin/python -m pip install -r requirements.txt --disable-pip-version-check; then
  echo
  echo "  Installation failed. Check your internet connection and try again."
  [ "$1" = "--quiet" ] || read -r -p "Press Return to close..." _
  exit 1
fi

echo
echo "  Installed. Double-click run.command to start Socratide."
[ "$1" = "--quiet" ] || read -r -p "Press Return to close..." _
exit 0
