#!/bin/bash
# Double-click (macOS) or run ./run.command to start Socratide. Installs first if needed.
cd "$(dirname "$0")" || exit 1

if ! .venv/bin/python -c "import sys" >/dev/null 2>&1; then
  echo "First run: installing. This can take a few minutes..."
  bash "./install.command" --quiet || { read -r -p "Press Return to close..." _; exit 1; }
fi

echo
echo "  Starting Socratide at http://127.0.0.1:8000/ (or the next free port shown below)"
echo "  Your browser opens automatically. Close this window (or press Ctrl+C) to stop the app."
echo
.venv/bin/python socratide.py serve --open
