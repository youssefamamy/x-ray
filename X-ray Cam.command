#!/bin/zsh
# Double-click to start X-ray Cam.
cd "${0:A:h}" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "uv is missing. Install it from https://docs.astral.sh/uv/ and try again."
else
  uv run xray_cam.py "$@" 2> >(grep -vE '^(W0000|I0000|INFO|WARNING)' >&2)
fi
echo "\nFinished. You can close this window."
