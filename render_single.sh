#!/bin/bash
# BlenderRenderKit - convenience wrapper for single-person front-facing rendering
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
python3 "$SCRIPT_DIR/render_single.py" "$@"
