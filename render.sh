#!/bin/bash
# BlenderRenderKit - convenience wrapper for render_dyadic.py
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
"$SCRIPT_DIR/blender-3.3.6-linux-x64/blender" --background --python "$SCRIPT_DIR/render_dyadic.py" -- "$@"
