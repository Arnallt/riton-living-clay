#!/bin/sh
# Rebuild every clay asset: heightfields (numpy) then Cycles renders.
set -e
cd "$(dirname "$0")"
B="${BLENDER:-/c/Users/donny/AppData/Local/Programs/blender-5.3.1-windows-x64/blender.exe}"
python scenes.py record_1 record_2 record_3 smoothed mark mark_blank
for s in hero record_1 record_2 record_3 cluster smoothed mark mark_blank; do
  "$B" -b --factory-startup --python render.py -- specs/$s.json 2>&1 | grep -E "RENDERED|Error"
done
