#!/usr/bin/env bash
# Burn the @cinematime__ watermark into a finished reel.
#   ./watermark.sh input.mp4 output.mp4 [handle]
# 1) A small semi-transparent handle drifts slowly through the MIDDLE of the frame,
#    so it can't be cropped off or covered by one static blur box.
# 2) A clear handle stamp fades in over the last 2.6 seconds (the part people screenshot).
# 3) The handle is also written into the file's metadata (artist / copyright / comment).
set -euo pipefail
IN="$1"; OUT="$2"; HANDLE="${3:-@cinematime__}"
FONT=/usr/share/fonts/opentype/inter/Inter-SemiBold.otf
FONTB=/usr/share/fonts/opentype/inter/Inter-Bold.otf
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$IN")
S=$(python3 -c "print(round($D-2.6,2))")
VF="drawtext=fontfile=$FONT:text='$HANDLE':fontsize=38:fontcolor=white@0.40:shadowcolor=black@0.35:shadowx=2:shadowy=2:\
x='(w-tw)/2+300*sin(2*PI*t/23)':y='860+520*sin(2*PI*t/31+1)',\
drawtext=fontfile=$FONTB:text='$HANDLE':fontsize=58:fontcolor=white:borderw=3:bordercolor=black@0.45:\
x='(w-tw)/2':y=1500:enable='gte(t,$S)':alpha='min(1,(t-$S)/0.5)'"
ffmpeg -loglevel error -y -i "$IN" -vf "$VF" -c:v libx264 -preset slow -crf 19 -maxrate 10M -bufsize 20M -pix_fmt yuv420p \
  -c:a copy -movflags +faststart \
  -metadata artist="$HANDLE" -metadata copyright="© $HANDLE" -metadata comment="Original reel by $HANDLE" "$OUT"
