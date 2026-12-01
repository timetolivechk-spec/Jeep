#!/bin/bash
# usage: encode.sh FRAMES_DIR FPS OUT.mp4 [CRF] [MUSIC.mp3]
# Собирает кадры f_00000.png… в видео; если указан MP3, кладёт первые 30 с трека с затуханием в конце.
set -e
FR=$1; FPS=$2; OUT=$3; CRF=${4:-18}; MUSIC=$5
if [ -n "$MUSIC" ]; then
  ffmpeg -v error -y -framerate $FPS -i $FR/f_%05d.png -i "$MUSIC" -map 0:v -map 1:a -t 30 \
    -af "afade=t=out:st=29.55:d=0.45" -c:v libx264 -preset veryfast -crf $CRF -pix_fmt yuv420p \
    -c:a aac -b:a 192k -movflags +faststart "$OUT"
else
  ffmpeg -v error -y -framerate $FPS -i $FR/f_%05d.png -t 30 -c:v libx264 -preset veryfast -crf $CRF \
    -pix_fmt yuv420p -movflags +faststart "$OUT"
fi
