#!/bin/bash
# usage: ./add_music.sh VIDEO_silent.mp4 YA_MAMA.mp3 OUT.mp4
# Кладёт первые 30 с трека на готовое немое видео (склейки уже стоят на долях такта, см. audio/beat_grid.json)
set -e
ffmpeg -v error -y -i "$1" -i "$2" -map 0:v -map 1:a -t 30 -af "afade=t=out:st=29.55:d=0.45" \
  -c:v copy -c:a aac -b:a 192k -movflags +faststart "$3"
