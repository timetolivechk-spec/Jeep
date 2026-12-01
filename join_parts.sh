#!/bin/bash
# Склеивает видео 1080×1920, разрезанное на части по 90 МБ (GitHub не принимает файлы больше 100 МБ)
set -e
cd "$(dirname "$0")"
cat parts/jeep_zj_lidar_1080x1920_silent.mp4.part* > video/jeep_zj_lidar_1080x1920_silent.mp4
cd video && sha256sum -c ../parts/SHA256SUMS
