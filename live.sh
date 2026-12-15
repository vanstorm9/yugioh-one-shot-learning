#!/usr/bin/env bash
# Live webcam card detection + recognition with the current best settings.
#   ./live.sh            # C920 if connected, otherwise the MacBook Pro Camera
#   ./live.sh 0          # force a camera index
#   ./live.sh 1 --ocr on # extra recognize_video.py flags pass through
# Quit with q in the window (or Ctrl-C); the video and per-frame log are saved either way.
set -euo pipefail
cd "$(dirname "$0")"

# AVFoundation video-device index of the first camera whose name matches $1, or nothing.
cam_index() {
    ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 |
        sed -n '/video devices/,/audio devices/p' |
        grep -F "$1" | head -1 | sed -E 's/.*\[([0-9]+)\].*/\1/' || true
}

if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
    cam="$1"
    shift
else
    command -v ffmpeg >/dev/null || { echo "ffmpeg not found; pass a camera index, e.g. ./live.sh 0" >&2; exit 1; }
    cam="$(cam_index "C920")"
    if [[ -n "$cam" ]]; then
        echo "Using HD Pro Webcam C920 (camera $cam)"
    else
        cam="$(cam_index "MacBook Pro Camera")"
        [[ -n "$cam" ]] || { echo "Neither the C920 nor the MacBook Pro Camera is available" >&2; exit 1; }
        echo "C920 not connected; using MacBook Pro Camera (camera $cam)"
    fi
fi

out="recordings/live_$(date +%Y%m%d_%H%M%S)"
mkdir -p recordings
# b4 = broadcast/blur fine-tune (dino_lora_broadcast_r3.pth) with its own gallery index.
# OBB detector: the mat baseline only learns once it sees the printed zones as card backs.
python3 recognize_video.py --source "$cam" --skip-frames 0 --frame-budget-ms 31 --whiten --lock \
    --yolo savedModels/detector_obb_round4.pt \
    --lora-checkpoint savedModels/dino_lora_broadcast_r3.pth \
    --index savedModels/dino_index_b4.faiss --meta savedModels/dino_meta_b4.json \
    --save "$out.mp4" --log-json "$out.json" "$@"
echo "Saved $out.mp4, ${out}_clean.mp4 and $out.json"
