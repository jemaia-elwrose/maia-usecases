#!/usr/bin/env bash
# Downloads MOT17 (about 5.5 GB) and keeps the three static-camera training sequences used by
# sets/mot17-v1: media/MOT17/train/MOT17-{02,04,09}-FRCNN (frames, gt, seqinfo).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p media
if [ -d media/MOT17/train/MOT17-09-FRCNN/img1 ]; then echo "already there: media/MOT17/train"; exit 0; fi
[ -f media/MOT17.zip ] || curl -L --fail -o media/MOT17.zip https://motchallenge.net/data/MOT17.zip
unzip -q -o media/MOT17.zip 'MOT17/train/MOT17-02-FRCNN/*' 'MOT17/train/MOT17-04-FRCNN/*' 'MOT17/train/MOT17-09-FRCNN/*' -d media
ls media/MOT17/train
echo "done; you can delete media/MOT17.zip"
