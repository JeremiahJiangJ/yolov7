#!/usr/bin/env bash
# Start from a checkpoint trained with other classes, keeping its detection head (README.md, section 7).
# Usage: WEIGHTS=... DATA=... bash scripts/train_transfer_head.sh --class-map vehicle=class0 [extra train.py args]
#
# Stock loading keeps a checkpoint's head only when nc matches (and then by class index, whatever the names); with
# another nc the head starts from scratch. --transfer-head copies, for every level and anchor:
#   - box and objectness outputs: always ("where is an object" does not depend on the classes)
#   - class outputs: classes with the same name in the checkpoint and the data yaml, plus the --class-map pairs
#   - new classes nothing maps to start fresh
# The log line "transfer-head: ... classes copied: ..." shows what was copied; check it.
#
# --class-map examples (names or indices; each OLD=NEW pair names one new class's source):
#   1-class model whose class has another name, into class 0 of a 6-class yaml:
#       --class-map vehicle=class0
#   COCO yolov7-tiny.pt into a vehicle model:
#       --class-map car=class0
#   More classes: list more pairs, one old class may start several new ones (subclasses of a parent):
#       --class-map vehicle=class0 vehicle=class1 person=class2
#   Many classes: a yaml file, {old: new} or {old: [new, ...]} (data/class_map_example.yaml):
#       --class-map data/class_map_example.yaml
#   Same names in both: no --class-map needed.
#
# The architecture must match (same cfg family: detection layer type, levels, anchors per level); otherwise it stops
# with an error. Anchors come from the checkpoint unless --cfg or hyp anchors are given (as here: --cfg). Works the
# same with train_aux.py. Ignored on --resume.
set -euo pipefail
WEIGHTS=${WEIGHTS:-runs/pretrain/bal50/weights/best.pt}
DATA=${DATA:-data/mixed/template.yaml}
NAME=${NAME:-transfer_head}

python train.py \
  --weights "$WEIGHTS" --cfg cfg/training/yolov7-tiny.yaml \
  --transfer-head \
  --data "$DATA" --hyp data/hyp.finetune.sgd.yaml \
  --epochs 100 --batch-size 16 --img-size 1280 1280 \
  --seed 42 --device 0 --workers 8 \
  --fitness-metric-weights 0 0 1 0 --close-mosaic 10 --patience 30 \
  --project runs/transfer --name "$NAME" "$@"
