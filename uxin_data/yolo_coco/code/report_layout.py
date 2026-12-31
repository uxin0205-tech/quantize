"""Paths and column names shared by the CPU-only plotter and report assembly."""

from pathlib import Path

DATA = Path(__file__).resolve().parents[2]
GROUPS = ["backbone", "neck", "personhead", "bbathead", "z1fp", "qat"]
NAMES = ["Backbone", "Neck", "Person Head", "Ball & Bat Head", "Z1FP", "QAT"]
AP = ("person", "ball", "bat")
FILES = [
    "yolo_backbone",
    "yolo_neck",
    "yolo_personhead",
    "yolo_bbathead",
    "yolo_bbathead/z1fp",
    "yolo_qat",
]
SPECS = ("N", "C", "LSQ", "H", "W", "Tri+")


def csv_name(group):
    return {"neck": "neck.csv", "qat": "coco_results.csv"}.get(group, "results.csv")
