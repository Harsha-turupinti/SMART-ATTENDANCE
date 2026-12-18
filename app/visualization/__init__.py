"""Visualization package for Smart Attendance — Classroom Demo UI.

Exports:
    ClassroomDemoRenderer   — Main frame renderer (Demo + Debug modes)
    PipelineResultAdapter   — Maps PipelineResult → StudentOverlay list
    LabelPlacementEngine    — Collision-aware label placement
"""

from app.visualization.adapter import PipelineResultAdapter
from app.visualization.layout import LabelPlacementEngine
from app.visualization.renderer import ClassroomDemoRenderer

__all__ = [
    "ClassroomDemoRenderer",
    "PipelineResultAdapter",
    "LabelPlacementEngine",
]
