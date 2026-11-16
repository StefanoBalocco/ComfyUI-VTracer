"""Capture the filled paths of a VTracer SVG as device-space cubic Beziers.

CairoSVG resolves the transforms, the viewBox and the size of the target
raster. A surface subclass records the paths it asks cairo to fill.
"""
from __future__ import annotations

from dataclasses import dataclass

import cairocffi
import numpy as np
from cairosvg.parser import Tree
from cairosvg.surface import PNGSurface


@dataclass
class Shape:
    subpaths: list[np.ndarray]
    # Per subpath, per cubic segment: drawn as a straight line, its control
    # points at 1/3 and 2/3 of the way.
    lines: list[np.ndarray]
    fill: tuple[float, float, float]


@dataclass
class Scene:
    width: int
    height: int
    shapes: list[Shape]


def _device_path(context):
    """Current path of a cairocffi context as (cubic subpaths, straight-segment
    flags) in device space."""
    context.save()
    context.identity_matrix()
    path = context.copy_path()
    context.restore()
    subpaths, lines = [], []
    points, straight = [], []

    def finish():
        if len(points) > 1:
            subpaths.append(np.array(points, np.float32))
            lines.append(np.array(straight, bool))

    for kind, coords in path:
        if kind == cairocffi.PATH_MOVE_TO:
            finish()
            points, straight = [coords], []
        elif kind == cairocffi.PATH_LINE_TO:
            a = np.array(points[-1])
            b = np.array(coords[-2:])
            points += [tuple(a + (b - a) / 3), tuple(a + (b - a) * 2 / 3), tuple(b)]
            straight.append(True)
        elif kind == cairocffi.PATH_CURVE_TO:
            points += [coords[0:2], coords[2:4], coords[4:6]]
            straight.append(False)
        else:
            finish()
            points, straight = [], []
    finish()
    return subpaths, lines


class _Recorder:
    """Stands in for the cairocffi Context of a CairoSVG surface and records filled paths."""

    def __init__(self, context, shapes):
        self.context = context
        self.shapes = shapes

    def __getattr__(self, name):
        return getattr(self.context, name)

    def fill_preserve(self):
        subpaths, lines = _device_path(self.context)
        if subpaths:
            self.shapes.append(Shape(subpaths, lines, self.context.get_source().get_rgba()[:3]))
        self.context.fill_preserve()


class _CaptureSurface(PNGSurface):
    def __init__(self, *args, shapes, **kwargs):
        self.shapes = shapes
        super().__init__(*args, **kwargs)

    @property
    def context(self):
        return self._recorder

    @context.setter
    def context(self, context):
        self._recorder = _Recorder(context, self.shapes)


def capture_svg(markup: str, width: int, height: int) -> Scene:
    scene = Scene(width, height, [])
    tree = Tree(bytestring=markup.encode(), unsafe=False)
    _CaptureSurface(tree, None, 96, None, None, None, 1, width, height, shapes=scene.shapes)
    return scene


# Decimals of the written coordinates, in pixels of the captured scene.
DECIMALS = 2


def _number(value: float) -> str:
    text = f"{value:.{DECIMALS}f}".rstrip("0").rstrip(".")
    if text.startswith(("0.", "-0.")):
        text = text.replace("0.", ".", 1)
    return "0" if text == "-0" else text


def _command(previous, token, letter, values):
    """Text of one path command after the command `previous` and the token
    `token`: the letter only when it does not repeat, a space only where a
    number would run into the one before it."""
    text = "" if letter == previous else letter
    token = letter if text else token
    for value in map(_number, values):
        if not (token.isalpha() or value[0] == "-" or value[0] == "." and "." in token):
            text += " "
        text += value
        token = value
    return text, token


def _path_data(subpaths, lines) -> str:
    """Each command absolute or relative, whichever is shorter. Relative
    coordinates are differences of rounded absolute ones, so rounding errors
    do not add up along a path."""
    parts, previous, token, current = [], "", "", np.zeros(2)
    for points, straight in zip(subpaths, lines):
        points = np.round(points.astype(np.float64), DECIMALS)
        commands = [(("M", points[0]), ("m", points[0] - current))]
        start = current = points[0]
        for i, line in zip(range(1, len(points), 3), straight):
            end = points[i + 2]
            if not line:
                commands.append((("C", points[i:i + 3].ravel()), ("c", (points[i:i + 3] - current).ravel())))
            elif end[1] == current[1]:
                commands.append((("H", end[:1]), ("h", end[:1] - current[0])))
            elif end[0] == current[0]:
                commands.append((("V", end[1:]), ("v", end[1:] - current[1])))
            else:
                commands.append((("L", end), ("l", end - current)))
            current = end
        for candidates in commands:
            text, token = min((_command(previous, token, letter, values) for letter, values in candidates), key=lambda pair: len(pair[0]))
            parts.append(text)
            if text[0].isalpha():
                # Coordinate pairs after a moveto are linetos.
                previous = {"M": "L", "m": "l"}.get(text[0], text[0])
        parts.append("z")
        previous, token, current = "z", "z", start
    return "".join(parts)


def _color(rgb) -> str:
    return "#" + "".join(f"{round(c * 255):02x}" for c in rgb)


def scene_to_svg(scene: Scene) -> str:
    body = "".join(f'<path d="{_path_data(shape.subpaths, shape.lines)}" fill="{_color(shape.fill)}"/>' for shape in scene.shapes)
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{scene.width}" height="{scene.height}" viewBox="0 0 {scene.width} {scene.height}">{body}</svg>'
