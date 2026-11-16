from io import BytesIO
from time import perf_counter
import logging

import numpy as np
import vtracer
from PIL import Image

import comfy.model_management
from comfy.utils import ProgressBar
from comfy_api.latest import io

from .svg_refine import refine_svg

# Most paths refine_paths adds; refine usually ends earlier, once the badly drawn regions are covered.
REFINE_PATH_LIMIT = 16


def trace_svg(pixels, **options) -> str:
    # Three decimals of the pixel coordinates are invisible and avoid float
    # artifacts such as 343.03999999999996 in VTracer's default output.
    data = (np.clip(pixels, 0, 1) * 255).round().astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(data).save(buffer, "PNG")
    return vtracer.convert_raw_image_to_svg(buffer.getvalue(), img_format="png", path_precision=3, **options)


class VTracerImageToSVG(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="VTracerImageToSVG",
            display_name="Image to SVG (VTracer)",
            category="image",
            description="Traces each image with VTracer and fits the SVG to the image.",
            inputs=[
                io.Image.Input("image"),
                io.Int.Input("refine_steps", default=100, min=0, max=10000, tooltip="Gradient descent steps of each fit of the SVG to the image: the first fit, and one more after each added path. 0 turns refine off, 300 fits closer. Runs on the CUDA GPU, or on the CPU more slowly."),
                io.Boolean.Input("refine_paths", default=True, tooltip="Adds paths, one at a time, where the SVG still differs most from the image, each followed by refine_steps steps. Up to 16 paths. Works with refine_steps above 0."),
                io.Combo.Input("colormode", options=["color", "binary"], default="color", advanced=True, tooltip="Traces the image in color, or as black and white."),
                io.Combo.Input("mode", options=["spline", "polygon", "none"], default="spline", advanced=True, tooltip="Curve fitting: spline draws smooth curves, polygon draws straight edges, none traces the pixel outlines."),
                io.Int.Input("filter_speckle", default=4, min=0, max=128, advanced=True, tooltip="Discards patches smaller than this many pixels."),
                io.Int.Input("color_precision", default=6, min=1, max=8, advanced=True, tooltip="Significant bits per RGB channel."),
                io.Int.Input("layer_difference", default=16, min=0, max=255, advanced=True, tooltip="Color difference between gradient layers."),
                io.Int.Input("corner_threshold", default=60, min=0, max=180, advanced=True, tooltip="Minimum angle in degrees for a corner."),
                io.Float.Input("length_threshold", default=4.0, min=3.5, max=10.0, step=0.5, advanced=True, tooltip="Subdivides curves until every segment is shorter than this length."),
                io.Int.Input("splice_threshold", default=45, min=0, max=180, advanced=True, tooltip="Minimum angle displacement in degrees to splice a spline."),
            ],
            outputs=[io.SVG.Output("svg")],
        )

    @classmethod
    def execute(cls, image, refine_steps, refine_paths, colormode, mode, filter_speckle, color_precision, layer_difference, corner_threshold, length_threshold, splice_threshold) -> io.NodeOutput:
        options = dict(colormode=colormode, mode=mode, filter_speckle=filter_speckle, color_precision=color_precision, layer_difference=layer_difference,
                       corner_threshold=corner_threshold, length_threshold=length_threshold, splice_threshold=splice_threshold)
        new_paths = REFINE_PATH_LIMIT if refine_paths else 0
        budget = refine_steps * (new_paths + 1)
        progress = ProgressBar(image.shape[0] * (1 + budget))
        documents = []
        for index in range(image.shape[0]):
            markup = trace_svg(image[index].cpu().numpy(), **options)
            progress.update(1)
            if refine_steps > 0:
                start = perf_counter()
                markup = refine_svg(markup, image[index].to(comfy.model_management.get_torch_device()), refine_steps, new_paths, lambda: progress.update(1))
                logging.info("VTracer: refined SVG %d/%d in %.2fs", index + 1, image.shape[0], perf_counter() - start)
            progress.update_absolute((index + 1) * (1 + budget))
            documents.append(BytesIO(markup.encode("utf-8")))
        return io.NodeOutput(io.SVG.Type(documents))
