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
    data = (np.clip(pixels, 0, 1) * 255).round().astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(data).save(buffer, "PNG")
    clustering = options.pop("clustering")
    if options["mode"] == "lineart":
        clustering = "bw"
    config = vtracer.Config(clustering=clustering, optimize=2, **options)
    return vtracer.convert_bytes(buffer.getvalue(), config=config, format="png")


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
                io.Combo.Input("clustering", options=["color-cluster", "bw", "watershed"], default="color-cluster", advanced=True, tooltip="Clusters the pixels: color-cluster traces the colors, bw traces black and white, watershed splits the image into regions."),
                io.Combo.Input("mode", options=["spline", "polygon", "none", "lineart"], default="spline", advanced=True, tooltip="Curve fitting: spline draws smooth curves, polygon draws straight edges, none traces the pixel outlines, lineart traces black strokes with binary clustering."),
                io.Int.Input("filter_speckle", default=4, min=0, max=128, advanced=True, tooltip="Discards patches smaller than this many pixels."),
                io.Int.Input("color_precision", default=6, min=1, max=8, advanced=True, tooltip="Significant bits per RGB channel."),
                io.Int.Input("layer_difference", default=16, min=0, max=255, advanced=True, tooltip="Color difference between gradient layers."),
                io.Int.Input("corner_threshold", default=60, min=0, max=180, advanced=True, tooltip="Minimum angle in degrees for a corner."),
                io.Float.Input("length_threshold", default=4.0, min=3.5, max=10.0, step=0.5, advanced=True, tooltip="Subdivides curves until every segment is shorter than this length."),
                io.Int.Input("splice_threshold", default=45, min=0, max=180, advanced=True, tooltip="Minimum angle displacement in degrees to splice a spline."),
                io.Int.Input("path_precision", default=2, min=0, max=8, advanced=True, tooltip="Decimals of the path coordinates."),
                io.Int.Input("binary_threshold", default=128, min=0, max=255, advanced=True, tooltip="Cutoff for binary tracing: darker pixels become foreground."),
            ],
            outputs=[io.SVG.Output("svg")],
        )

    @classmethod
    def execute(cls, image, refine_steps, refine_paths, clustering, mode, filter_speckle, color_precision, layer_difference, corner_threshold, length_threshold, splice_threshold, path_precision, binary_threshold) -> io.NodeOutput:
        options = dict(clustering=clustering, mode=mode, filter_speckle=filter_speckle, color_precision=color_precision, layer_difference=layer_difference,
                       corner_threshold=corner_threshold, length_threshold=length_threshold, splice_threshold=splice_threshold,
                       path_precision=path_precision, binary_threshold=binary_threshold)
        refine = refine_steps > 0 and mode != "lineart"
        if refine_steps > 0 and not refine:
            logging.info("VTracer: lineart traces strokes, so refine is skipped.")
        new_paths = REFINE_PATH_LIMIT if refine and refine_paths else 0
        budget = refine_steps * (new_paths + 1) if refine else 0
        progress = ProgressBar(image.shape[0] * (1 + budget))
        documents = []
        for index in range(image.shape[0]):
            markup = trace_svg(image[index].cpu().numpy(), **options)
            progress.update(1)
            if refine:
                start = perf_counter()
                markup = refine_svg(markup, image[index].to(comfy.model_management.get_torch_device()), refine_steps, new_paths, lambda: progress.update(1))
                logging.info("VTracer: refined SVG %d/%d in %.2fs", index + 1, image.shape[0], perf_counter() - start)
            progress.update_absolute((index + 1) * (1 + budget))
            documents.append(BytesIO(markup.encode("utf-8")))
        return io.NodeOutput(io.SVG.Type(documents))
