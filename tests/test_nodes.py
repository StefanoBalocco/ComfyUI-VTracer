"""Node tests with stand-ins for comfy_api and comfy."""
from io import BytesIO
from unittest import mock
from xml.etree import ElementTree
import importlib
import sys
import types
import unittest

import torch
import vtracer

import package_alias  # noqa: F401


class Recorder:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class SVGType:
    def __init__(self, data):
        self.data = data


class Namespace:
    Input = Output = Recorder


class ProgressBar:
    instances = []

    def __init__(self, total):
        self.total, self.calls = total, []
        self.instances.append(self)

    def update(self, value):
        self.calls.append(("update", value))

    def update_absolute(self, value):
        self.calls.append(("update_absolute", value))


MODULES = ("comfy_api", "comfy_api.latest", "comfy", "comfy.utils", "comfy.model_management")


def stub_modules():
    comfy_api = types.ModuleType("comfy_api")
    comfy_api.__path__ = []
    latest = types.ModuleType("comfy_api.latest")
    latest.io = types.SimpleNamespace(
        ComfyNode=type("ComfyNode", (), {}),
        Schema=Recorder,
        NodeOutput=Recorder,
        SVG=types.SimpleNamespace(Type=SVGType, Input=Recorder, Output=Recorder),
        Image=Namespace,
        Int=Namespace,
        Float=Namespace,
        Boolean=Namespace,
        Combo=Namespace,
    )
    latest.ComfyExtension = type("ComfyExtension", (), {})
    comfy_api.latest = latest
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    comfy.utils = types.ModuleType("comfy.utils")
    comfy.utils.ProgressBar = ProgressBar
    comfy.model_management = types.ModuleType("comfy.model_management")
    comfy.model_management.get_torch_device = lambda: torch.device("cpu")
    sys.modules.update({"comfy_api": comfy_api, "comfy_api.latest": latest, "comfy": comfy, "comfy.utils": comfy.utils, "comfy.model_management": comfy.model_management})


def two_color_image(size=32):
    image = torch.zeros(size, size, 3)
    image[:, : size // 2] = torch.tensor([0.9, 0.1, 0.1])
    image[:, size // 2:] = torch.tensor([0.1, 0.2, 0.9])
    return image


OPTIONS = dict(colormode="binary", mode="polygon", filter_speckle=2, color_precision=5, layer_difference=20, corner_threshold=50, length_threshold=5.0, splice_threshold=40)


class VTracerImageToSVGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stub_modules()
        for name in MODULES:
            cls.addClassCleanup(sys.modules.pop, name)
        sys.modules.pop("vtracer_node.nodes", None)
        cls.module = importlib.import_module("vtracer_node.nodes")
        cls.node = cls.module.VTracerImageToSVG
        cls.addClassCleanup(sys.modules.pop, "vtracer_node.nodes")

    def run_node(self, image, refine_steps=0, refine_paths=True, **options):
        options = {**dict(colormode="color", mode="spline", filter_speckle=4, color_precision=6, layer_difference=16, corner_threshold=60, length_threshold=4.0, splice_threshold=45), **options}
        return self.node.execute(image, refine_steps, refine_paths, **options).args[0].data

    def test_schema(self):
        schema = self.node.define_schema()
        self.assertEqual(schema.kwargs["node_id"], "VTracerImageToSVG")
        inputs = schema.kwargs["inputs"]
        self.assertEqual([item.args[0] for item in inputs], ["image", "refine_steps", "refine_paths", "colormode", "mode", "filter_speckle", "color_precision", "layer_difference", "corner_threshold", "length_threshold", "splice_threshold"])
        self.assertEqual(inputs[1].kwargs["default"], 100)
        self.assertIs(inputs[2].kwargs["default"], True)
        self.assertFalse(any(item.kwargs.get("advanced") for item in inputs[:3]))
        self.assertTrue(all(item.kwargs["advanced"] for item in inputs[3:]))

    def test_batch_without_refine(self):
        image = torch.stack([two_color_image(), two_color_image().flip(1)])
        calls = []
        real = vtracer.convert_raw_image_to_svg

        def record(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        with mock.patch.object(self.module, "refine_svg") as refine, mock.patch.object(vtracer, "convert_raw_image_to_svg", record):
            documents = self.run_node(image, **OPTIONS)
        refine.assert_not_called()
        self.assertEqual(len(documents), 2)
        for document in documents:
            markup = document.getvalue().decode()
            self.assertTrue(ElementTree.fromstring(markup).tag.endswith("svg"))
            self.assertIn("<path", markup)
        self.assertEqual(len(calls), 2)
        for kwargs in calls:
            self.assertEqual({key: kwargs[key] for key in OPTIONS}, OPTIONS)

    def test_refine_and_progress(self):
        image = torch.stack([two_color_image(), two_color_image()])
        for refine_paths, new_paths in ((True, 16), (False, 0)):
            with self.subTest(refine_paths=refine_paths):
                ProgressBar.instances.clear()
                seen = []

                def fake(markup, tensor, steps, paths, progress):
                    seen.append((steps, paths, tensor.device.type))
                    for _ in range(3):
                        progress()
                    return "<svg>refined</svg>"

                with mock.patch.object(self.module, "refine_svg", fake), self.assertLogs(level="INFO"):
                    documents = self.run_node(image, refine_steps=5, refine_paths=refine_paths)
                self.assertEqual(seen, [(5, new_paths, "cpu")] * 2)
                self.assertEqual([document.getvalue() for document in documents], [b"<svg>refined</svg>"] * 2)
                bar = ProgressBar.instances[0]
                budget = 5 * (new_paths + 1)
                self.assertEqual(bar.total, 2 * (1 + budget))
                self.assertEqual(bar.calls[-1], ("update_absolute", 2 * (1 + budget)))
                self.assertEqual(bar.calls.count(("update", 1)), 2 + 6)

    def test_end_to_end_refine_on_cpu(self):
        with self.assertLogs(level="INFO"):
            documents = self.run_node(two_color_image()[None], refine_steps=5, refine_paths=False)
        markup = documents[0].getvalue().decode()
        self.assertIn("viewBox", markup)
        self.assertIn("<path", markup)


if __name__ == "__main__":
    unittest.main()
