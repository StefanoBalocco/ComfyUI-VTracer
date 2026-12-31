"""Offline tests for the CairoSVG-based scene capture."""
import io
import unittest

import cairosvg
import numpy as np
import vtracer
from PIL import Image

import package_alias  # noqa: F401
from vtracer_node.svg_scene import capture_svg, scene_to_svg

SVG = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '


def raster(markup):
    png = cairosvg.svg2png(bytestring=markup.encode(), output_width=64, output_height=64, background_color="white")
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.float32) / 255


class SVGSceneTests(unittest.TestCase):
    def assertRoundTrip(self, markup):
        diff = np.abs(raster(markup) - raster(scene_to_svg(capture_svg(markup, 64, 64)))).mean()
        self.assertLess(diff, 0.01)

    def test_viewbox_transform_and_style_class(self):
        markup = SVG + 'viewBox="0 0 10 10"><style>.a{fill:#ff0000}</style><g transform="translate(2 0)"><rect class="a" width="4" height="2"/></g></svg>'
        scene = capture_svg(markup, 64, 64)
        self.assertEqual(len(scene.shapes), 1)
        shape = scene.shapes[0]
        self.assertEqual(shape.fill, (1.0, 0.0, 0.0))
        np.testing.assert_allclose(shape.subpaths[0].min(0), [12.8, 0], atol=0.01)
        np.testing.assert_allclose(shape.subpaths[0].max(0), [38.4, 12.8], atol=0.01)
        self.assertRoundTrip(markup)

    def test_basic_shapes_round_trip(self):
        cases = {
            "rounded rect": '<rect x="4" y="4" width="50" height="40" rx="8" ry="5" fill="#336699"/>',
            "circle": '<circle cx="30" cy="30" r="20" fill="green"/>',
            "arc path": '<path d="M10 30 A 20 20 0 0 1 50 30 L 30 55 z" fill="orange"/>',
            "use": '<defs><rect id="r" width="20" height="20" fill="purple"/></defs><use xlink:href="#r" x="10" y="15"/>',
        }
        for name, body in cases.items():
            with self.subTest(name):
                markup = SVG + 'viewBox="0 0 64 64">' + body + "</svg>"
                self.assertTrue(capture_svg(markup, 64, 64).shapes)
                self.assertRoundTrip(markup)


    def test_serialization_format(self):
        scene = capture_svg(SVG + 'viewBox="0 0 64 64"><path d="M0 0L8 0C8 4 4 8 0 8Z" fill="#102030"/></svg>', 64, 64)
        self.assertEqual(scene.shapes[0].lines[0].tolist(), [True, False])
        svg = scene_to_svg(scene)
        self.assertTrue(svg.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'))
        self.assertIn('d="M0 0H8C8 4 4 8 0 8z" fill="#102030"', svg)
        two = capture_svg(SVG + 'viewBox="0 0 64 64"><path d="M0 0H4V4ZM10 10H14V14Z"/></svg>', 64, 64)
        self.assertIn('d="M0 0H4V4zM10 10h4v4z"', scene_to_svg(two))

    def test_shortest_path_data(self):
        markup = SVG + 'viewBox="0 0 64 64"><path d="M10 10C10.5 10.25 11 10.75 12 11C13 11.25 13.5 12 14 12.5L11.25 11.75Z"/></svg>'
        scene = capture_svg(markup, 64, 64)
        svg = scene_to_svg(scene)
        self.assertIn('d="M10 10c.5.25 1 .75 2 1 1 .25 1.5 1 2 1.5l-2.75-.75z"', svg)
        np.testing.assert_allclose(capture_svg(svg, 64, 64).shapes[0].subpaths[0], scene.shapes[0].subpaths[0], atol=1e-3)

    def test_vtracer_trace_round_trip(self):
        pixels = np.zeros((64, 64, 3), np.uint8)
        pixels[:, :32] = (230, 40, 40)
        pixels[:, 32:] = (30, 60, 220)
        pixels[16:48, 20:44] = (240, 220, 40)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, "PNG")
        markup = vtracer.convert_bytes(buffer.getvalue(), config=vtracer.Config(path_precision=3), format="png")
        scene = capture_svg(markup, 64, 64)
        self.assertGreaterEqual(len(scene.shapes), 3)
        self.assertRoundTrip(markup)


if __name__ == "__main__":
    unittest.main()
