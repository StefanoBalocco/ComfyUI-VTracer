"""Tests for the differentiable SVG rasterizer and the LIVE-style refinement."""
import io
import unittest

import cairosvg
import numpy as np
import torch
from PIL import Image

import package_alias  # noqa: F401
from vtracer_node import svg_refine
from vtracer_node.svg_refine import _Plan, refine_svg
from vtracer_node.svg_scene import capture_svg

SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
needs_cuda = unittest.skipUnless(torch.cuda.is_available() and svg_refine.triton is not None, "needs CUDA and Triton")


def raster(markup):
    png = cairosvg.svg2png(bytestring=markup.encode(), output_width=64, output_height=64, background_color="white")
    return torch.from_numpy(np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.float32) / 255).permute(2, 0, 1)


CASES = {
    "filled square": '<rect x="10" y="12" width="40" height="36" fill="#cc3322"/>',
    "triangle": '<polygon points="6,32 58,24 40,58" fill="#aa2200"/>',
    "circle": '<circle cx="30" cy="34" r="22" fill="#118833"/>',
    "curve with translate": '<path d="M0 0C20 0 30 14 30 30L0 40Z" fill="#2266aa" transform="translate(14,12)"/>',
    "overlapping squares": '<rect x="6" y="6" width="36" height="36" fill="#ff0000"/><rect x="22" y="22" width="36" height="36" fill="#0000ff"/>',
}


def square(x):
    return SVG + f'<rect x="{x}" y="14" width="24" height="30" fill="#cc3322"/></svg>'


def render(scene, device):
    plan = _Plan(scene, device)
    return plan.render(plan.points, plan.colors)


def error(scene, target):
    return (render(scene, target.device) - target).square().mean().item()


class RefineSVGTests:
    def test_rasterizer_matches_cairosvg(self):
        for name, body in CASES.items():
            with self.subTest(name):
                scene = capture_svg(SVG + body + "</svg>", 64, 64)
                plan = _Plan(scene, self.device)
                rendered = plan.render(plan.points, plan.colors).cpu()
                self.assertLess((rendered - raster(SVG + body + "</svg>")).abs().mean().item(), 0.01)

    def test_gradient_matches_finite_difference(self):
        torch.manual_seed(0)
        markup = SVG + '<path d="M10 12L50 14L30 50Z" fill="#cc3322"/><path d="M8 52L28 40L56 56Z" fill="#2244aa"/></svg>'
        plan = _Plan(capture_svg(markup, 64, 64), self.device)
        target = torch.rand(3, 64, 64).to(self.device)
        base = [plan.points, plan.colors]

        def loss(*params):
            return (plan.render(*params) - target).square().sum()

        params = [p.clone().requires_grad_() for p in base]
        grads = torch.autograd.grad(loss(*params), params)
        # Along the gradient: a random direction can be nearly orthogonal to
        # it, and the relative error of a near-zero derivative is meaningless.
        for scale in (0.05, 0.1):
            steps = [scale * g / g.norm() for g in grads]
            analytic = sum((g * s).sum() for g, s in zip(grads, steps)).item()
            plus, minus = (loss(*[p + sign * s for p, s in zip(base, steps)]) for sign in (1, -1))
            numeric = ((plus - minus) / 2).item()
            self.assertLess(abs(analytic - numeric) / abs(numeric), 0.05)

    def test_refine_fits_shifted_pixel_aligned_square(self):
        image = raster(square(18)).permute(1, 2, 0).to(self.device)
        refined = refine_svg(square(14), image, 200, 0, resolution=64)
        target = raster(square(18))
        before = (raster(square(14)) - target).square().mean()
        after = (raster(refined) - target).square().mean()
        self.assertLess(after * 10, before)

    def test_straight_segments_stay_straight(self):
        star = SVG + '<polygon points="32,6 39,25 58,25 43,37 49,57 32,45 15,57 21,37 6,25 25,25" fill="#f0b400"/></svg>'
        moved = star.replace("32,6 ", "32,2 ")
        image = raster(moved).permute(1, 2, 0).to(self.device)
        refined = refine_svg(star, image, 100, 0, resolution=64)
        self.assertNotIn("C", refined.split('d="')[1].split('"')[0])
        self.assertLess((raster(refined) - raster(moved)).abs().mean(), (raster(star) - raster(moved)).abs().mean())


    def test_new_paths_from_empty_document(self):
        disk = '<circle cx="32" cy="32" r="18" fill="#2266cc"/></svg>'
        target = raster(SVG + disk)
        image = target.permute(1, 2, 0).to(self.device)
        refined = refine_svg(SVG[:-1] + "/>", image, 50, 2, resolution=64)
        self.assertIn("<path", refined)
        self.assertLess((raster(refined) - target).square().mean() * 4, (torch.ones_like(target) - target).square().mean())

    def test_progress_called_once_per_step(self):
        calls = []
        refine_svg(square(14), raster(square(18)).permute(1, 2, 0).to(self.device), 7, 0, lambda: calls.append(1), resolution=64)
        self.assertEqual(len(calls), 7)





class RefineSVGCPUTests(RefineSVGTests, unittest.TestCase):
    device = "cpu"


@needs_cuda
class RefineSVGCUDATests(RefineSVGTests, unittest.TestCase):
    device = "cuda"


@needs_cuda
class TritonMatchesTorchTests(unittest.TestCase):
    def test_render_matches_torch(self):
        for name, body in CASES.items():
            with self.subTest(name):
                torch.manual_seed(0)
                scene = capture_svg(SVG + body + "</svg>", 64, 64)
                plans = {device: _Plan(scene, device) for device in ("cuda", "cpu")}
                self.assertTrue(plans["cuda"].triton)
                self.assertFalse(plans["cpu"].triton)
                noise = 0.2 * torch.randn_like(plans["cpu"].points)
                target = torch.rand(3, 64, 64)
                outputs, grads = {}, {}
                for device, plan in plans.items():
                    params = [(plan.points + noise.to(device)).requires_grad_(), plan.colors.clone().requires_grad_()]
                    rendered = plan.render(*params)
                    grads[device] = torch.autograd.grad((rendered - target.to(device)).square().sum(), params)
                    outputs[device] = rendered.detach().cpu()
                self.assertLess((outputs["cuda"] - outputs["cpu"]).abs().max().item(), 1e-5)
                for parameter, triton_grad, torch_grad in zip(("points", "colors"), grads["cuda"], grads["cpu"]):
                    norm = triton_grad.norm().item()
                    if norm > 0:
                        self.assertLess((triton_grad.cpu() - torch_grad).norm().item() / norm, 1e-3, parameter)


if __name__ == "__main__":
    unittest.main()
