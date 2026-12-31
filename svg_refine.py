"""Fit a VTracer SVG to a raster image by gradient descent, in the spirit of LIVE.

Every filled path (captured through CairoSVG, see svg_scene) is rasterized by a
differentiable rasterizer: per pixel, the distance to each path's flattened
outline and its winding number give an anti-aliased coverage, and paths are
composited source-over in paint order. Triton kernels compute it on CUDA;
elsewhere PyTorch computes the same values and gradients from the pixels near
each outline. Adam then moves the Bezier control points and adjusts the fill
colors to match the image. As in LIVE (Ma et al., CVPR 2022), new paths can be
added one at a time on top, where the error remains largest, each followed by
a joint optimization of all paths.
"""
from __future__ import annotations

import math
from io import BytesIO

import numpy as np
import torch
import torch.nn.functional as F
import vtracer
from PIL import Image
from scipy import ndimage, sparse

from .svg_scene import Shape, capture_svg, scene_to_svg

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

TILE = 16
# Outside a path's padded bounding box: distance of a pixel that no outline reaches.
FAR = 1.0e4
# Flattening: samples per cubic segment, about one edge per 2 px of control polygon.
SAMPLE_COUNTS = (1, 2, 4, 8, 16)
POINT_LR, COLOR_LR = 0.25, 0.01
# Longest side of the raster the paths are fitted on, in pixels; the refined
# SVG is written in these units.
RESOLUTION = 512
# New paths start from connected regions of one quantized target color
# (LEVELS per channel) whose summed RGB error exceeds SEED_ERROR.
SEED_ERROR = 0.1
LEVELS = 4
MIN_SEED_PIXELS = 16

if triton is not None:
    @triton.jit
    def _coverage_forward(edges, offsets, boxes, cover, dist, index, H, W, tiles_x, FAR: tl.constexpr, TILE: tl.constexpr):
        """Box-filtered coverage of each pixel by one path (nonzero winding),
        its signed distance to the outline (positive inside) and the nearest
        edge, which its gradient goes to."""
        tile = tl.program_id(0)
        layer = tl.program_id(1)
        i = tl.arange(0, TILE * TILE)
        tx = (tile % tiles_x) * TILE
        ty = (tile // tiles_x) * TILE
        x = tx + i % TILE
        y = ty + i // TILE
        valid = (x < W) & (y < H)
        out = layer * H * W + y * W + x
        px = x.to(tl.float32) + 0.5
        py = y.to(tl.float32) + 0.5
        best = tl.full((TILE * TILE,), 3.0e38, tl.float32)
        closest = tl.full((TILE * TILE,), -1, tl.int32)
        winding = tl.zeros((TILE * TILE,), tl.int32)
        covered = tl.zeros((TILE * TILE,), tl.float32)
        signed = tl.zeros((TILE * TILE,), tl.float32) - FAR
        if ((tx + TILE >= tl.load(boxes + layer * 4)) & (tx <= tl.load(boxes + layer * 4 + 2))
                & (ty + TILE >= tl.load(boxes + layer * 4 + 1)) & (ty <= tl.load(boxes + layer * 4 + 3))):
            for e in range(tl.load(offsets + layer), tl.load(offsets + layer + 1)):
                ax = tl.load(edges + e * 4)
                ay = tl.load(edges + e * 4 + 1)
                by = tl.load(edges + e * 4 + 3)
                dx = tl.load(edges + e * 4 + 2) - ax
                dy = by - ay
                rx = px - ax
                ry = py - ay
                t = tl.minimum(tl.maximum((rx * dx + ry * dy) / tl.maximum(dx * dx + dy * dy, 1e-12), 0.0), 1.0)
                qx = rx - t * dx
                qy = ry - t * dy
                d2 = qx * qx + qy * qy
                closer = d2 < best
                best = tl.where(closer, d2, best)
                closest = tl.where(closer, e, closest)
                cross = dx * ry - rx * dy
                winding += ((ay <= py) & (by > py) & (cross > 0)).to(tl.int32)
                winding -= ((ay > py) & (by <= py) & (cross < 0)).to(tl.int32)
            d = tl.sqrt(best)
            signed = tl.where(winding != 0, d, -d)
            covered = tl.minimum(tl.maximum(signed + 0.5, 0.0), 1.0)
        tl.store(cover + out, covered, mask=valid)
        tl.store(dist + out, signed, mask=valid)
        tl.store(index + out, closest, mask=valid)

    @triton.jit
    def _coverage_backward(edges, dist, index, grad_cover, grad_edges, H, W, tiles_x, TILE: tl.constexpr):
        tile = tl.program_id(0)
        layer = tl.program_id(1)
        i = tl.arange(0, TILE * TILE)
        x = (tile % tiles_x) * TILE + i % TILE
        y = (tile // tiles_x) * TILE + i // TILE
        valid = (x < W) & (y < H)
        out = layer * H * W + y * W + x
        e = tl.load(index + out, mask=valid, other=-1)
        g = tl.load(grad_cover + out, mask=valid, other=0.0)
        m = (e >= 0) & (g != 0)
        ax = tl.load(edges + e * 4, mask=m, other=0.0)
        ay = tl.load(edges + e * 4 + 1, mask=m, other=0.0)
        dx = tl.load(edges + e * 4 + 2, mask=m, other=1.0) - ax
        dy = tl.load(edges + e * 4 + 3, mask=m, other=1.0) - ay
        rx = x.to(tl.float32) + 0.5 - ax
        ry = y.to(tl.float32) + 0.5 - ay
        t = tl.minimum(tl.maximum((rx * dx + ry * dy) / tl.maximum(dx * dx + dy * dy, 1e-12), 0.0), 1.0)
        # The box filter's derivative is 1 within half a pixel of an outline,
        # hence 0 at every pixel center when outlines lie on the pixel grid.
        # Back-propagate the 2 px tent filter's instead: same total along a
        # straight outline, never zero next to it.
        signed = tl.load(dist + out, mask=m, other=0.0)
        g_d = tl.where(signed >= 0, g, -g) * tl.maximum(1 - tl.abs(signed), 0.0)
        qx = t * dx - rx
        qy = t * dy - ry
        scale = g_d / tl.maximum(tl.sqrt(qx * qx + qy * qy), 1e-6)
        tl.atomic_add(grad_edges + e * 4, scale * qx * (1 - t), mask=m)
        tl.atomic_add(grad_edges + e * 4 + 1, scale * qy * (1 - t), mask=m)
        tl.atomic_add(grad_edges + e * 4 + 2, scale * qx * t, mask=m)
        tl.atomic_add(grad_edges + e * 4 + 3, scale * qy * t, mask=m)

    @triton.jit
    def _composite_forward(alpha, colors, out, N, HW, BLOCK: tl.constexpr):
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = p < HW
        r = tl.zeros((BLOCK,), tl.float32) + 1.0
        g = r
        b = r
        for n in range(N):
            a = tl.load(alpha + n * HW + p, mask=m, other=0.0)
            r += a * (tl.load(colors + n * 3) - r)
            g += a * (tl.load(colors + n * 3 + 1) - g)
            b += a * (tl.load(colors + n * 3 + 2) - b)
        tl.store(out + p, r, mask=m)
        tl.store(out + HW + p, g, mask=m)
        tl.store(out + 2 * HW + p, b, mask=m)

    @triton.jit
    def _composite_backward(alpha, colors, grad_out, weight, grad_alpha, N, HW, BLOCK: tl.constexpr):
        """Gradients of source-over compositing: `weight` first holds the transmittance
        of the paths above each path, then the path's visible alpha."""
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = p < HW
        gr = tl.load(grad_out + p, mask=m, other=0.0)
        gg = tl.load(grad_out + HW + p, mask=m, other=0.0)
        gb = tl.load(grad_out + 2 * HW + p, mask=m, other=0.0)
        above = tl.zeros((BLOCK,), tl.float32) + 1.0
        for k in range(N):
            n = N - 1 - k
            tl.store(weight + n * HW + p, above, mask=m)
            above *= 1 - tl.load(alpha + n * HW + p, mask=m, other=0.0)
        r = tl.zeros((BLOCK,), tl.float32) + 1.0
        g = r
        b = r
        for n in range(N):
            a = tl.load(alpha + n * HW + p, mask=m, other=0.0)
            above = tl.load(weight + n * HW + p, mask=m, other=0.0)
            cr = tl.load(colors + n * 3)
            cg = tl.load(colors + n * 3 + 1)
            cb = tl.load(colors + n * 3 + 2)
            tl.store(grad_alpha + n * HW + p, above * (gr * (cr - r) + gg * (cg - g) + gb * (cb - b)), mask=m)
            tl.store(weight + n * HW + p, a * above, mask=m)
            r += a * (cr - r)
            g += a * (cg - g)
            b += a * (cb - b)


class _LayerCoverage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, offsets, boxes, height, width):
        layers = len(boxes)
        cover = torch.empty((layers, height, width), device=edges.device)
        dist = torch.empty_like(cover)
        index = torch.empty((layers, height, width), device=edges.device, dtype=torch.int32)
        tiles_x = triton.cdiv(width, TILE)
        _coverage_forward[(tiles_x * triton.cdiv(height, TILE), layers)](edges, offsets, boxes, cover, dist, index, height, width, tiles_x, FAR=FAR, TILE=TILE)
        ctx.save_for_backward(edges, dist, index)
        return cover

    @staticmethod
    def backward(ctx, grad_cover):
        edges, dist, index = ctx.saved_tensors
        layers, height, width = dist.shape
        grad_edges = torch.zeros_like(edges)
        tiles_x = triton.cdiv(width, TILE)
        _coverage_backward[(tiles_x * triton.cdiv(height, TILE), layers)](edges, dist, index, grad_cover.contiguous(), grad_edges, height, width, tiles_x, TILE=TILE)
        return grad_edges, None, None, None, None


class _Flatten(torch.autograd.Function):
    """Product with a constant sparse matrix, whose transpose is prebuilt for the backward."""

    @staticmethod
    def forward(ctx, points, matrix, transposed):
        ctx.transposed = transposed
        return matrix @ points

    @staticmethod
    def backward(ctx, grad):
        return ctx.transposed @ grad, None, None


class _Composite(torch.autograd.Function):
    """Source-over of solid-color paths with per-pixel alpha onto white, the
    background the target image is composited on."""

    @staticmethod
    def forward(ctx, alpha, colors):
        layers, height, width = alpha.shape
        out = torch.empty((3, height, width), device=alpha.device)
        _composite_forward[(triton.cdiv(height * width, 256),)](alpha, colors, out, layers, height * width, BLOCK=256)
        ctx.save_for_backward(alpha, colors)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        alpha, colors = ctx.saved_tensors
        layers, height, width = alpha.shape
        weight = torch.empty_like(alpha)
        grad_alpha = torch.empty_like(alpha)
        grad_out = grad_out.contiguous()
        _composite_backward[(triton.cdiv(height * width, 256),)](alpha, colors, grad_out, weight, grad_alpha, layers, height * width, BLOCK=256)
        return grad_alpha, weight.view(layers, -1) @ grad_out.view(3, -1).T


def _near_pixels(edges, height, width):
    """(edge, y, x) of every pixel whose center lies in an edge's bounding box grown by one pixel."""
    start = (torch.minimum(edges[:, :2], edges[:, 2:]) - 1.5).ceil().long().clamp(min=0)
    stop = (torch.maximum(edges[:, :2], edges[:, 2:]) + 0.5).floor().long() + 1
    stop[:, 0].clamp_(max=width)
    stop[:, 1].clamp_(max=height)
    size = (stop - start).clamp(min=0)
    counts = size[:, 0] * size[:, 1]
    edge = torch.repeat_interleave(torch.arange(len(edges), device=edges.device), counts)
    local = torch.arange(len(edge), device=edges.device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
    return edge, start[edge, 1] + local // size[edge, 0], start[edge, 0] + local % size[edge, 0]


def _first_by_rank(key, *ranks):
    """Mask of the one pair per key with the lexicographically smallest ranks."""
    group = torch.unique(key, return_inverse=True)[1]
    keep = torch.ones_like(key, dtype=torch.bool)
    for rank in ranks:
        top = torch.finfo(rank.dtype).max if rank.is_floating_point() else torch.iinfo(rank.dtype).max
        rank = rank.masked_fill(~keep, top)
        keep &= rank == torch.full((len(key),), top, dtype=rank.dtype, device=key.device).scatter_reduce(0, group, rank, "amin")[group]
    return keep


def _winding(edges, edge_layer, layers, height, width):
    """Winding number of every pixel center per path: each edge crossing a
    pixel row counts for the pixels left of the crossing, +1 upward, -1 downward."""
    ax, ay, bx, by = edges.unbind(1)
    first = (torch.minimum(ay, by) - 0.5).ceil().long().clamp(0, height)
    counts = ((torch.maximum(ay, by) - 0.5).ceil().long().clamp(0, height) - first).clamp(min=0)
    edge = torch.repeat_interleave(torch.arange(len(edges), device=edges.device), counts)
    row = first[edge] + torch.arange(len(edge), device=edges.device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
    cross = ax[edge] + (row + 0.5 - ay[edge]) * (bx[edge] - ax[edge]) / (by[edge] - ay[edge])
    sign = torch.where(by[edge] > ay[edge], 1, -1).int()
    base = (edge_layer[edge] * height + row) * (width + 1)
    steps = torch.zeros(layers * height * (width + 1), dtype=torch.int32, device=edges.device)
    steps.index_add_(0, base, sign)
    steps.index_add_(0, base + (cross - 0.5).ceil().long().clamp(0, width), -sign)
    return steps.view(layers, height, width + 1).cumsum(2, dtype=torch.int32)[..., :width]


class _NearCoverage(torch.autograd.Function):
    """_LayerCoverage's coverage and gradients in PyTorch, for the CPU and other
    devices. Only pixels near an outline need distances: coverage is the inside
    test beyond half a pixel, and its gradient vanishes beyond one."""

    @staticmethod
    def forward(ctx, edges, edge_layer, layers, height, width):
        inside = (_winding(edges, edge_layer, layers, height, width) != 0).view(-1)
        cover = inside.to(edges.dtype)
        e, y, x = _near_pixels(edges, height, width)
        ax, ay, bx, by = edges[e].unbind(1)
        dx, dy, rx, ry = bx - ax, by - ay, x + 0.5 - ax, y + 0.5 - ay
        t = ((rx * dx + ry * dy) / (dx * dx + dy * dy).clamp(min=1e-12)).clamp(0, 1)
        d2 = (rx - t * dx).square() + (ry - t * dy).square()
        key = (edge_layer[e] * height + y) * width + x
        nearest = _first_by_rank(key, d2, e)
        key, e = key[nearest], e[nearest]
        signed = torch.where(inside[key], d2[nearest].sqrt(), -d2[nearest].sqrt())
        cover[key] = (signed + 0.5).clamp(0, 1)
        ctx.save_for_backward(edges, key, e, signed)
        ctx.size = height, width
        return cover.view(layers, height, width)

    @staticmethod
    def backward(ctx, grad_cover):
        edges, key, edge, signed = ctx.saved_tensors
        height, width = ctx.size
        g = grad_cover.reshape(-1)[key]
        ax, ay, bx, by = edges[edge].unbind(1)
        dx, dy, rx, ry = bx - ax, by - ay, key % width + 0.5 - ax, key // width % height + 0.5 - ay
        t = ((rx * dx + ry * dy) / (dx * dx + dy * dy).clamp(min=1e-12)).clamp(0, 1)
        # The 2 px tent filter's derivative, as in _coverage_backward.
        g_d = torch.where(signed >= 0, g, -g) * (1 - signed.abs()).clamp(min=0)
        qx, qy = t * dx - rx, t * dy - ry
        scale = g_d / (qx * qx + qy * qy).sqrt().clamp(min=1e-6)
        grad_edges = torch.zeros_like(edges)
        grad_edges.index_add_(0, edge, torch.stack([scale * qx * (1 - t), scale * qy * (1 - t), scale * qx * t, scale * qy * t], 1))
        return grad_edges, None, None, None, None


class _TorchComposite(torch.autograd.Function):
    """_Composite in PyTorch, one layer at a time like the kernels: no buffer
    of all layers in the forward pass, one for the transmittances in the backward."""

    @staticmethod
    def forward(ctx, alpha, colors):
        layers, height, width = alpha.shape
        alpha = alpha.reshape(layers, -1)
        out = alpha.new_ones(3, height * width)
        for layer in range(layers):
            out.lerp_(colors[layer][:, None], alpha[layer])
        ctx.save_for_backward(alpha, colors)
        ctx.size = height, width
        return out.view(3, height, width)

    @staticmethod
    def backward(ctx, grad_out):
        alpha, colors = ctx.saved_tensors
        grad_out = grad_out.reshape(3, -1)
        # Transmittance of the layers above each layer, built from the top.
        above = torch.empty_like(alpha)
        through = torch.ones_like(alpha[0])
        for layer in range(len(alpha) - 1, -1, -1):
            above[layer] = through
            through = through * (1 - alpha[layer])
        toward = colors @ grad_out
        # grad_out . composite below each layer, built bottom-up from white.
        below = grad_out.sum(0)
        grad_alpha = torch.empty_like(alpha)
        grad_colors = torch.empty_like(colors)
        for layer in range(len(alpha)):
            torch.mul(above[layer], toward[layer] - below, out=grad_alpha[layer])
            grad_colors[layer] = grad_out @ (alpha[layer] * above[layer])
            below = torch.lerp(below, toward[layer], alpha[layer])
        return grad_alpha.view(-1, *ctx.size), grad_colors


class _Plan:
    """Flattening plan of a scene: which control points make which polyline
    vertices, and which vertex pairs are the edges of each path."""

    def __init__(self, scene, device):
        self.triton = triton is not None and torch.device(device).type == "cuda"
        # Each polyline vertex is a fixed Bernstein combination of 4 control points
        # (a subpath's endpoint is its last control point). Each subpath is a
        # ring: every vertex starts an edge to the next one.
        controls, line_starts, columns, weights, edge_ends, offsets = [], [], [], [], [], [0]
        base = vertex = 0
        for shape in scene.shapes:
            for subpath, straight in zip(shape.subpaths, shape.lines):
                controls.append(subpath)
                line_starts.append(base + 3 * np.flatnonzero(straight))
                lengths = np.linalg.norm(np.diff(subpath, axis=0), axis=1).reshape(-1, 3).sum(1)
                counts = np.asarray(SAMPLE_COUNTS)[np.minimum(np.searchsorted(2 * np.asarray(SAMPLE_COUNTS), lengths), len(SAMPLE_COUNTS) - 1)]
                segment = np.repeat(np.arange(len(counts)), counts)
                t = (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)) / counts[segment]
                columns += [base + 3 * segment[:, None] + np.arange(4), np.full((1, 4), base + len(subpath) - 1)]
                weights += [np.stack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3], 1), np.array([[1.0, 0, 0, 0]])]
                edge_ends.append(np.roll(np.arange(vertex, vertex + counts.sum() + 1), -1))
                vertex += counts.sum() + 1
                base += len(subpath)
            offsets.append(vertex)
        points = np.concatenate(controls)
        columns, weights = np.concatenate(columns), np.concatenate(weights)
        # The control points of a straight segment stay at 1/3 and 2/3 of its
        # endpoints: only the other points are parameters, so it stays straight.
        starts = np.concatenate(line_starts)
        free = np.ones(len(points), bool)
        free[starts + 1] = free[starts + 2] = False
        index = np.cumsum(free) - 1
        dependent = np.concatenate([starts + 1, starts + 1, starts + 2, starts + 2])
        rows = np.concatenate([np.flatnonzero(free), dependent])
        cols = np.concatenate([index[free], index[starts], index[starts + 3], index[starts], index[starts + 3]])
        values = np.concatenate([np.ones(free.sum()), np.full(len(starts), 2 / 3), np.full(len(starts), 1 / 3), np.full(len(starts), 1 / 3), np.full(len(starts), 2 / 3)])
        self.expand = sparse.csr_matrix((values, (rows, cols)), shape=(len(points), free.sum()))
        self.points = torch.from_numpy(points[free]).to(device)
        # Edge endpoints as one constant sparse matrix over the free control points.
        ids = np.concatenate([np.arange(vertex)] + edge_ends)
        flatten = (sparse.csr_matrix((weights[ids].reshape(-1), (np.repeat(np.arange(len(ids)), 4), columns[ids].reshape(-1))), shape=(len(ids), len(points))) @ self.expand).tocoo()
        values = torch.from_numpy(flatten.data).float()
        self.flatten = torch.sparse_coo_tensor(np.stack([flatten.row, flatten.col]), values, flatten.shape, check_invariants=True).coalesce().to(device)
        self.flatten_t = torch.sparse_coo_tensor(np.stack([flatten.col, flatten.row]), values, flatten.shape[::-1], check_invariants=True).coalesce().to(device)
        self.layers = len(scene.shapes)
        self.offsets = torch.tensor(offsets, device=device, dtype=torch.int32)
        self.edge_layer = torch.from_numpy(np.repeat(np.arange(self.layers), np.diff(offsets))).to(device)
        self.colors = torch.tensor([shape.fill for shape in scene.shapes], device=device, dtype=torch.float32)
        self.size = (scene.height, scene.width)

    def coverage(self, points):
        edges = _Flatten.apply(points, self.flatten, self.flatten_t).view(2, -1, 2).transpose(0, 1).reshape(-1, 4)
        if not self.triton:
            return _NearCoverage.apply(edges, self.edge_layer, self.layers, *self.size)
        ends = edges.detach().view(-1, 2, 2)
        layer = self.edge_layer[:, None].expand(-1, 2)
        boxes = torch.cat([
            torch.full((self.layers, 2), FAR, device=edges.device).scatter_reduce(0, layer, ends.amin(1), "amin") - 1,
            torch.full((self.layers, 2), -FAR, device=edges.device).scatter_reduce(0, layer, ends.amax(1), "amax") + 1,
        ], 1)
        return _LayerCoverage.apply(edges, self.offsets, boxes, *self.size)

    def render(self, points, colors):
        return (_Composite if self.triton else _TorchComposite).apply(self.coverage(points), colors)

    def write_back(self, scene, points, colors):
        points = (self.expand @ points.detach().cpu().numpy()).astype(np.float32)
        base = 0
        for shape, color in zip(scene.shapes, colors.detach().cpu().tolist()):
            for i, subpath in enumerate(shape.subpaths):
                shape.subpaths[i] = points[base:base + len(subpath)].copy()
                base += len(subpath)
            shape.fill = tuple(color)


def _optimize(scene, target, steps, progress):
    """Adam on all control points and colors; keeps the best step."""
    plan = _Plan(scene, target.device)
    points = plan.points.clone().requires_grad_()
    colors = plan.colors.clone().requires_grad_()
    optimizer = torch.optim.Adam([
        {"params": [points], "lr": POINT_LR},
        {"params": [colors], "lr": COLOR_LR},
    ], fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - 0.9 * step / steps)
    best = [points.detach().clone(), colors.detach().clone()]
    best_loss = torch.full((), math.inf, device=target.device)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        image = plan.render(points, colors)
        loss = (image - target).square().mean()
        loss.backward()
        # Compare the losses on the device: the CPU queues the next steps while
        # the GPU computes, where reading each loss into Python would wait for it.
        improved = loss.detach() < best_loss
        best_loss = torch.minimum(best_loss, loss.detach())
        for kept, current in zip(best, (points, colors)):
            kept.copy_(torch.where(improved, current.detach(), kept))
        optimizer.step()
        schedule.step()
        colors.detach().clamp_(0, 1)
        progress()
    plan.write_back(scene, *best)
    return plan.render(*best).detach()


def _add_path(scene, target, image):
    """New path on top of the scene, traced from the connected region of one
    quantized target color with the largest error, colored like the target
    there. False when no region qualifies."""
    error = (image - target).abs().sum(0).cpu().numpy()
    levels = (target * LEVELS).long().clamp(max=LEVELS - 1)
    codes = ((levels[0] * LEVELS + levels[1]) * LEVELS + levels[2]).cpu().numpy()
    seeds = error > SEED_ERROR
    best_mass, region = 0.0, None
    for code in np.unique(codes[seeds]):
        labels, count = ndimage.label(seeds & (codes == code))
        index = np.arange(1, count + 1)
        masses = np.where(ndimage.sum(seeds, labels, index) >= MIN_SEED_PIXELS, ndimage.sum(error, labels, index), 0)
        if masses.max() > best_mass:
            best_mass, region = masses.max(), labels == np.argmax(masses) + 1
    if region is None:
        return False
    buffer = BytesIO()
    Image.fromarray(np.where(region, 0, 255).astype(np.uint8)).save(buffer, "PNG")
    config = vtracer.Config(clustering="bw", path_precision=3, optimize=2)
    traced = capture_svg(vtracer.convert_bytes(buffer.getvalue(), config=config, format="png"), scene.width, scene.height)
    subpaths = [subpath for shape in traced.shapes for subpath in shape.subpaths]
    if not subpaths:
        return False
    lines = [straight for shape in traced.shapes for straight in shape.lines]
    color = target[:, torch.from_numpy(region).to(target.device)].mean(1).tolist()
    scene.shapes.append(Shape(subpaths, lines, tuple(color)))
    return True


def refine_svg(markup, image, steps, new_paths, progress=lambda: None, resolution=RESOLUTION):
    """Fit `markup`, a VTracer SVG, to `image` ([H,W,3|4] floats in [0,1]) at
    `resolution` pixels on the longest side, adding up to `new_paths` paths.
    Runs on the image's CUDA device, otherwise on the CPU."""
    if image.device.type != "cuda":
        image = image.cpu()
    height, width = image.shape[:2]
    scale = resolution / max(height, width)
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    scene = capture_svg(markup, size[1], size[0])
    with torch.inference_mode(False), torch.enable_grad():
        rgb = image[..., :3] * image[..., 3:] + (1 - image[..., 3:]) if image.shape[-1] == 4 else image
        target = F.interpolate(rgb.permute(2, 0, 1)[None].float(), size=size, mode="bilinear", antialias=True)[0].clamp(0, 1)
        rendered = _optimize(scene, target, steps, progress) if scene.shapes else torch.ones_like(target)
        for _ in range(new_paths):
            if not _add_path(scene, target, rendered):
                break
            rendered = _optimize(scene, target, steps, progress)
    return scene_to_svg(scene)
