# ComfyUI-VTracer

Convert images to SVG in ComfyUI with VTracer. A LIVE-style refine then fits the traced paths to the image by gradient descent and adds paths where the SVG still differs from it.

## Install

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/StefanoBalocco/ComfyUI-VTracer.git
# Install with ComfyUI's own Python interpreter:
python -m pip install -r ComfyUI-VTracer/requirements.txt
```

The extension runs on ComfyUI's PyTorch. With Triton installed for the same CUDA stack, refine uses Triton kernels. CairoSVG loads the Cairo library installed on the system.

## Node

**Image to SVG (VTracer)** appears under `image`. It converts a ComfyUI `IMAGE` batch into a ComfyUI SVG batch, one document per input image, in order. ComfyUI's **Save SVG** node saves the results.

```text
Load Image ─> Image to SVG (VTracer) ─> Save SVG
```

- `refine_steps` (default 100): the number of gradient steps in each refine round; 0 turns refine off. See Refine.
- `refine_paths` (default on): adds paths where the SVG still differs most from the image. See Refine.

The advanced inputs set VTracer's tracing, starting at VTracer's defaults:

- `clustering` (`color-cluster`): `color-cluster` traces the colors, `bw` traces a black-and-white version of the image, and `watershed` splits the image into regions.
- `mode` (`spline`): `spline` fits curves, `polygon` fits straight edges, `none` follows the pixel outlines, and `lineart` traces black strokes with binary clustering.
- `filter_speckle` (4): discards patches smaller than this many pixels.
- `color_precision` (6, range 1-8): the number of significant bits in each RGB channel.
- `layer_difference` (16): sets the color difference between gradient layers.
- `corner_threshold` (60): sets the minimum angle of a corner, in degrees.
- `length_threshold` (4, range 3.5-10): subdivides curves until every segment is shorter than this length.
- `splice_threshold` (45): sets the minimum angle displacement that splices a spline, in degrees.
- `path_precision` (2, range 0-8): sets the number of decimals of the path coordinates.
- `binary_threshold` (128): sets the cutoff for binary tracing, where darker pixels become foreground. Enabled when `clustering` is `bw` or `mode` is `lineart`.

With refine off, the node returns VTracer's SVG with coordinates rounded to `path_precision` decimals. The progress bar advances with each traced image and each refine step.

## Refine

Refine fits the SVG to the input image, as LIVE (Ma et al., CVPR 2022) does. CairoSVG reads VTracer's paths as cubic Bézier curves. A differentiable rasterizer renders them at 512 px on the longest side: Triton kernels on a CUDA GPU, PyTorch on the CPU and other devices, with the same coverage and gradients. Adam moves the control points and adjusts the fill colors to minimize the squared error against the input image composited on white. Straight segments, which the `polygon` and `none` modes produce, stay straight: only their endpoints move, and they are written back as straight segments. Refine fits filled paths; `lineart` output holds strokes and is returned as traced, with refine skipped.

`refine_steps` sets the steps of each round. The first round fits VTracer's paths. With `refine_paths`, each added path starts a further round. As in LIVE, each path goes on top and starts from the largest connected region of one quantized image color that the SVG still renders incorrectly, traced with VTracer. Refine adds paths while such a region of at least 16 pixels exists, up to 16 paths.

The refined SVG holds filled paths in 512 px units, with VTracer's transforms applied to the coordinates. Each path command takes absolute or relative coordinates, whichever is shorter, with up to two decimals.

VTracer traces regions of flat color, so on shaded images the shading makes up most of the remaining error, and added paths cover it. On a 128×96 test image of a red disk and a blue rectangle shaded from left to right, with an RTX 3060:

- 100 steps without added paths take 0.4 s and leave 71% of the trace's squared error;
- the defaults (100 steps, `refine_paths` on) add 16 paths in about 10 s and leave 7%;
- the defaults on 5 CPU threads take about 75 s.

The first refine of a session also compiles the Triton kernels, which takes a few seconds.

With refine on, `corner_threshold` 90, `length_threshold` 8 and `splice_threshold` 60 make the trace 17-20% smaller, and refine brings it to the same error as the default trace.

## Implementation

- `svg_scene.py` records the paths CairoSVG fills as device-space cubic Béziers.
- `svg_refine.py` flattens them with one constant sparse matrix. On CUDA devices with Triton, one kernel computes, per path and pixel, the box-filtered coverage from the distance to the outline and the nonzero winding number, over the tiles inside each path's bounding box; another kernel composites the paths, and gradients flow back through both. On the CPU and other devices, PyTorch computes the same values: the winding number from the edge crossings of each pixel row, and distances for the pixels within reach of each edge.

## Tests

```sh
cd ComfyUI/custom_nodes/ComfyUI-VTracer
python -m unittest discover -s tests -v
```

CI runs the tests on Python 3.12 with CPU PyTorch. Locally, the refine tests also run on CUDA, where they check that the Triton kernels and the PyTorch rasterizer agree.

## License

BSD 3-Clause. See `LICENSE`.

## Technologies

- [VTracer](https://www.visioncortex.org/vtracer/): tracing, and the outlines of added paths.
- [LIVE](https://ma-xu.github.io/LIVE/): the method behind refine and its added paths.
- [CairoSVG](https://cairosvg.org/): reads the traced paths.
