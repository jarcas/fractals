# Fractals

Two small desktop viewers written in Python + PyQt5:

- `fractal_viewer.py`: interactive 2D fractal viewer (Mandelbrot/Julia/Burning Ship/Tricorn/Multibrot/Phoenix/Newton + Animated Julia).
- `fractal_3d_viewer.py`: simple 3D Mandelbulb viewer (CPU ray marching).

## Requirements

- Python 3.x
- Install dependencies via `requirements.txt`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

2D viewer:

```bash
python fractal_viewer.py
```

3D viewer:

```bash
python fractal_3d_viewer.py
```

## Controls

### `fractal_viewer.py` (2D)

- Drag with the left mouse button to draw a rectangle and zoom into that region.
- Use **Reset view** to return to the default bounds for the selected fractal.
- Use **Parameters...** to edit Julia `c`, Multibrot `p`, and Phoenix `p`.
- Select **Animated Julia** to start/stop the animation automatically.

### `fractal_3d_viewer.py` (3D Mandelbulb)

- Left-click drag: orbit the camera (yaw/pitch).
- Mouse wheel: zoom in/out.
- **Render**: recompute the image.

Notes:

- Rendering is CPU-only; use moderate window sizes/resolutions for reasonable render times.
