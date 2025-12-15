# -*- coding: utf-8 -*-
"""
Simple Mandelbulb 3D viewer with PyQt5.

Controls:
- Left-click drag: orbit the camera (yaw/pitch).
- Mouse wheel: zoom in/out.
- "Render" button: recompute the image.

Note: ray marching runs on the CPU; use moderate resolutions (e.g. 400x300)
to keep render times reasonable.
"""

import sys
import math
import numpy as np

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPoint
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


# ---------------------------------------------------------------------------
# Mandelbulb math and ray marching
# ---------------------------------------------------------------------------


def mandelbulb_de(p, power=8, max_iter=20):
    """Mandelbulb distance estimator in R^3."""
    z = p.copy()
    dr = 1.0
    r = np.linalg.norm(z)

    for _ in range(max_iter):
        if r > 2.0:
            break
        # Convert to spherical coordinates
        theta = math.acos(max(min(z[2] / (r + 1e-12), 1.0), -1.0))
        phi = math.atan2(z[1], z[0])
        zr = r ** power

        # Accumulate radial derivative
        dr = zr / (r + 1e-12) * power * dr + 1.0

        # Rotation and scaling
        theta *= power
        phi *= power
        z = zr * np.array(
            [
                math.sin(theta) * math.cos(phi),
                math.sin(theta) * math.sin(phi),
                math.cos(theta),
            ]
        )
        z += p
        r = np.linalg.norm(z)

    return 0.5 * math.log(r + 1e-12) * r / (dr + 1e-12)


def estimate_normal(p, de_func, eps=1e-4):
    """Numerical gradient for an approximate normal."""
    axes = np.eye(3) * eps
    dx = de_func(p + axes[0]) - de_func(p - axes[0])
    dy = de_func(p + axes[1]) - de_func(p - axes[1])
    dz = de_func(p + axes[2]) - de_func(p - axes[2])
    n = np.array([dx, dy, dz])
    norm = np.linalg.norm(n) + 1e-12
    return n / norm


def ray_march(origin, direction, de_func, max_steps=64, max_dist=8.0, hit_eps=1e-3):
    """Ray marching using a distance estimator. Returns (hit, t, steps)."""
    t = 0.0
    for step in range(max_steps):
        pos = origin + direction * t
        dist = de_func(pos)
        if dist < hit_eps:
            return True, t, step
        t += dist
        if t > max_dist:
            break
    return False, t, max_steps


# ---------------------------------------------------------------------------
# Hilo de render
# ---------------------------------------------------------------------------


class RenderThread(QThread):
    rendered = pyqtSignal(np.ndarray)

    def __init__(self, width, height, camera_pos, forward, right, up, power, max_steps):
        super().__init__()
        self.width = width
        self.height = height
        self.camera_pos = camera_pos
        self.forward = forward
        self.right = right
        self.up = up
        self.power = power
        self.max_steps = max_steps

    def run(self):
        img = self.render_image()
        self.rendered.emit(img)

    def render_image(self):
        w, h = self.width, self.height
        aspect = w / h
        fov = math.radians(60)
        scale = math.tan(fov * 0.5)

        img = np.zeros((h, w, 3), dtype=np.uint8)
        light_dir = np.array([0.6, 0.8, 0.3], dtype=np.float64)
        light_dir /= np.linalg.norm(light_dir) + 1e-12

        def de_func(point):
            return mandelbulb_de(point, power=self.power)

        for y in range(h):
            ndc_y = 1.0 - (2.0 * (y + 0.5) / h)
            for x in range(w):
                ndc_x = 2.0 * (x + 0.5) / w - 1.0
                dir_vec = (
                    self.forward
                    + ndc_x * aspect * scale * self.right
                    + ndc_y * scale * self.up
                )
                dir_vec /= np.linalg.norm(dir_vec) + 1e-12

                hit, t, steps = ray_march(
                    self.camera_pos, dir_vec, de_func, max_steps=self.max_steps
                )

                if hit:
                    pos = self.camera_pos + dir_vec * t
                    normal = estimate_normal(pos, de_func)
                    diffuse = max(np.dot(normal, light_dir), 0.0)
                    ambient = 0.15
                    shade = ambient + diffuse * 0.85
                    # Simple palette based on steps used
                    col = np.array(
                        [
                            80 + 175 * shade,
                            60 + 160 * shade,
                            120 + 135 * shade,
                        ]
                    )
                    # Slightly attenuate by step count to bring out detail
                    falloff = 1.0 - 0.5 * (steps / self.max_steps)
                    col = np.clip(col * falloff, 0, 255)
                    img[y, x] = col.astype(np.uint8)
                else:
                    # Fondo suave
                    t_norm = min(t / 8.0, 1.0)
                    sky = np.array([30, 25, 55]) * (1 - t_norm) + np.array(
                        [5, 10, 20]
                    ) * t_norm
                    img[y, x] = sky.astype(np.uint8)

        return img


# ---------------------------------------------------------------------------
# Viewer widget
# ---------------------------------------------------------------------------


class MandelbulbWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.qimage = None
        self.img_array = None

        # Orbit-style camera
        self.distance = 4.0
        self.yaw = 0.0
        self.pitch = 0.2

        # Fractal parameters
        self.power = 8
        self.max_steps = 64

        # Interaction
        self.dragging = False
        self.last_pos = QPoint()

        self.setMinimumSize(320, 240)
        self.start_render()

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.qimage is None:
            painter.fillRect(self.rect(), Qt.black)
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "Rendering...")
        else:
            painter.drawImage(0, 0, self.qimage)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.start_render()

    # -------------------
    # Interaction
    # -------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.last_pos = event.pos()

    def mouseMoveEvent(self, event):
        if self.dragging:
            delta = event.pos() - self.last_pos
            self.last_pos = event.pos()
            self.yaw += delta.x() * 0.01
            self.pitch += delta.y() * 0.01
            self.pitch = max(-1.3, min(1.3, self.pitch))
            self.start_render()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = False

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        self.distance *= 0.9 ** steps
        self.distance = max(1.2, min(12.0, self.distance))
        self.start_render()

    # -------------------
    # Render
    # -------------------
    def start_render(self):
        if hasattr(self, "render_thread") and self.render_thread.isRunning():
            self.render_thread.requestInterruption()
            self.render_thread.wait()

        w = max(1, self.width())
        h = max(1, self.height())
        cam_pos, forward, right, up = self.camera_vectors()

        self.render_thread = RenderThread(
            w, h, cam_pos, forward, right, up, self.power, self.max_steps
        )
        self.render_thread.rendered.connect(self.on_render_finished)
        self.render_thread.start()
        self.qimage = None
        self.update()

    def camera_vectors(self):
        # Camera in spherical coordinates
        cx = self.distance * math.cos(self.pitch) * math.cos(self.yaw)
        cy = self.distance * math.sin(self.pitch)
        cz = self.distance * math.cos(self.pitch) * math.sin(self.yaw)
        cam_pos = np.array([cx, cy, cz], dtype=np.float64)

        forward = -cam_pos
        forward /= np.linalg.norm(forward) + 1e-12
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(right, forward)
        up /= np.linalg.norm(up) + 1e-12
        return cam_pos, forward, right, up

    def on_render_finished(self, img_array):
        if self.render_thread.isInterruptionRequested():
            return
        self.img_array = img_array
        h, w, _ = img_array.shape
        bytes_per_line = 3 * w
        self.qimage = QImage(
            img_array.data, w, h, bytes_per_line, QImage.Format_RGB888
        )
        self.update()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mandelbulb 3D Viewer (PyQt5)")

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        self.viewer = MandelbulbWidget()
        layout.addWidget(self.viewer, stretch=1)

        controls = QHBoxLayout()
        layout.addLayout(controls)

        self.btn_render = QPushButton("Render")
        self.btn_render.clicked.connect(self.viewer.start_render)
        controls.addWidget(self.btn_render)

        controls.addWidget(QLabel("Power:"))
        self.slider_power = QSlider(Qt.Horizontal)
        self.slider_power.setRange(2, 12)
        self.slider_power.setValue(self.viewer.power)
        self.slider_power.valueChanged.connect(self.on_power_change)
        controls.addWidget(self.slider_power)

        controls.addWidget(QLabel("Max steps:"))
        self.slider_steps = QSlider(Qt.Horizontal)
        self.slider_steps.setRange(24, 128)
        self.slider_steps.setValue(self.viewer.max_steps)
        self.slider_steps.valueChanged.connect(self.on_steps_change)
        controls.addWidget(self.slider_steps)

        controls.addStretch(1)

    def on_power_change(self, value):
        self.viewer.power = max(2, int(value))
        self.viewer.start_render()

    def on_steps_change(self, value):
        self.viewer.max_steps = max(8, int(value))
        self.viewer.start_render()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1000, 720)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
