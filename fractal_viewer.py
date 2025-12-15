# -*- coding: utf-8 -*-
"""
Interactive fractal viewer with drag-to-zoom.

UI in English.
Comments and docstrings in English.

Included fractals:
- Mandelbrot
- Julia (fixed c)
- Burning Ship
- Tricorn (Mandelbar)
- Multibrot (configurable p)
- Phoenix
- Newton (z^3 - 1)
- Animated Julia (variable c)
"""

import sys
import numpy as np

from PyQt5.QtCore import Qt, QRect, QPoint, QTimer
from PyQt5.QtGui import QImage, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QMainWindow,
)


# ----------------------------------------------------------------------
# Fractal computation functions
# ----------------------------------------------------------------------


def compute_mandelbrot(xmin, xmax, ymin, ymax, width, height, max_iter):
    """
    Compute the Mandelbrot set in the given region.

    Parameters:
        xmin, xmax, ymin, ymax: bounds in the complex plane.
        width, height: resolution in pixels.
        max_iter: maximum iterations.

    Returns:
        2D integer array with the iteration count at escape
        (or max_iter for points that do not escape).
    """
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymin, ymax, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    C = X + 1j * Y

    Z = np.zeros_like(C, dtype=np.complex128)
    div_time = np.zeros(C.shape, dtype=np.int32)
    mask = np.ones(C.shape, dtype=bool)

    for i in range(max_iter):
        Z[mask] = Z[mask] * Z[mask] + C[mask]
        escaped = np.abs(Z) > 2.0
        just_escaped = escaped & mask
        div_time[just_escaped] = i
        mask &= ~just_escaped
        if not mask.any():
            break

    div_time[mask] = max_iter
    return div_time


def compute_julia(xmin, xmax, ymin, ymax, width, height, max_iter, c):
    """
    Compute a Julia set for the constant c.
    """
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymin, ymax, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    Z = X + 1j * Y

    div_time = np.zeros(Z.shape, dtype=np.int32)
    mask = np.ones(Z.shape, dtype=bool)

    for i in range(max_iter):
        Z[mask] = Z[mask] * Z[mask] + c
        escaped = np.abs(Z) > 2.0
        just_escaped = escaped & mask
        div_time[just_escaped] = i
        mask &= ~just_escaped
        if not mask.any():
            break

    div_time[mask] = max_iter
    return div_time


def compute_burning_ship(xmin, xmax, ymin, ymax, width, height, max_iter):
    """
    Compute the Burning Ship fractal.
    """
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymin, ymax, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    C = X + 1j * Y

    Z = np.zeros_like(C, dtype=np.complex128)
    div_time = np.zeros(Z.shape, dtype=np.int32)
    mask = np.ones(Z.shape, dtype=bool)

    for i in range(max_iter):
        # Burning Ship: use the absolute values of the real and imaginary parts
        Z_real = np.abs(Z.real)
        Z_imag = np.abs(Z.imag)
        Z[mask] = (Z_real[mask] + 1j * Z_imag[mask])**2 + C[mask]

        escaped = np.abs(Z) > 2.0
        just_escaped = escaped & mask
        div_time[just_escaped] = i
        mask &= ~just_escaped
        if not mask.any():
            break

    div_time[mask] = max_iter
    return div_time


def compute_tricorn(xmin, xmax, ymin, ymax, width, height, max_iter):
    """
    Compute the Tricorn (Mandelbar) fractal: z_{n+1} = conj(z_n)^2 + c
    """
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymin, ymax, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    C = X + 1j * Y

    Z = np.zeros_like(C, dtype=np.complex128)
    div_time = np.zeros(Z.shape, dtype=np.int32)
    mask = np.ones(Z.shape, dtype=bool)

    for i in range(max_iter):
        Z[mask] = np.conj(Z[mask])**2 + C[mask]
        escaped = np.abs(Z) > 2.0
        just_escaped = escaped & mask
        div_time[just_escaped] = i
        mask &= ~just_escaped
        if not mask.any():
            break

    div_time[mask] = max_iter
    return div_time


def compute_multibrot(xmin, xmax, ymin, ymax, width, height, max_iter, p):
    """
    Compute a Multibrot fractal with exponent p: z_{n+1} = z_n^p + c
    """
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymin, ymax, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    C = X + 1j * Y

    Z = np.zeros_like(C, dtype=np.complex128)
    div_time = np.zeros(Z.shape, dtype=np.int32)
    mask = np.ones(Z.shape, dtype=bool)

    for i in range(max_iter):
        Z[mask] = Z[mask]**p + C[mask]
        escaped = np.abs(Z) > 2.0
        just_escaped = escaped & mask
        div_time[just_escaped] = i
        mask &= ~just_escaped
        if not mask.any():
            break

    div_time[mask] = max_iter
    return div_time


def compute_phoenix(xmin, xmax, ymin, ymax, width, height, max_iter, p):
    """
    Compute a Phoenix-type fractal.

    Formula:
        z_{n+1} = z_n^2 + c + p * z_{n-1}

    Where:
        c is the complex plane point (as in Mandelbrot).
        p is a (real) parameter.
    """
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymin, ymax, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    C = X + 1j * Y

    Z = np.zeros_like(C, dtype=np.complex128)
    Z_prev = np.zeros_like(C, dtype=np.complex128)

    div_time = np.zeros(Z.shape, dtype=np.int32)
    mask = np.ones(Z.shape, dtype=bool)

    for i in range(max_iter):
        Z_next = Z*Z + C + p * Z_prev
        Z_prev[mask] = Z[mask]
        Z[mask] = Z_next[mask]

        escaped = np.abs(Z) > 2.0
        just_escaped = escaped & mask
        div_time[just_escaped] = i
        mask &= ~just_escaped
        if not mask.any():
            break

    div_time[mask] = max_iter
    return div_time


def compute_newton(xmin, xmax, ymin, ymax, width, height, max_iter, tol=1e-3):
    """
    Compute the Newton fractal for f(z) = z^3 - 1.

    Colored by the number of iterations needed to converge.
    Points that do not converge within max_iter are set to max_iter.

    Parameters:
        xmin, xmax, ymin, ymax: bounds in the complex plane.
        width, height: resolution in pixels.
        max_iter: maximum iterations.
        tol: convergence tolerance.

    Returns:
        2D integer array with the iteration count at convergence
        (or max_iter for points that do not converge).
    """
    # Grid of complex points
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymin, ymax, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    Z = X + 1j * Y

    # Iteration at which each point converges (0 = not assigned yet)
    iters = np.zeros(Z.shape, dtype=np.int32)

    # Mask of points still active (not converged yet)
    active = np.ones(Z.shape, dtype=bool)

    for i in range(1, max_iter + 1):
        # Apply Newton only to the active points
        z_active = Z[active]

        # f(z) = z^3 - 1
        f = z_active**3 - 1.0
        # f'(z) = 3 z^2
        fp = 3.0 * z_active**2

        # Avoid division by zero
        fp_abs = np.abs(fp)
        fp_abs[fp_abs == 0] = 1e-12

        z_new = z_active - f / fp

        # Update Z only at active positions
        Z[active] = z_new

        # Recompute f over the whole grid and check convergence
        f_full = Z**3 - 1.0
        converged_now = active & (np.abs(f_full) < tol)

        # Record the iteration of convergence
        iters[converged_now] = i
        # Those points are no longer active
        active[converged_now] = False

        # If nobody is active anymore, we can stop early
        if not active.any():
            break

    # Points that never converged are marked with max_iter
    iters[iters == 0] = max_iter
    return iters



# ----------------------------------------------------------------------
# Iteration-to-color mapping
# ----------------------------------------------------------------------


def iterations_to_rgb(iterations, max_iter):
    """
    Convert the iteration matrix into an RGB image (np.uint8, HxWx3).

    Defines a simple palette: a blue–violet–yellow gradient.
    """
    height, width = iterations.shape
    img = np.zeros((height, width, 3), dtype=np.uint8)

    norm = iterations.astype(np.float64) / max_iter
    norm = np.sqrt(norm)

    img[..., 0] = np.uint8(255 * norm)          # Red
    img[..., 1] = np.uint8(255 * (norm**0.5))   # Green
    img[..., 2] = np.uint8(255 * (1.0 - norm))  # Blue

    interior = iterations == max_iter
    img[interior] = (0, 0, 0)

    return img


# ----------------------------------------------------------------------
# Fractal widget
# ----------------------------------------------------------------------


class FractalWidget(QWidget):
    """
    Widget that draws the fractal and handles drag-to-zoom interaction.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        # Supported fractal types (must match the combo text)
        self.TIPO_MANDEL = "Mandelbrot"
        self.TIPO_JULIA = "Julia (fixed c)"
        self.TIPO_BURNING = "Burning Ship"
        self.TIPO_TRICORN = "Tricorn (Mandelbar)"
        self.TIPO_MULTIBROT = "Multibrot (configurable p)"
        self.TIPO_PHOENIX = "Phoenix"
        self.TIPO_NEWTON = "Newton (z^3 - 1)"
        self.TIPO_JULIA_ANIM = "Animated Julia"

        # Current fractal type
        self.fractal_type = self.TIPO_MANDEL

        # Initial complex plane bounds
        self.xmin = -2.5
        self.xmax = 1.0
        self.ymin = -1.25
        self.ymax = 1.25

        # Additional parameters
        self.julia_c = complex(-0.8, 0.156)   # Fixed/animated Julia
        self.multibrot_p = 3.0               # Multibrot exponent p
        self.phoenix_p = -0.5                # Phoenix parameter p

        # Base maximum iterations
        self.max_iter_base = 200

        # Current image
        self.qimage = None
        self._img_array = None

        # Drag-to-zoom interaction
        self.dragging = False
        self.drag_start = QPoint()
        self.drag_end = QPoint()

        self.setMouseTracking(True)

    # ---------------------------
    # Public API
    # ---------------------------

    def set_fractal_type(self, fractal_type):
        """
        Change the fractal type and restore the default view.
        """
        self.fractal_type = fractal_type
        self.reset_view()

    def reset_view(self):
        """
        Restore the default view based on the fractal type.
        """
        if self.fractal_type == self.TIPO_MANDEL:
            self.xmin, self.xmax = -2.5, 1.0
            self.ymin, self.ymax = -1.25, 1.25

        elif self.fractal_type == self.TIPO_JULIA:
            self.xmin, self.xmax = -1.5, 1.5
            self.ymin, self.ymax = -1.5, 1.5

        elif self.fractal_type == self.TIPO_BURNING:
            self.xmin, self.xmax = -2.2, 1.2
            self.ymin, self.ymax = -2.5, 1.5

        elif self.fractal_type == self.TIPO_TRICORN:
            self.xmin, self.xmax = -2.5, 1.5
            self.ymin, self.ymax = -2.0, 2.0

        elif self.fractal_type == self.TIPO_MULTIBROT:
            self.xmin, self.xmax = -2.0, 2.0
            self.ymin, self.ymax = -2.0, 2.0

        elif self.fractal_type == self.TIPO_PHOENIX:
            self.xmin, self.xmax = -2.5, 2.5
            self.ymin, self.ymax = -2.5, 2.5

        elif self.fractal_type == self.TIPO_NEWTON:
            self.xmin, self.xmax = -2.0, 2.0
            self.ymin, self.ymax = -2.0, 2.0

        elif self.fractal_type == self.TIPO_JULIA_ANIM:
            self.xmin, self.xmax = -1.5, 1.5
            self.ymin, self.ymax = -1.5, 1.5

        self.compute_fractal()

    # ---------------------------
    # Fractal computation
    # ---------------------------

    def compute_fractal(self):
        """
        Compute the current fractal and create the corresponding QImage.
        Shows a busy cursor while computing.
        """
        width = max(1, self.width())
        height = max(1, self.height())

        if width < 2 or height < 2:
            return

        from PyQt5.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.BusyCursor)

        try:
            # Adjust iteration count based on zoom level
            escala_x = (self.xmax - self.xmin)
            factor_zoom = 3.5 / max(escala_x, 1e-12)
            max_iter = int(self.max_iter_base * max(1, np.log10(factor_zoom + 1)))
            max_iter = max(self.max_iter_base, min(max_iter, 2000))

            fractal_type = self.fractal_type

            if fractal_type == self.TIPO_MANDEL:
                iterations = compute_mandelbrot(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter
                )

            elif fractal_type == self.TIPO_JULIA or fractal_type == self.TIPO_JULIA_ANIM:
                iterations = compute_julia(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter, self.julia_c
                )

            elif fractal_type == self.TIPO_BURNING:
                iterations = compute_burning_ship(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter
                )

            elif fractal_type == self.TIPO_TRICORN:
                iterations = compute_tricorn(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter
                )

            elif fractal_type == self.TIPO_MULTIBROT:
                iterations = compute_multibrot(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter, self.multibrot_p
                )

            elif fractal_type == self.TIPO_PHOENIX:
                iterations = compute_phoenix(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter, self.phoenix_p
                )

            elif fractal_type == self.TIPO_NEWTON:
                iterations = compute_newton(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter
                )

            else:
                # Fall back to Mandelbrot if the type is not recognized
                iterations = compute_mandelbrot(
                    self.xmin, self.xmax, self.ymin, self.ymax,
                    width, height, max_iter
                )

            img_rgb = iterations_to_rgb(iterations, max_iter)

            self._img_array = img_rgb
            height, width, _ = img_rgb.shape
            bytes_per_line = 3 * width

            self.qimage = QImage(
                img_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888
            )
            self.update()

        finally:
            QApplication.restoreOverrideCursor()

    # ---------------------------
    # Eventos de Qt
    # ---------------------------

    def paintEvent(self, event):
        painter = QPainter(self)

        if self.qimage is None:
            painter.fillRect(self.rect(), Qt.darkGray)
        else:
            painter.drawImage(0, 0, self.qimage)

        if self.dragging:
            rect = QRect(self.drag_start, self.drag_end).normalized()
            if rect.width() > 0 and rect.height() > 0:
                pen = QPen(Qt.yellow, 1, Qt.DashLine)
                painter.setPen(pen)
                painter.drawRect(rect)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.compute_fractal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.drag_start = event.pos()
            self.drag_end = event.pos()
            self.update()

    def mouseMoveEvent(self, event):
        if self.dragging:
            self.drag_end = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.dragging:
            self.dragging = False
            self.drag_end = event.pos()
            rect = QRect(self.drag_start, self.drag_end).normalized()

            if rect.width() > 10 and rect.height() > 10:
                self.apply_zoom(rect)

            self.update()

    # ---------------------------
    # Zoom logic
    # ---------------------------

    def apply_zoom(self, rect):
        widget_width = max(1, self.width())
        widget_height = max(1, self.height())

        def pixel_to_coord(px, py):
            x = self.xmin + (px / widget_width) * (self.xmax - self.xmin)
            y = self.ymin + (py / widget_height) * (self.ymax - self.ymin)
            return x, y

        x1, y1 = pixel_to_coord(rect.left(), rect.top())
        x2, y2 = pixel_to_coord(rect.right(), rect.bottom())

        self.xmin, self.xmax = min(x1, x2), max(x1, x2)
        self.ymin, self.ymax = min(y1, y2), max(y1, y2)

        self.compute_fractal()


# ----------------------------------------------------------------------
# Parameters dialog
# ----------------------------------------------------------------------


class ParametersDialog(QDialog):
    """
    Dialog to edit fractal parameters:
    - Julia c (real and imaginary parts)
    - Multibrot p
    - Phoenix p
    """

    def __init__(self, fractal_widget, parent=None):
        super().__init__(parent)

        self.fractal_widget = fractal_widget
        self.setWindowTitle("Fractal Parameters")

        layout = QVBoxLayout(self)

        form = QFormLayout()
        layout.addLayout(form)

        # Julia parameters: c = a + bi
        self.julia_real_spin = QDoubleSpinBox()
        self.julia_real_spin.setRange(-2.0, 2.0)
        self.julia_real_spin.setDecimals(4)
        self.julia_real_spin.setSingleStep(0.01)

        self.julia_imag_spin = QDoubleSpinBox()
        self.julia_imag_spin.setRange(-2.0, 2.0)
        self.julia_imag_spin.setDecimals(4)
        self.julia_imag_spin.setSingleStep(0.01)

        self.julia_real_spin.setValue(self.fractal_widget.julia_c.real)
        self.julia_imag_spin.setValue(self.fractal_widget.julia_c.imag)

        form.addRow("Julia c (real part):", self.julia_real_spin)
        form.addRow("Julia c (imag part):", self.julia_imag_spin)

        # Multibrot parameter p
        self.multibrot_p_spin = QDoubleSpinBox()
        self.multibrot_p_spin.setRange(0.5, 10.0)
        self.multibrot_p_spin.setDecimals(3)
        self.multibrot_p_spin.setSingleStep(0.1)
        self.multibrot_p_spin.setValue(self.fractal_widget.multibrot_p)
        form.addRow("Multibrot p:", self.multibrot_p_spin)

        # Phoenix parameter p
        self.phoenix_p_spin = QDoubleSpinBox()
        self.phoenix_p_spin.setRange(-2.0, 2.0)
        self.phoenix_p_spin.setDecimals(3)
        self.phoenix_p_spin.setSingleStep(0.05)
        self.phoenix_p_spin.setValue(self.fractal_widget.phoenix_p)
        form.addRow("Phoenix p:", self.phoenix_p_spin)

        # OK / Cancel buttons
        buttons_layout = QHBoxLayout()
        layout.addLayout(buttons_layout)

        btn_ok = QPushButton("OK")
        btn_cancel = QPushButton("Cancel")
        buttons_layout.addStretch(1)
        buttons_layout.addWidget(btn_ok)
        buttons_layout.addWidget(btn_cancel)

        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)

    def apply_parameters(self):
        """
        Apply parameters to the fractal widget.
        """
        a = self.julia_real_spin.value()
        b = self.julia_imag_spin.value()
        self.fractal_widget.julia_c = complex(a, b)

        self.fractal_widget.multibrot_p = self.multibrot_p_spin.value()
        self.fractal_widget.phoenix_p = self.phoenix_p_spin.value()


# ----------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------


class MainWindow(QMainWindow):
    """
    Main window:
    - Top bar: fractal selector, "Reset view" button, "Parameters..." button.
    - Center: fractal widget.
    """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Interactive Fractal Viewer")

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)

        # Top control bar
        top_bar = QHBoxLayout()
        main_layout.addLayout(top_bar)

        label = QLabel("Fractal:")
        top_bar.addWidget(label)

        self.fractal_combo = QComboBox()
        self.fractal_combo.addItem("Mandelbrot")
        self.fractal_combo.addItem("Julia (fixed c)")
        self.fractal_combo.addItem("Burning Ship")
        self.fractal_combo.addItem("Tricorn (Mandelbar)")
        self.fractal_combo.addItem("Multibrot (configurable p)")
        self.fractal_combo.addItem("Phoenix")
        self.fractal_combo.addItem("Newton (z^3 - 1)")
        self.fractal_combo.addItem("Animated Julia")
        top_bar.addWidget(self.fractal_combo)

        self.reset_button = QPushButton("Reset view")
        top_bar.addWidget(self.reset_button)

        self.parameters_button = QPushButton("Parameters...")
        top_bar.addWidget(self.parameters_button)

        top_bar.addStretch(1)

        # Fractal widget
        self.fractal_widget = FractalWidget()
        main_layout.addWidget(self.fractal_widget, stretch=1)

        # Timer for Animated Julia
        self.julia_timer = QTimer(self)
        self.julia_timer.setInterval(150)  # ms
        self.julia_timer.timeout.connect(self.update_animated_julia)
        self.julia_angle = 0.0

        # Connections
        self.fractal_combo.currentIndexChanged.connect(self.on_fractal_changed)
        self.reset_button.clicked.connect(self.fractal_widget.reset_view)
        self.parameters_button.clicked.connect(self.open_parameters)

        # Initial fractal
        self.fractal_widget.compute_fractal()

    # ---------------------------
    # Selected fractal handling
    # ---------------------------

    def on_fractal_changed(self):
        """
        Change the fractal type based on the combo selection and manage
        the Animated Julia timer.
        """
        text = self.fractal_combo.currentText()
        self.fractal_widget.set_fractal_type(text)

        # Animated Julia timer handling
        if text == self.fractal_widget.TIPO_JULIA_ANIM:
            self.julia_angle = 0.0
            self.julia_timer.start()
        else:
            self.julia_timer.stop()

    # ---------------------------
    # Parameters dialog
    # ---------------------------

    def open_parameters(self):
        """
        Open the parameters dialog and apply changes if accepted.
        """
        dlg = ParametersDialog(self.fractal_widget, self)
        if dlg.exec_() == QDialog.Accepted:
            dlg.apply_parameters()
            self.fractal_widget.compute_fractal()

    # ---------------------------
    # Animated Julia
    # ---------------------------

    def update_animated_julia(self):
        """
        Update Julia's c parameter based on an angle that rotates in the
        complex plane, and recompute the fractal.
        """
        # Radius of the circle in the complex plane for c
        r = 0.7885
        self.julia_angle += 0.05
        c = r * np.exp(1j * self.julia_angle)

        self.fractal_widget.julia_c = c

        # Only recompute if the animated fractal is actually selected
        if self.fractal_combo.currentText() == self.fractal_widget.TIPO_JULIA_ANIM:
            self.fractal_widget.compute_fractal()


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1000, 700)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
