'''
Reticle of the camera display: oscilloscope-style cursors over the image of the main window.

    Green lines   - one horizontal and one vertical line, fixed at the center of the image.
    Yellow lines  - one horizontal and one vertical cursor. Drag them with the left mouse button:
                    near a line moves that line, near the crossing moves both.
    Readout       - top left of the display: row and column of the cursor and its offset from the center
                    in pixels (and in µm when Micro-Manager has a pixel size).

Rows and columns are the pixel indices of the camera image, as in the saved TIFF and the calibration error.
NB: the display shows row 0 at the bottom, so dragging the horizontal cursor up increases its row.

While the reticle is shown, the left mouse button only moves the cursors (the view does not pan),
the mouse wheel zooms and a double-click shows the whole image again.
When the reticle is hidden, the display works as before.

The Reticle button next to Snap and Live shows and hides the reticle. main_tools.py adds the button.
Without main_tools.py, use the Debug Console of the main GUI:

    from Functions.Calibration.reticle import reticle
    reticle()          # show (the first call adds the button)
    reticle(False)     # hide
    reticle().move_cursor(1600, 1600)   # put the cursors on row 1600, column 1600

The reticle is only drawn on the display. It does not change the images, the saving or the calibration.
It uses the ImagePreview of pymmcore-widgets 0.12.1 (its vispy canvas, view and image), pinned in environment.yml.
'''

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QPushButton
from vispy import scene

CENTER_COLOR = (0.0, 1.0, 0.0, 1.0)     # fixed lines
CURSOR_COLOR = (1.0, 1.0, 0.0, 1.0)     # cursors and readout
GRAB_DISTANCE = 6                        # screen pixels between the mouse and a cursor to drag it
READOUT_FONT_SIZE = 6                    # point size of the readout


class Reticle:
    '''
    The lines, the readout and the mouse handling of the reticle on the ImagePreview of the main window.

    The inputs are:
        preview: the ImagePreview of the camera display (ImageFrame.preview).

    The lines are in the scene of the image, so they follow zoom and pan. The readout is in the view,
    so it stays in the top left corner. The mouse callbacks are connected to the canvas before the vispy camera:
    a left-button event that the reticle uses is blocked and does not reach the camera.

    This descriptive text is last edited 12-07-2026.
    '''

    def __init__(self, preview):
        self.preview = preview
        self.mmc = preview._mmc
        self.visible = False
        self.size = None            # (width, height) of the image the lines are placed for
        self.cursor = None          # (row, col) of the cursors
        self._drag = set()          # cursors being dragged: "row" and/or "col"

        self._center_row = self._line(CENTER_COLOR, vertical=False)
        self._center_col = self._line(CENTER_COLOR, vertical=True)
        self._cursor_row = self._line(CURSOR_COLOR, vertical=False)
        self._cursor_col = self._line(CURSOR_COLOR, vertical=True)
        # In the view (y down) anchor_y="bottom" puts the text below pos
        self._readout = scene.visuals.Text(
            "", color=CURSOR_COLOR, anchor_x="left", anchor_y="bottom", font_size=READOUT_FONT_SIZE, pos=(8, 8),
            parent=preview.view,
        )
        self._readout.order = 10
        self._readout.visible = False

        canvas = preview._canvas
        canvas._keys_check.pop("escape")     # keys="interactive" of ImagePreview: Esc would close the display
        canvas.events.mouse_press.connect(self._on_press)
        canvas.events.mouse_move.connect(self._on_move)
        canvas.events.mouse_release.connect(self._on_release)
        canvas.events.mouse_double_click.connect(self._on_double_click)

        # The image size changes with the camera ROI; the lines follow it while the reticle is shown
        self._timer = QTimer(preview)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self.refresh)

    def _line(self, color, vertical: bool):
        line = scene.visuals.InfiniteLine(pos=0, color=color, vertical=vertical, parent=self.preview.view.scene)
        line.order = 10                      # drawn after the image
        line.visible = False
        return line

    def set_visible(self, visible: bool) -> None:
        '''
        Show or hide the reticle. The cursors keep their place while the program runs.
        '''
        self.visible = visible
        self._drag = set()
        for item in (self._center_row, self._center_col, self._cursor_row, self._cursor_col, self._readout):
            item.visible = visible
        if visible:
            self.refresh()
            self._timer.start()
        else:
            self._timer.stop()
        self.preview._canvas.update()

    def refresh(self) -> None:
        '''
        Place the lines for the size of the shown image and update the readout.
        Before the first image the camera size is used.
        '''
        image = self.preview.image
        size = tuple(image.size) if image is not None else (self.mmc.getImageWidth(), self.mmc.getImageHeight())
        if size != self.size:
            self.size = size
            width, height = size
            self._center_row.set_data(pos=height / 2)
            self._center_col.set_data(pos=width / 2)
            if self.cursor is None:
                self.cursor = (height * 5 // 8, width * 5 // 8)    # between the center and the edge
            self.move_cursor(*self.cursor)
        elif self._readout.text != self._readout_text():           # the pixel size can change
            self._readout.text = self._readout_text()
            self.preview._canvas.update()

    def move_cursor(self, row, col) -> None:
        '''
        Put the cursors on pixel (row, col) of the image. The position is kept inside the image.
        '''
        width, height = self.size
        self.cursor = (int(np.clip(row, 0, height - 1)), int(np.clip(col, 0, width - 1)))
        self._cursor_row.set_data(pos=self.cursor[0] + 0.5)    # through the middle of the pixel
        self._cursor_col.set_data(pos=self.cursor[1] + 0.5)
        self._readout.text = self._readout_text()
        self.preview._canvas.update()

    def _readout_text(self) -> str:
        row, col = self.cursor
        width, height = self.size
        offset = (row + 0.5 - height / 2, col + 0.5 - width / 2)   # middle of the pixel - center of the image
        text = f"Cursor: row {row}, col {col}    Offset from center: {offset[0]:+.1f}, {offset[1]:+.1f} px"
        pixel_um = self.mmc.getPixelSizeUm()
        if pixel_um:
            text += f" ({offset[0] * pixel_um:+.2f}, {offset[1] * pixel_um:+.2f} µm)"
        return text

    # ----------------------------
    # Mouse (vispy canvas events)
    # ----------------------------
    def _on_press(self, event) -> None:
        if not self.visible or event.button != 1:
            return
        x, y = event.pos[:2]
        col_x, row_y = self._to_canvas([self.cursor[1] + 0.5, self.cursor[0] + 0.5])
        self._drag = {name for name, distance in (("col", x - col_x), ("row", y - row_y))
                      if abs(distance) <= GRAB_DISTANCE}
        event.blocked = True        # the left button does not pan the view while the reticle is shown

    def _on_move(self, event) -> None:
        if not self._drag:
            return
        col, row = self._to_image(event.pos[:2])
        self.move_cursor(np.floor(row) if "row" in self._drag else self.cursor[0],
                         np.floor(col) if "col" in self._drag else self.cursor[1])
        event.blocked = True

    def _on_release(self, event) -> None:
        if self.visible and event.button == 1:
            self._drag = set()
            event.blocked = True

    def _on_double_click(self, event) -> None:
        if self.visible and event.button == 1:
            self.preview.view.camera.set_range(margin=0)     # the whole image, as after the first frame

    def _to_image(self, canvas_pos) -> np.ndarray:
        return self.preview._canvas.scene.node_transform(self.preview.view.scene).map(canvas_pos)[:2]

    def _to_canvas(self, image_pos) -> np.ndarray:
        return self.preview.view.scene.node_transform(self.preview._canvas.scene).map(image_pos)[:2]


def add_image_button(image_frame, button: QPushButton) -> None:
    '''
    Add a button after Snap and Live, above the camera display. GUI_windows/Image_panel.py is not changed.
    '''
    row = image_frame.layout().itemAt(0).layout()      # Snap, Live, stretch
    button.setMinimumHeight(image_frame.live_button.sizeHint().height())
    row.insertWidget(row.count() - 1, button)          # before the stretch


def add_reticle_button(image_frame) -> QPushButton:
    '''
    Add the Reticle button to the camera display: pressed = reticle shown.
    The reticle is kept as image_frame.reticle and the button as image_frame.reticle_button.
    '''
    image_frame.reticle = Reticle(image_frame.preview)
    button = QPushButton("Reticle")
    button.setCheckable(True)
    button.toggled.connect(image_frame.reticle.set_visible)
    add_image_button(image_frame, button)
    image_frame.reticle_button = button
    return button


def reticle(on: bool = True) -> Reticle:
    '''
    Show the reticle from the Debug Console (reticle(False) hides it). The first call adds the Reticle button.
    Returns the Reticle: reticle().cursor is the (row, col) of the cursors.
    '''
    from .calibration_panel import main_window

    image_frame = main_window().image_frame
    if not hasattr(image_frame, "reticle_button"):
        add_reticle_button(image_frame)
    image_frame.reticle_button.setChecked(on)
    return image_frame.reticle
