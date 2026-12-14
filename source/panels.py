"""Right-hand panel tabs: camera groups, scale and frame constraints, and the solve report."""

from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from project import CAMERA_MODELS, DEFAULT_UNIT, UNITS_TO_M, Measurement
from solver import ERROR, WARNING

LEVEL_COLORS = {ERROR: QColor("#d9534f"), WARNING: QColor("#e8a33d")}
NO_SELECTION = -1


def _fill_point_sets(combo: QComboBox, window, include_empty: bool = True):
    """Repopulates a point-set combo box, preserving the current selection if possible."""
    previous = combo.currentData()
    combo.clear()
    if include_empty:
        combo.addItem("(none)", NO_SELECTION)
    for set_id in sorted(window.point_data):
        name = window.point_set_names.get(set_id)
        combo.addItem(f"{set_id}: {name}" if name else f"Point Set {set_id}", set_id)
    index = combo.findData(previous)
    combo.setCurrentIndex(max(index, 0))


def _selected_data(combo: QComboBox) -> Optional[int]:
    value = combo.currentData()
    return None if value in (None, NO_SELECTION) else int(value)


class CamerasTab(QWidget):
    """Groups images that share one physical camera and controls intrinsic locking."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self._loading = False

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Camera groups (images sharing one lens and focal length):"))

        self.group_list = QListWidget()
        self.group_list.currentItemChanged.connect(lambda *_: self.refresh())
        layout.addWidget(self.group_list, 1)

        buttons = QHBoxLayout()
        for label, tooltip, slot in [
            ("Assign selected images", "Move the images selected on the left into this group", self._assign),
            ("New group", "Create an empty camera group", self._new_group),
        ]:
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        layout.addLayout(buttons)

        details = QGroupBox("Selected group")
        form = QFormLayout(details)
        self.name_edit = QLineEdit()
        self.name_edit.editingFinished.connect(self._commit)
        form.addRow("Name", self.name_edit)

        self.model_combo = QComboBox()
        self.model_combo.addItems(CAMERA_MODELS)
        self.model_combo.setToolTip(
            "Distortion model. SIMPLE_RADIAL suits most manual work; models with "
            "independent fx and fy need far more points."
        )
        self.model_combo.currentIndexChanged.connect(self._commit)
        form.addRow("Model", self.model_combo)

        self.focal_edit = QLineEdit()
        self.focal_edit.setPlaceholderText("auto")
        self.focal_edit.setToolTip(
            "Known focal length in pixels. Leave blank to estimate from image size."
        )
        self.focal_edit.editingFinished.connect(self._commit)
        form.addRow("Focal length (px)", self.focal_edit)

        self.locked_check = QCheckBox("Lock intrinsics")
        self.locked_check.setToolTip(
            "Hold this group's intrinsics at their initial values throughout the solve."
        )
        self.locked_check.toggled.connect(self._commit)
        form.addRow(self.locked_check)

        self.members_label = QLabel()
        self.members_label.setWordWrap(True)
        form.addRow("Images", self.members_label)
        layout.addWidget(details)

        refine = QGroupBox("Refine on unlocked groups")
        refine_layout = QVBoxLayout(refine)
        self.refine_checks = {}
        for key, label, tooltip in [
            ("refine_focal", "Focal length", "Let focal lengths vary."),
            (
                "refine_principal_point",
                "Principal point",
                "Rarely useful with sparse points; it can drift far from the image "
                "centre while still lowering reprojection error.",
            ),
            ("refine_distortion", "Distortion", "Let distortion coefficients vary."),
        ]:
            check = QCheckBox(label)
            check.setToolTip(tooltip)
            check.toggled.connect(self._commit_settings)
            refine_layout.addWidget(check)
            self.refine_checks[key] = check
        layout.addWidget(refine)

    def current_group_id(self) -> Optional[int]:
        item = self.group_list.currentItem()
        return None if item is None else item.data(Qt.UserRole)

    def refresh(self):
        if self._loading:
            return
        self._loading = True
        try:
            self._refresh_list()
            self._refresh_details()
            settings = self.window.project.solve_settings
            for key, check in self.refine_checks.items():
                check.setChecked(getattr(settings, key))
        finally:
            self._loading = False

    def _refresh_list(self):
        selected = self.current_group_id()
        self.group_list.clear()
        for gid, group in sorted(self.window.project.camera_groups.items()):
            lock = " [locked]" if group.locked else ""
            item = QListWidgetItem(
                f"{group.name} - {len(group.images)} image(s), {group.model}{lock}"
            )
            item.setData(Qt.UserRole, gid)
            self.group_list.addItem(item)
            if gid == selected:
                self.group_list.setCurrentItem(item)
        if self.current_group_id() is None and self.group_list.count():
            self.group_list.setCurrentRow(0)

    def _refresh_details(self):
        group = self.window.project.camera_groups.get(self.current_group_id())
        for widget in (self.name_edit, self.model_combo, self.focal_edit, self.locked_check):
            widget.setEnabled(group is not None)

        if group is None:
            self.name_edit.clear()
            self.focal_edit.clear()
            self.members_label.clear()
            return

        self.name_edit.setText(group.name)
        self.model_combo.setCurrentText(group.model)
        self.focal_edit.setText("" if group.focal_length is None else f"{group.focal_length:g}")
        self.locked_check.setChecked(group.locked)
        self.members_label.setText(
            ", ".join(str(i) for i in group.images) if group.images else "(none)"
        )

    def _commit(self):
        if self._loading:
            return
        group = self.window.project.camera_groups.get(self.current_group_id())
        if group is None:
            return

        name = self.name_edit.text().strip()
        group.name = name or group.name
        group.model = self.model_combo.currentText()
        group.locked = self.locked_check.isChecked()
        try:
            focal = float(self.focal_edit.text())
            group.focal_length = focal if focal > 0 else None
        except ValueError:
            group.focal_length = None
        self.refresh()

    def _commit_settings(self):
        if self._loading:
            return
        settings = self.window.project.solve_settings
        for key, check in self.refine_checks.items():
            setattr(settings, key, check.isChecked())

    def _selected_image_indices(self) -> List[int]:
        return [
            item.data(Qt.UserRole)
            for item in self.window.image_list_widget.selectedItems()
        ]

    def _assign(self):
        gid = self.current_group_id()
        indices = self._selected_image_indices()
        if gid is None or not indices:
            self.window.statusBar().showMessage(
                "Select images on the left and a camera group here first.", 4000
            )
            return
        for img_idx in indices:
            self.window.project.assign_image_to_group(img_idx, gid)
        self.window.statusBar().showMessage(
            f"Assigned {len(indices)} image(s) to the selected camera group.", 3000
        )
        self.refresh()

    def _new_group(self):
        gid = self.window.project.add_camera_group(
            f"Camera {len(self.window.project.camera_groups) + 1}"
        )
        self.refresh()
        index = self.group_list.count() - 1
        for row in range(self.group_list.count()):
            if self.group_list.item(row).data(Qt.UserRole) == gid:
                index = row
        self.group_list.setCurrentRow(index)


class ConstraintsTab(QWidget):
    """Known distances for scale, and three point sets defining a Z-up frame."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self._loading = False

        layout = QVBoxLayout(self)

        scale_box = QGroupBox("Known distances (scale)")
        scale_layout = QVBoxLayout(scale_box)

        entry = QFormLayout()
        self.measure_a = QComboBox()
        self.measure_b = QComboBox()
        entry.addRow("From", self.measure_a)
        entry.addRow("To", self.measure_b)

        distance_row = QHBoxLayout()
        self.distance_spin = QDoubleSpinBox()
        self.distance_spin.setDecimals(4)
        self.distance_spin.setRange(0.0001, 1e6)
        self.distance_spin.setValue(1.0)
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(list(UNITS_TO_M))
        self.unit_combo.setCurrentText(DEFAULT_UNIT)
        distance_row.addWidget(self.distance_spin, 1)
        distance_row.addWidget(self.unit_combo)
        entry.addRow("Distance", distance_row)
        scale_layout.addLayout(entry)

        add_button = QPushButton("Add measurement")
        add_button.clicked.connect(self._add_measurement)
        scale_layout.addWidget(add_button)

        self.measure_table = QTableWidget(0, 4)
        self.measure_table.setHorizontalHeaderLabels(["From", "To", "Distance", "Error"])
        self.measure_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.measure_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.measure_table.horizontalHeader().setStretchLastSection(True)
        scale_layout.addWidget(self.measure_table, 1)

        remove_button = QPushButton("Remove selected")
        remove_button.clicked.connect(self._remove_measurement)
        scale_layout.addWidget(remove_button)
        layout.addWidget(scale_box, 1)

        frame_box = QGroupBox("Coordinate frame (Z up)")
        frame_layout = QFormLayout(frame_box)
        self.origin_combo = QComboBox()
        self.axis_combo = QComboBox()
        self.plane_combo = QComboBox()
        frame_layout.addRow("Origin", self.origin_combo)
        frame_layout.addRow("Axis point", self.axis_combo)

        axis_row = QHBoxLayout()
        self.axis_x_radio = QRadioButton("+X")
        self.axis_y_radio = QRadioButton("+Y")
        self.axis_x_radio.setChecked(True)
        axis_row.addWidget(self.axis_x_radio)
        axis_row.addWidget(self.axis_y_radio)
        frame_layout.addRow("Axis defines", axis_row)
        frame_layout.addRow("Plane point", self.plane_combo)

        self.flip_check = QCheckBox("Flip up direction")
        frame_layout.addRow(self.flip_check)

        self.frame_status = QLabel()
        self.frame_status.setWordWrap(True)
        frame_layout.addRow(self.frame_status)
        layout.addWidget(frame_box)

        for widget in (self.origin_combo, self.axis_combo, self.plane_combo):
            widget.currentIndexChanged.connect(self._commit_frame)
        for widget in (self.axis_x_radio, self.axis_y_radio, self.flip_check):
            widget.toggled.connect(self._commit_frame)

    def refresh(self):
        if self._loading:
            return
        self._loading = True
        try:
            for combo in (self.measure_a, self.measure_b):
                _fill_point_sets(combo, self.window, include_empty=False)

            frame = self.window.project.coordinate_frame
            for combo, value in [
                (self.origin_combo, frame.origin),
                (self.axis_combo, frame.axis),
                (self.plane_combo, frame.plane),
            ]:
                _fill_point_sets(combo, self.window)
                combo.setCurrentIndex(max(combo.findData(value), 0))
            self.axis_y_radio.setChecked(frame.axis_name == "y")
            self.axis_x_radio.setChecked(frame.axis_name != "y")
            self.flip_check.setChecked(frame.flip_up)

            self._refresh_table()
            self._refresh_status()
        finally:
            self._loading = False

    def _refresh_table(self):
        measurements = self.window.project.measurements
        residuals = getattr(self.window.alignment, "residuals", {})
        self.measure_table.setRowCount(len(measurements))
        for row, measurement in enumerate(measurements):
            error = residuals.get(row)
            cells = [
                self._set_label(measurement.a),
                self._set_label(measurement.b),
                f"{measurement.distance:g} {measurement.unit}",
                "-" if error is None else f"{error * 1000:+.1f} mm",
            ]
            for column, text in enumerate(cells):
                self.measure_table.setItem(row, column, QTableWidgetItem(text))

    def _refresh_status(self):
        frame = self.window.project.coordinate_frame
        notes = list(getattr(self.window.alignment, "notes", []))
        if not frame.is_complete():
            notes.insert(0, "Pick three distinct point sets to orient the scene.")
        scale = getattr(self.window.alignment, "scale", 1.0)
        if scale != 1.0:
            notes.insert(0, f"Scene scaled by {scale:g} to match measurements.")
        self.frame_status.setText("\n".join(notes))

    def _set_label(self, set_id: int) -> str:
        name = self.window.point_set_names.get(set_id)
        return f"{set_id}: {name}" if name else f"Point Set {set_id}"

    def _add_measurement(self):
        a, b = self.measure_a.currentData(), self.measure_b.currentData()
        if a is None or b is None or a == b:
            self.window.statusBar().showMessage(
                "Pick two different point sets to measure between.", 4000
            )
            return
        self.window.project.measurements.append(
            Measurement(
                a=int(a),
                b=int(b),
                distance=self.distance_spin.value(),
                unit=self.unit_combo.currentText(),
            )
        )
        self.window.apply_alignment()
        self.refresh()

    def _remove_measurement(self):
        row = self.measure_table.currentRow()
        measurements = self.window.project.measurements
        if 0 <= row < len(measurements):
            measurements.pop(row)
            self.window.apply_alignment()
            self.refresh()

    def _commit_frame(self):
        if self._loading:
            return
        frame = self.window.project.coordinate_frame
        frame.origin = _selected_data(self.origin_combo)
        frame.axis = _selected_data(self.axis_combo)
        frame.plane = _selected_data(self.plane_combo)
        frame.axis_name = "y" if self.axis_y_radio.isChecked() else "x"
        frame.flip_up = self.flip_check.isChecked()
        self.window.apply_alignment()
        self.refresh()


class ReportTab(QWidget):
    """Solve summary and the diagnostics that would otherwise be buried in a dialog."""

    def __init__(self, window):
        super().__init__()
        self.window = window

        layout = QVBoxLayout(self)
        self.summary_label = QLabel("Run a calibration to see a report.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.diagnostic_list = QListWidget()
        self.diagnostic_list.setWordWrap(True)
        layout.addWidget(self.diagnostic_list, 1)

    def refresh(self, summary: Optional[str] = None):
        if summary is not None:
            self.summary_label.setText(summary)
        self.diagnostic_list.clear()
        for diagnostic in self.window.diagnostics:
            item = QListWidgetItem(diagnostic.message)
            color = LEVEL_COLORS.get(diagnostic.level)
            if color is not None:
                item.setForeground(color)
            self.diagnostic_list.addItem(item)


class PanelsMixin:
    """Main-window helpers for keeping the right-hand tabs in sync."""

    def refresh_panels(self):
        self.cameras_tab.refresh()
        self.constraints_tab.refresh()
        self.report_tab.refresh()

    def show_report(self, summary: str):
        self.report_tab.refresh(summary)
        self.right_tabs.setCurrentWidget(self.report_tab)
