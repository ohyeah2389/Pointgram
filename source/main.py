import sys
import os
from typing import Dict, Tuple, List, Optional, Any
import argparse

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QFileDialog,
    QMessageBox,
    QGraphicsLineItem,
)
from PySide6.QtGui import QPixmap, QIcon
from PySide6.QtCore import QPointF, Slot, QSize

import alignment
import project as project_io
from graphics_widgets import CrosshairMarker
from ui_panel import UiPanelMixin, resource_path
from panels import PanelsMixin
from point_interaction import PointInteractionMixin
from calibration import CalibrationMixin, PYCOLMAP_AVAILABLE
from export_scene import ExportSceneMixin


class MainWindow(
    QMainWindow,
    UiPanelMixin,
    PanelsMixin,
    PointInteractionMixin,
    CalibrationMixin,
    ExportSceneMixin,
):
    """Main Pointgram application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pointgram")
        self.setWindowIcon(QIcon(resource_path(os.path.join('icons', 'logo.ico'))))
        self.setGeometry(100, 100, 1400, 900)

        # All persisted project state lives here; see project.py.
        self.project = project_io.Project()
        # {set_id: {img_idx: CrosshairMarker}} - view items mirroring project.points
        self.markers: Dict[int, Dict[int, CrosshairMarker]] = {}

        self.current_image_index: int = -1
        self.active_point_set_index: int = -1
        self.thumbnails: Dict[str, Optional[QPixmap]] = {}
        self.thumbnail_size: QSize = QSize(64, 64)
        self.current_save_path: Optional[str] = None
        # Unaligned solver output, kept so alignment can be re-applied without re-solving
        self.raw_results: Optional[Dict[str, Any]] = None
        self.calibration_results: Optional[Dict[str, Any]] = None
        self.alignment = alignment.Alignment()
        # {set_id: {img_idx: {'dx': float, 'dy': float, 'magnitude': float}}}
        self.reprojection_errors: Dict[int, Dict[int, Dict[str, float]]] = {}
        self.diagnostics: List[Any] = []
        # Stores QGraphicsLineItem objects for error arrows currently in scene
        self.error_arrow_items: List[QGraphicsLineItem] = []

        # UI Setup
        self._pycolmap_available = PYCOLMAP_AVAILABLE
        self._setup_ui()
        self.view.set_tool_mode(tool="add_move")
        self._update_window_title()

        if not self._pycolmap_available:
            QMessageBox.critical(
                self,
                "Dependency Error",
                "PyCOLMAP library not found.\n"
                "Calibration functionality will be disabled.\n"
                "Please install it: pip install pycolmap",
            )

    # --- Project state accessors (single source of truth is self.project) ---
    @property
    def image_paths(self) -> List[str]:
        return self.project.image_paths

    @property
    def image_dimensions(self) -> Dict[int, Tuple[int, int]]:
        return self.project.image_dimensions

    @property
    def point_data(self) -> Dict[int, Dict[int, Tuple[float, float]]]:
        return self.project.points

    @property
    def point_set_names(self) -> Dict[int, str]:
        return self.project.point_set_names

    def _update_window_title(self):
        """Updates the window title to include the current project file path."""
        base_title = "Pointgram"
        if self.current_save_path:
            filename = os.path.basename(self.current_save_path)
            self.setWindowTitle(f"{base_title} - [{filename}]")
        else:
            self.setWindowTitle(f"{base_title} - [Untitled]")

    # --- Save/Load Functionality ---
    @Slot()
    def save_points(self):
        """Saves the current point data to the existing file, or prompts for a new one."""
        if not self.current_save_path:
            self.save_points_as()
        else:
            self._write_points_to_file(self.current_save_path)

    @Slot()
    def save_points_as(self):
        """Prompts the user for a filename and saves the point data."""
        dialog = QFileDialog(self, "Save Point Data", ".", "JSON Files (*.json)")
        dialog.setAcceptMode(QFileDialog.AcceptSave)

        if dialog.exec():
            filename = dialog.selectedFiles()[0]
            if not filename.lower().endswith(".json"):
                filename += ".json"

            if self._write_points_to_file(filename):
                self.current_save_path = filename
                self._update_window_title()

    def _write_points_to_file(self, filename: str) -> bool:
        """Writes the project to the specified JSON file."""
        if not self.point_data and not self.image_paths:
            self.statusBar().showMessage("Nothing to save.", 3000)
            return False

        try:
            project_io.save(filename, self.project)
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Could not save file:\n{e}")
            self.statusBar().showMessage(f"Error saving file: {e}", 5000)
            return False

        self.statusBar().showMessage(f"Points saved to {filename}", 3000)
        return True

    @Slot()
    def open_project(self):
        """Opens a file dialog to load a saved project file."""
        dialog = QFileDialog(self, "Open Project File", ".", "JSON Files (*.json)")
        dialog.setFileMode(QFileDialog.ExistingFile)

        if dialog.exec():
            filename = dialog.selectedFiles()[0]
            if self._load_data_from_file(filename):
                self.current_save_path = filename
                self._update_window_title()

                self.update_image_list()
                self.update_point_set_list()
                self.refresh_panels()

                if self.image_paths:
                    if self.image_list_widget.currentRow() == 0:
                        self.display_image(0)  # Force display if already selected
                    else:
                        self.image_list_widget.setCurrentRow(0)
                else:
                    self.clear_scene_and_pixmap()

    def _load_data_from_file(self, filename: str) -> bool:
        """Loads project data from the specified JSON file."""
        try:
            loaded = project_io.load(filename)
        except FileNotFoundError:
            QMessageBox.critical(self, "Load Error", f"File not found:\n{filename}")
            return False
        except ValueError as e:
            QMessageBox.critical(self, "Load Error", f"{filename}\n{e}")
            return False
        except Exception as e:
            QMessageBox.critical(
                self, "Load Error", f"Could not read file:\n{filename}\n{e}"
            )
            return False

        self._reset_state()
        self.project = loaded

        missing = [
            p
            for p in self.image_paths
            if not os.path.exists(p) and not p.startswith("synthetic_images/")
        ]
        if missing:
            QMessageBox.warning(
                self,
                "Load Warning",
                "Image paths not found:\n"
                + "\n".join(missing[:5])
                + ("\n..." if len(missing) > 5 else "")
                + "\nPoints associated with these images might not display correctly.",
            )
        for path in self.image_paths:
            self.load_thumbnail(path)

        # Markers mirror the loaded observations but are only added to the visible scene.
        for set_id, observations in self.point_data.items():
            self.markers[set_id] = {
                img_idx: self.create_marker_item(QPointF(*coords), set_id)
                for img_idx, coords in observations.items()
            }

        self.statusBar().showMessage(f"Project loaded from {filename}", 3000)
        return True

    def _reset_state(self):
        """Clears all current project data and resets UI elements."""
        self.clear_scene_and_pixmap()

        self.project = project_io.Project()
        self.markers = {}
        self.current_image_index = -1
        self.active_point_set_index = -1
        self.thumbnails = {}
        self.current_save_path = None
        self.raw_results = None
        self.calibration_results = None
        self.alignment = alignment.Alignment()
        self.reprojection_errors = {}
        self.diagnostics = []

        self.image_list_widget.clear()
        self.point_set_list_widget.clear()
        self._update_window_title()

    # --- Helper to load dimensions (used by calibration) ---
    def _load_dimensions_for_image(self, index: int) -> Optional[Tuple[int, int]]:
        """Loads dimensions for a specific image index if not already cached."""
        if index in self.image_dimensions:
            return self.image_dimensions[index]

        if 0 <= index < len(self.image_paths):
            path = self.image_paths[index]
            if path.startswith("synthetic_images/"):
                print(
                    f"Warning: Cannot load dimensions for synthetic placeholder image {index}: {path}"
                )
                return None

            pixmap = QPixmap(path)
            if not pixmap.isNull():
                dims = (pixmap.width(), pixmap.height())
                self.image_dimensions[index] = dims
                return dims
            print(
                f"Warning: Could not load pixmap to get dimensions for image {index} at path {path}"
            )
        return None


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Pointgram")
    parser.add_argument(
        "--project", type=str, help="Path to the .json project file to load."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run calibration immediately after loading the project.",
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Export calibration results to the specified GLTF file path.",
    )
    parser.add_argument(
        "--no-gui", action="store_true", help="Force command-line mode (no GUI)."
    )

    args = parser.parse_args()

    # Command-Line Execution Path
    if args.project or args.no_gui:
        print("Running in command-line mode...")
        app = QApplication.instance()
        if app is None:
            app = QApplication([])  # Needed for some non-GUI Qt ops

        window = MainWindow()  # Create instance but don't show

        if args.project:
            print(f"Loading project: {args.project}")
            if not window._load_data_from_file(args.project):
                print(f"ERROR: Failed to load project file '{args.project}'. Exiting.")
                sys.exit(1)
            window.current_save_path = args.project
            print("Project loaded successfully.")
        else:
            if not args.no_gui:  # --run or --export requires --project
                print(
                    "ERROR: --project must be specified for command-line processing unless only --no-gui is used."
                )
                sys.exit(1)

        if args.run:
            if not window.image_paths or not window.point_data:
                print(
                    "WARNING: Cannot run calibration - project not loaded or has no images/points. Skipping run."
                )
            else:
                print("Running calibration...")
                window.run_calibration()  # Handles its own status/error printing

        if args.export:
            print(f"Attempting to export results to: {args.export}")
            if not window.calibration_results:
                print("WARNING: No calibration results available to export. Skipping.")
            else:
                success, msg = window._do_export(filename=args.export)
                if success:
                    print(f"Export Successful: {msg}")
                else:
                    print(f"Export FAILED: {msg}")

        print("Command-line processing finished.")
        sys.exit(0)

    # GUI Execution Path
    else:
        print("Starting GUI mode...")
        app = QApplication(sys.argv)
        app.setApplicationName("Pointgram")
        app.setOrganizationName("Pointgram")
        app.setApplicationVersion("0.4")
        app.setStyle("Fusion")

        window = MainWindow()
        window.show()
        sys.exit(app.exec())
