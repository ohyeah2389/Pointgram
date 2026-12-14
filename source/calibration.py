"""UI glue between the main window and the Qt-free solver and alignment modules."""

import os
import tempfile
import traceback

from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Slot

import alignment
import solver
from solver import PYCOLMAP_AVAILABLE, Diagnostic, SolveError

if PYCOLMAP_AVAILABLE:
    print("PyCOLMAP found.")
else:
    print("WARNING: PyCOLMAP not found. COLMAP integration will not work.")
    print("Please install it: pip install pycolmap")


class CalibrationMixin:
    def _colmap_work_dir(self) -> str:
        """Keeps COLMAP scratch files beside the project file when there is one."""
        base = tempfile.gettempdir()
        if self.current_save_path:
            project_dir = os.path.dirname(os.path.abspath(self.current_save_path))
            if os.path.isdir(project_dir):
                base = project_dir
        return os.path.join(base, "colmap_py_work")

    @Slot()
    def run_calibration(self):
        """Solves the project, then applies the current scale and frame alignment."""
        if not PYCOLMAP_AVAILABLE:
            QMessageBox.critical(
                self,
                "PyCOLMAP Error",
                "PyCOLMAP library is not installed or could not be imported. "
                "Calibration is disabled.",
            )
            self.statusBar().showMessage(
                "Calibration failed: PyCOLMAP not available.", 5000
            )
            return

        self.raw_results = None
        self.calibration_results = None
        self.reprojection_errors = {}
        self.update_image_list()
        self.update_point_set_list()
        self.redraw_markers_and_errors_for_current_image()

        def progress(message: str):
            self.statusBar().showMessage(message)
            QApplication.processEvents()

        progress("Verifying image dimensions...")
        for idx in range(len(self.image_paths)):
            if self._load_dimensions_for_image(idx) is None:
                self._report_failure(
                    f"Failed to load dimensions for image {idx}: "
                    f"{self.image_paths[idx]}. Cannot proceed."
                )
                return

        try:
            result = solver.solve(self.project, self._colmap_work_dir(), progress)
        except SolveError as e:
            self._report_failure(str(e))
            return
        except Exception as e:
            traceback.print_exc()
            self._report_failure(f"Unexpected error during calibration:\n{e}")
            return

        self.raw_results = result.results
        self.reprojection_errors = result.reprojection_errors
        self.diagnostics = result.diagnostics
        self.apply_alignment()

        progress("Updating UI with results...")
        self.update_image_list()
        self.update_point_set_list()
        self.redraw_markers_and_errors_for_current_image()
        self.show_report(result.summary)
        self.statusBar().showMessage("Calibration successful.", 8000)

    def apply_alignment(self):
        """Re-derives aligned results from cached raw output; never re-runs the solve."""
        if not self.raw_results:
            self.calibration_results = None
            self.alignment = alignment.Alignment()
            return

        self.alignment = alignment.compute(self.project, self.raw_results)
        self.calibration_results = alignment.apply(self.raw_results, self.alignment)
        self.refresh_panels()

    def _report_failure(self, message: str):
        QMessageBox.critical(self, "Calibration Error", message)
        self.statusBar().showMessage("Calibration failed.", 5000)
        self.diagnostics = solver.presolve_diagnostics(self.project) + [
            Diagnostic(solver.ERROR, message)
        ]
        self.show_report("Calibration failed.")
