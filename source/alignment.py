"""Rescaling and reorientation of solved scenes. Pure NumPy; no Qt or COLMAP dependencies."""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from project import CoordinateFrame, Measurement, Project


@dataclass
class Alignment:
    """A similarity transform taking raw solver output into the user's frame."""

    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # {measurement index: signed error in metres after scaling}
    residuals: Dict[int, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def is_identity(self) -> bool:
        return (
            self.scale == 1.0
            and np.allclose(self.rotation, np.eye(3))
            and np.allclose(self.origin, 0.0)
        )

    def apply_points(self, points: np.ndarray) -> np.ndarray:
        return self.scale * (np.atleast_2d(points) - self.origin) @ self.rotation.T


def set_positions(results: Dict[str, Any]) -> Dict[int, np.ndarray]:
    """Maps point set id to its solved 3D position, ignoring unmatched points."""
    positions = {}
    for set_id, xyz in zip(results.get("point_ids", []), results.get("points_3d", [])):
        if set_id is not None:
            positions[int(set_id)] = np.asarray(xyz, dtype=np.float64)
    return positions


def solve_scale(
    positions: Dict[int, np.ndarray], measurements: List[Measurement]
) -> Tuple[float, Dict[int, float], List[str]]:
    """Recovers scale as the geometric mean of target-to-solved distance ratios.

    Scale error is multiplicative, so ratios are averaged in log space. Residuals are
    reported per measurement in metres so that inconsistent inputs stay visible.
    """
    ratios, usable, notes = [], [], []
    for i, measurement in enumerate(measurements):
        a, b = positions.get(measurement.a), positions.get(measurement.b)
        if a is None or b is None:
            notes.append(
                f"Measurement {i + 1} skipped: its point sets were not solved."
            )
            continue
        solved = float(np.linalg.norm(a - b))
        if solved <= 1e-9 or measurement.metres <= 0:
            notes.append(f"Measurement {i + 1} skipped: zero-length distance.")
            continue
        ratios.append(measurement.metres / solved)
        usable.append((i, solved))

    if not ratios:
        return 1.0, {}, notes

    scale = float(np.exp(np.mean(np.log(ratios))))
    residuals = {i: scale * solved - measurements[i].metres for i, solved in usable}
    return scale, residuals, notes


def frame_basis(
    positions: Dict[int, np.ndarray], frame: CoordinateFrame
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Builds a Z-up rotation and origin from the three picked point sets.

    The origin and axis point define the chosen horizontal axis; the third point
    completes the ground plane, whose normal becomes +Z.
    """
    if not frame.is_complete():
        return None

    picks = [positions.get(frame.origin), positions.get(frame.axis), positions.get(frame.plane)]
    if any(p is None for p in picks):
        return None
    origin, axis_point, plane_point = picks

    horizontal = axis_point - origin
    if np.linalg.norm(horizontal) < 1e-9:
        return None
    horizontal = horizontal / np.linalg.norm(horizontal)

    up = np.cross(horizontal, plane_point - origin)
    if np.linalg.norm(up) < 1e-9:
        return None
    up = up / np.linalg.norm(up)
    if frame.flip_up:
        up = -up

    if frame.axis_name == "y":
        y_axis = horizontal
        x_axis = np.cross(y_axis, up)
    else:
        x_axis = horizontal
        y_axis = np.cross(up, x_axis)

    # Rows of the rotation are the new basis vectors expressed in solver coordinates.
    return np.vstack([x_axis, y_axis, up]), origin


def compute(project: Project, results: Optional[Dict[str, Any]]) -> Alignment:
    """Derives the alignment implied by the project's measurements and frame picks."""
    alignment = Alignment()
    if not results:
        return alignment

    positions = set_positions(results)
    alignment.scale, alignment.residuals, alignment.notes = solve_scale(
        positions, project.measurements
    )

    basis = frame_basis(positions, project.coordinate_frame)
    if basis is not None:
        alignment.rotation, alignment.origin = basis
    elif project.coordinate_frame.is_complete():
        alignment.notes.append(
            "Coordinate frame ignored: the picked point sets were not solved, or are "
            "collinear."
        )
    return alignment


def apply(results: Dict[str, Any], alignment: Alignment) -> Dict[str, Any]:
    """Returns a copy of the results expressed in the aligned frame."""
    if not results or alignment.is_identity():
        return results

    aligned = copy.deepcopy(results)
    if aligned["points_3d"]:
        aligned["points_3d"] = alignment.apply_points(
            np.asarray(aligned["points_3d"], dtype=np.float64)
        ).tolist()

    for pose in aligned["poses"].values():
        rotation_c2w = np.asarray(pose["R"], dtype=np.float64)
        centre = np.asarray(pose["t"], dtype=np.float64)
        pose["R"] = (alignment.rotation @ rotation_c2w).tolist()
        pose["t"] = alignment.apply_points(centre)[0].tolist()

    return aligned
