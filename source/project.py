"""Project state and JSON persistence (schema v2). Contains no Qt or COLMAP dependencies."""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

SCHEMA_VERSION = 2
DEFAULT_MODEL = "SIMPLE_RADIAL"

# Supported distortion models, ordered by increasing degrees of freedom.
CAMERA_MODELS = [
    "SIMPLE_PINHOLE",
    "PINHOLE",
    "SIMPLE_RADIAL",
    "RADIAL",
    "OPENCV",
    "OPENCV_FISHEYE",
]

# Length units the user may attach to a measurement, expressed in metres.
UNITS_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}
DEFAULT_UNIT = "m"


@dataclass
class CameraGroup:
    """A set of images that share one physical camera and one set of intrinsics."""

    name: str = "Camera"
    model: str = DEFAULT_MODEL
    images: List[int] = field(default_factory=list)
    focal_length: Optional[float] = None
    locked: bool = False


@dataclass
class Measurement:
    """A known real-world distance between two point sets, used to recover scale."""

    a: int
    b: int
    distance: float
    unit: str = DEFAULT_UNIT

    @property
    def metres(self) -> float:
        return self.distance * UNITS_TO_M.get(self.unit, 1.0)


@dataclass
class CoordinateFrame:
    """Three point sets defining a Z-up frame: origin, an in-plane axis, and the plane."""

    origin: Optional[int] = None
    axis: Optional[int] = None
    axis_name: str = "x"
    plane: Optional[int] = None
    flip_up: bool = False

    def is_complete(self) -> bool:
        picks = [self.origin, self.axis, self.plane]
        return all(p is not None for p in picks) and len(set(picks)) == 3


@dataclass
class SolveSettings:
    """Which intrinsic parameter classes may vary on unlocked camera groups."""

    refine_focal: bool = True
    refine_principal_point: bool = False
    refine_distortion: bool = True


@dataclass
class Project:
    image_paths: List[str] = field(default_factory=list)
    # {img_idx: (width, height)}
    image_dimensions: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    # {set_id: {img_idx: (x, y)}}
    points: Dict[int, Dict[int, Tuple[float, float]]] = field(default_factory=dict)
    point_set_names: Dict[int, str] = field(default_factory=dict)
    camera_groups: Dict[int, CameraGroup] = field(default_factory=dict)
    measurements: List[Measurement] = field(default_factory=list)
    coordinate_frame: CoordinateFrame = field(default_factory=CoordinateFrame)
    solve_settings: SolveSettings = field(default_factory=SolveSettings)

    def next_point_set_id(self) -> int:
        return max(self.points, default=-1) + 1

    def group_of_image(self, img_idx: int) -> Optional[int]:
        for gid, group in self.camera_groups.items():
            if img_idx in group.images:
                return gid
        return None

    def add_camera_group(self, name: str, images: Optional[List[int]] = None) -> int:
        gid = max(self.camera_groups, default=-1) + 1
        self.camera_groups[gid] = CameraGroup(name=name, images=list(images or []))
        return gid

    def assign_image_to_group(self, img_idx: int, gid: int):
        """Moves an image into a group, dropping now-empty groups."""
        for other_gid, group in list(self.camera_groups.items()):
            if img_idx in group.images and other_gid != gid:
                group.images.remove(img_idx)
                if not group.images:
                    del self.camera_groups[other_gid]
        group = self.camera_groups.get(gid)
        if group is not None and img_idx not in group.images:
            group.images.append(img_idx)
            group.images.sort()

    def observation_count(self) -> int:
        return sum(len(obs) for obs in self.points.values())


def _int_keys(raw, value_parser):
    """Parses a JSON object with stringified integer keys, skipping malformed entries."""
    out = {}
    if not isinstance(raw, dict):
        return out
    for key, value in raw.items():
        try:
            parsed = value_parser(value)
        except (TypeError, ValueError):
            continue
        if parsed is not None:
            try:
                out[int(key)] = parsed
            except (TypeError, ValueError):
                continue
    return out


def _parse_dimensions(value) -> Optional[Tuple[int, int]]:
    if not (isinstance(value, list) and len(value) == 2):
        return None
    width, height = int(value[0]), int(value[1])
    return (width, height) if width > 0 and height > 0 else None


def _parse_observations(value) -> Optional[Dict[int, Tuple[float, float]]]:
    def coords(xy):
        if isinstance(xy, list) and len(xy) == 2:
            return (float(xy[0]), float(xy[1]))
        return None

    return _int_keys(value, coords)


def _parse_name(value) -> Optional[str]:
    return value.strip() or None if isinstance(value, str) else None


def _parse_group(value) -> Optional[CameraGroup]:
    if not isinstance(value, dict):
        return None
    model = value.get("model", DEFAULT_MODEL)
    focal = value.get("focal_length")
    return CameraGroup(
        name=str(value.get("name", "Camera")),
        model=model if model in CAMERA_MODELS else DEFAULT_MODEL,
        images=[int(i) for i in value.get("images", [])],
        focal_length=float(focal) if focal else None,
        locked=bool(value.get("locked", False)),
    )


def default_groups(image_paths: List[str], start: int = 0) -> Dict[int, CameraGroup]:
    """One group per image; grouping is always an explicit user decision."""
    return {
        start + i: CameraGroup(
            name=os.path.splitext(os.path.basename(path))[0], images=[start + i]
        )
        for i, path in enumerate(image_paths)
    }


def load(filename: str) -> Project:
    """Loads a project file. Raises ValueError if the file is not a valid project."""
    with open(filename, "r") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get("image_paths"), list):
        raise ValueError("Invalid project file format (missing image_paths).")
    if not isinstance(data.get("point_data"), dict):
        raise ValueError("Invalid project file format (missing point_data).")

    project = Project(
        image_paths=[str(p) for p in data["image_paths"]],
        image_dimensions=_int_keys(data.get("image_dimensions"), _parse_dimensions),
        points=_int_keys(data["point_data"], _parse_observations),
        point_set_names=_int_keys(data.get("point_set_names"), _parse_name),
        camera_groups=_int_keys(data.get("camera_groups"), _parse_group),
    )

    for entry in data.get("measurements", []) or []:
        try:
            unit = entry.get("unit", DEFAULT_UNIT)
            project.measurements.append(
                Measurement(
                    a=int(entry["a"]),
                    b=int(entry["b"]),
                    distance=float(entry["distance"]),
                    unit=unit if unit in UNITS_TO_M else DEFAULT_UNIT,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue

    frame = data.get("coordinate_frame")
    if isinstance(frame, dict):
        project.coordinate_frame = CoordinateFrame(
            origin=frame.get("origin"),
            axis=frame.get("axis"),
            axis_name="y" if frame.get("axis_name") == "y" else "x",
            plane=frame.get("plane"),
            flip_up=bool(frame.get("flip_up", False)),
        )

    settings = data.get("solve_settings")
    if isinstance(settings, dict):
        defaults = SolveSettings()
        project.solve_settings = SolveSettings(
            refine_focal=bool(settings.get("refine_focal", defaults.refine_focal)),
            refine_principal_point=bool(
                settings.get("refine_principal_point", defaults.refine_principal_point)
            ),
            refine_distortion=bool(
                settings.get("refine_distortion", defaults.refine_distortion)
            ),
        )

    # Schema v1 predates camera groups: give every image its own camera, as it had before.
    if not project.camera_groups:
        project.camera_groups = default_groups(project.image_paths)

    return project


def save(filename: str, project: Project):
    data = {
        "version": SCHEMA_VERSION,
        "image_paths": project.image_paths,
        "image_dimensions": {
            str(idx): [w, h] for idx, (w, h) in project.image_dimensions.items()
        },
        "point_data": {
            str(set_id): {str(idx): [x, y] for idx, (x, y) in obs.items()}
            for set_id, obs in project.points.items()
        },
        "point_set_names": {
            str(set_id): name for set_id, name in project.point_set_names.items()
        },
        "camera_groups": {
            str(gid): asdict(group) for gid, group in project.camera_groups.items()
        },
        "measurements": [asdict(m) for m in project.measurements],
        "coordinate_frame": asdict(project.coordinate_frame),
        "solve_settings": asdict(project.solve_settings),
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)
