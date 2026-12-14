"""COLMAP solving, result parsing and scene diagnostics. Contains no Qt dependencies."""

import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from project import Project

try:
    import pycolmap

    # COLMAP logs one line per registration attempt; keep only warnings and errors.
    pycolmap.logging.minloglevel = 2
    PYCOLMAP_AVAILABLE = True
except ImportError:
    pycolmap = None
    PYCOLMAP_AVAILABLE = False

# Structure is treated as degenerate when the smallest spread is this fraction of the largest.
DEGENERACY_RATIO = 0.01
# Fraction of points kept when measuring structure spread; see _structure_diagnostics.
STRUCTURE_CORE_PERCENTILE = 95.0
# Fixed so that re-solving an unchanged project reports the same measurements.
RANDOM_SEED = 0
# COLMAP's own sanity bounds for refined intrinsics, as IncrementalPipelineOptions uses.
MIN_FOCAL_RATIO, MAX_FOCAL_RATIO, MAX_EXTRA_PARAM = 0.1, 10.0, 1.0
# Post-refinement filtering, at COLMAP's own defaults. A point marked in two nearly
# adjacent images fits both rays perfectly yet intersects them near infinity, so an
# angle bound rather than reprojection error is what keeps it out of the scene.
FILTER_MAX_REPROJ_ERROR = 4.0
FILTER_MIN_TRI_ANGLE = 1.5
# Focal lengths this far apart on a two-focal model indicate an unconstrained solve.
FOCAL_DIVERGENCE = 0.10
MIN_TRIANGULATION_ANGLE_DEG = 2.0

INFO, WARNING, ERROR = "info", "warning", "error"


class SolveError(Exception):
    """Raised when the project cannot be solved, carrying a user-facing message."""


@dataclass
class Diagnostic:
    level: str
    message: str


@dataclass
class SolveResult:
    results: Dict[str, Any]
    reprojection_errors: Dict[int, Dict[int, Dict[str, float]]]
    diagnostics: List[Diagnostic] = field(default_factory=list)
    summary: str = ""


@dataclass
class ImageReliability:
    mean: float
    max: float
    count: int
    worst: List[Tuple[int, float]]


def image_reliability(
    errors: Dict[int, Dict[int, Dict[str, float]]], limit: int = 8
) -> Dict[int, ImageReliability]:
    """Summarises reprojection error per image, with the worst point sets first."""
    by_image: Dict[int, List[Tuple[int, float]]] = {}
    for set_id, per_image in errors.items():
        for img_idx, info in per_image.items():
            magnitude = info.get("magnitude")
            if magnitude is None:
                continue
            by_image.setdefault(img_idx, []).append((set_id, float(magnitude)))

    found: Dict[int, ImageReliability] = {}
    for img_idx, observations in by_image.items():
        magnitudes = [magnitude for _, magnitude in observations]
        worst = sorted(observations, key=lambda item: item[1], reverse=True)[:limit]
        found[img_idx] = ImageReliability(
            mean=float(np.mean(magnitudes)),
            max=float(np.max(magnitudes)),
            count=len(magnitudes),
            worst=worst,
        )
    return found


def _group_dimensions(project: Project, images: List[int]) -> Tuple[int, int]:
    """Returns the shared pixel dimensions of a camera group's images."""
    dims = {project.image_dimensions.get(idx) for idx in images}
    if None in dims or not dims:
        raise SolveError(
            "Image dimensions are missing for one or more images. "
            "Open each image once so its size can be read, then solve again."
        )
    if len(dims) > 1:
        raise SolveError(
            "A camera group contains images of differing pixel dimensions. "
            "A single camera must have one resolution; split the group in the Cameras tab."
        )
    return dims.pop()


def build_database(project: Project, db_path: str) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Writes cameras, images, keypoints and manual matches into a fresh COLMAP database.

    Returns (camera_ids by group id, keypoint index maps by image index).
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    sorted_set_ids = sorted(project.points)
    keypoint_maps: Dict[int, Dict[int, int]] = {}
    keypoints: Dict[int, List[Tuple[float, float]]] = {}
    for img_idx in range(len(project.image_paths)):
        observed = [s for s in sorted_set_ids if img_idx in project.points[s]]
        keypoint_maps[img_idx] = {set_id: k for k, set_id in enumerate(observed)}
        keypoints[img_idx] = [project.points[s][img_idx] for s in observed]

    camera_ids: Dict[int, int] = {}
    db = pycolmap.Database.open(db_path)
    try:
        with pycolmap.DatabaseTransaction(db):
            image_ids: Dict[int, int] = {}
            for gid, group in sorted(project.camera_groups.items()):
                if not group.images:
                    continue
                width, height = _group_dimensions(project, group.images)
                focal = group.focal_length or 1.2 * max(width, height)
                camera = pycolmap.Camera.create_from_model_name(
                    0, group.model, float(focal), width, height
                )
                camera.has_prior_focal_length = group.focal_length is not None
                camera_ids[gid] = db.write_camera(camera, use_camera_id=False)

                for img_idx in group.images:
                    basename = os.path.basename(project.image_paths[img_idx])
                    image_ids[img_idx] = db.write_image(
                        pycolmap.Image(name=basename, camera_id=camera_ids[gid]),
                        use_image_id=False,
                    )

            for img_idx, image_id in image_ids.items():
                coords = keypoints[img_idx]
                if not coords:
                    continue
                db.write_keypoints(
                    image_id,
                    np.array([(x, y, 1.0, 0.0) for x, y in coords], dtype=np.float32),
                )
                db.write_descriptors(
                    image_id,
                    pycolmap.FeatureDescriptors(
                        type=pycolmap.FeatureExtractorType.SIFT,
                        data=np.zeros((len(coords), 128), dtype=np.uint8),
                    ),
                )

            indices = sorted(image_ids)
            for i, idx1 in enumerate(indices):
                for idx2 in indices[i + 1 :]:
                    common = sorted(
                        set(keypoint_maps[idx1]) & set(keypoint_maps[idx2])
                    )
                    if not common:
                        continue
                    matches = np.array(
                        [
                            (keypoint_maps[idx1][s], keypoint_maps[idx2][s])
                            for s in common
                        ],
                        dtype=np.uint32,
                    )
                    db.write_matches(image_ids[idx1], image_ids[idx2], matches)
                    geometry = pycolmap.TwoViewGeometry()
                    geometry.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
                    geometry.inlier_matches = matches
                    db.write_two_view_geometry(
                        image_ids[idx1], image_ids[idx2], geometry
                    )
    finally:
        db.close()

    return camera_ids, keypoint_maps


def _pipeline_options(camera_ids: Dict[int, int]) -> "pycolmap.IncrementalPipelineOptions":
    """Mapper settings tuned for sparse manual correspondences, with intrinsics held fixed.

    Refining distortion during incremental mapping lets the two-view initialisation
    overfit its extra parameters, after which further images fail to register; the
    intrinsics are released afterwards in refine_intrinsics() instead.
    """
    options = pycolmap.IncrementalPipelineOptions()
    options.min_num_matches = 3
    options.extract_colors = False
    options.mapper.init_min_num_inliers = 3
    options.mapper.init_min_tri_angle = 1.0
    options.mapper.abs_pose_min_num_inliers = 3
    options.mapper.abs_pose_max_error = 24.0
    options.mapper.filter_min_tri_angle = 0.0
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    # Registration order and RANSAC sampling otherwise vary between runs, so the same
    # project can solve to a different number of points each time it is measured.
    options.num_threads = 1

    constant = set(camera_ids.values())
    options.constant_cameras = constant
    options.mapper.constant_cameras = constant
    return options


def _bundle_adjust(reconstruction, project: Project, constant: Set[int]):
    """Global bundle adjustment holding the given cameras' intrinsics fixed."""
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in reconstruction.reg_image_ids():
        config.add_image(image_id)
    for camera_id in constant:
        config.set_constant_cam_intrinsics(camera_id)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)

    settings = project.solve_settings
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_focal_length = settings.refine_focal
    options.refine_principal_point = settings.refine_principal_point
    options.refine_extra_params = settings.refine_distortion
    options.print_summary = False
    pycolmap.create_default_bundle_adjuster(options, config, reconstruction).solve()


def refine_intrinsics(
    reconstruction, project: Project, camera_ids: Dict[int, int]
) -> Tuple[bool, List[int]]:
    """Final global bundle adjustment that releases intrinsics on unlocked groups.

    A camera seen by only a few points can run away to an absurd focal length here,
    which the incremental mapper would have filtered but a plain bundle adjustment
    will not. Such cameras are restored and held fixed while the rest refine again.

    Returns (whether refinement ran, camera ids whose refinement was rejected).
    """
    locked = {
        camera_ids[gid]
        for gid, group in project.camera_groups.items()
        if gid in camera_ids and group.locked
    }
    unlocked = set(camera_ids.values()) - locked
    settings = project.solve_settings
    if not unlocked or not (
        settings.refine_focal
        or settings.refine_distortion
        or settings.refine_principal_point
    ):
        return False, []

    before = {
        camera_id: np.array(camera.params)
        for camera_id, camera in reconstruction.cameras.items()
    }
    _bundle_adjust(reconstruction, project, locked)

    rejected = sorted(
        camera_id
        for camera_id in unlocked
        if camera_id in reconstruction.cameras
        and reconstruction.cameras[camera_id].has_bogus_params(
            MIN_FOCAL_RATIO, MAX_FOCAL_RATIO, MAX_EXTRA_PARAM
        )
    )
    if rejected:
        for camera_id in rejected:
            reconstruction.cameras[camera_id].params = before[camera_id]
        _bundle_adjust(reconstruction, project, locked | set(rejected))

    return True, rejected


def filter_points(reconstruction, project: Project) -> Tuple[int, List[int]]:
    """Drops points the final refinement left badly conditioned.

    The incremental mapper filters after every adjustment it runs, but the refinement
    stage happens afterwards, so without this a point whose track is nearly degenerate
    can end up thousands of scene widths away.

    Returns (how many 3D points were removed, project image indices that observed them).
    """
    name_to_index = {
        os.path.basename(path): idx for idx, path in enumerate(project.image_paths)
    }
    colmap_to_index = {
        image.image_id: name_to_index[image.name]
        for image in reconstruction.images.values()
        if image.name in name_to_index
    }
    tracks = {
        p3d_id: [element.image_id for element in point.track.elements]
        for p3d_id, point in reconstruction.points3D.items()
    }
    before = reconstruction.num_points3D()
    pycolmap.ObservationManager(reconstruction).filter_all_points3D(
        FILTER_MAX_REPROJ_ERROR, FILTER_MIN_TRI_ANGLE
    )
    images = sorted(
        {
            colmap_to_index[image_id]
            for p3d_id, image_ids in tracks.items()
            if p3d_id not in reconstruction.points3D
            for image_id in image_ids
            if image_id in colmap_to_index
        }
    )
    return before - reconstruction.num_points3D(), images


def solve(
    project: Project,
    work_dir: str,
    progress: Optional[Callable[[str], None]] = None,
) -> SolveResult:
    """Runs the full two-stage pipeline and returns unaligned results plus diagnostics."""
    if not PYCOLMAP_AVAILABLE:
        raise SolveError(
            "PyCOLMAP is not installed. Install it with 'pip install pycolmap'."
        )

    report = progress or (lambda _message: None)
    if len(project.image_paths) < 2:
        raise SolveError("Need at least 2 images loaded.")
    if len(project.points) < 3:
        raise SolveError(
            f"Need at least 3 point sets defined (found {len(project.points)})."
        )

    shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir)
    db_path = os.path.join(work_dir, "database.db")
    image_dir = os.path.join(work_dir, "images")
    sparse_dir = os.path.join(work_dir, "sparse")

    report("Populating COLMAP database and matches...")
    camera_ids, keypoint_maps = build_database(project, db_path)

    report("Preparing image directory...")
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(sparse_dir, exist_ok=True)
    for path in project.image_paths:
        destination = os.path.join(image_dir, os.path.basename(path))
        if not os.path.exists(destination):
            shutil.copy2(path, destination)

    report("Running incremental mapping...")
    pycolmap.set_random_seed(RANDOM_SEED)
    try:
        reconstructions = pycolmap.incremental_mapping(
            database_path=db_path,
            image_path=image_dir,
            output_path=sparse_dir,
            options=_pipeline_options(camera_ids),
        )
    except Exception as e:
        text = str(e)
        if (
            "init_min_num_inliers" in text
            or "options.Check()" in text
            or "no initial pair" in text.lower()
        ):
            raise SolveError(
                "COLMAP could not find a valid initial image pair. Add more matching "
                "points between overlapping images so that each pair shares at least "
                "three correspondences, then try again."
            ) from e
        raise SolveError(f"Error during incremental mapping:\n{e}") from e

    if not reconstructions:
        raise SolveError("Mapping finished but produced no reconstruction models.")

    reconstruction = max(reconstructions.values(), key=lambda r: r.num_reg_images())
    if reconstruction.num_reg_images() < 2:
        raise SolveError(
            f"The largest model registered only {reconstruction.num_reg_images()} "
            "images. Need at least 2."
        )

    report("Refining intrinsics...")
    refined, rejected = refine_intrinsics(reconstruction, project, camera_ids)
    dropped, dropped_images = filter_points(reconstruction, project)

    report("Parsing results...")
    results, errors, _ = parse_results(reconstruction, project, keypoint_maps)
    diagnostics = diagnose(
        project, reconstruction, results, camera_ids, rejected, dropped, dropped_images
    )

    summary = (
        f"Found {len(reconstructions)} model(s). Largest has "
        f"{reconstruction.num_reg_images()} registered images and "
        f"{reconstruction.num_points3D()} points. Mean reprojection error "
        f"{reconstruction.compute_mean_reprojection_error():.2f} px"
        f"{'; intrinsics refined' if refined else '; intrinsics held fixed'}."
    )
    return SolveResult(results, errors, diagnostics, summary)


def parse_results(
    reconstruction, project: Project, keypoint_maps: Dict[int, Dict[int, int]]
):
    """Converts a reconstruction into plain result dictionaries keyed by image index."""
    name_to_index = {
        os.path.basename(path): idx
        for idx, path in enumerate(project.image_paths)
    }
    colmap_to_index, index_to_image = {}, {}
    for image in reconstruction.images.values():
        img_idx = name_to_index.get(image.name)
        if img_idx is not None:
            colmap_to_index[image.image_id] = img_idx
            index_to_image[img_idx] = image

    keypoint_to_set = {
        img_idx: {kp: set_id for set_id, kp in mapping.items()}
        for img_idx, mapping in keypoint_maps.items()
    }

    results: Dict[str, Any] = {
        "intrinsics": {},
        "poses": {},
        "points_3d": [],
        "point_ids": [],
        "registered_indices": [],
    }

    for img_idx in sorted(index_to_image):
        image = index_to_image[img_idx]
        camera = reconstruction.cameras[image.camera_id]
        results["intrinsics"][img_idx] = {
            "model": camera.model_name,
            "params": [float(p) for p in camera.params],
            "K": camera.calibration_matrix().tolist(),
            "group": int(image.camera_id),
        }

        pose_w2c = image.cam_from_world()
        rotation_c2w = pose_w2c.rotation.matrix().T
        results["poses"][img_idx] = {
            "R": rotation_c2w.tolist(),
            "t": (-rotation_c2w @ pose_w2c.translation).tolist(),
        }
        results["registered_indices"].append(img_idx)

    point3d_to_set: Dict[int, int] = {}
    for p3d_id, point3d in reconstruction.points3D.items():
        results["points_3d"].append(point3d.xyz.tolist())
        set_id = None
        for element in point3d.track.elements:
            img_idx = colmap_to_index.get(element.image_id)
            if img_idx is not None:
                set_id = keypoint_to_set.get(img_idx, {}).get(element.point2D_idx)
                if set_id is not None:
                    point3d_to_set[p3d_id] = set_id
                    break
        results["point_ids"].append(set_id)

    errors = _reprojection_errors(
        reconstruction, index_to_image, point3d_to_set
    )
    return results, errors, point3d_to_set


def _reprojection_errors(reconstruction, index_to_image, point3d_to_set):
    """Per-observation reprojection residuals, distortion-correct for every camera model."""
    errors: Dict[int, Dict[int, Dict[str, float]]] = {}
    for img_idx, image in index_to_image.items():
        camera = reconstruction.cameras[image.camera_id]
        pose = image.cam_from_world()
        rotation, translation = pose.rotation.matrix(), pose.translation

        observed, world, set_ids = [], [], []
        for point2d in image.points2D:
            if not point2d.has_point3D:
                continue
            set_id = point3d_to_set.get(point2d.point3D_id)
            if set_id is None:
                continue
            observed.append(point2d.xy)
            world.append(reconstruction.points3D[point2d.point3D_id].xyz)
            set_ids.append(set_id)

        if not set_ids:
            continue

        in_camera = np.asarray(world) @ rotation.T + translation
        visible = in_camera[:, 2] > 1e-6
        if not visible.any():
            continue
        projected = camera.img_from_cam(in_camera[visible])
        deltas = np.asarray(observed)[visible] - projected

        for set_id, (dx, dy) in zip(np.array(set_ids)[visible], deltas):
            errors.setdefault(int(set_id), {})[img_idx] = {
                "dx": float(dx),
                "dy": float(dy),
                "magnitude": float(np.hypot(dx, dy)),
            }
    return errors


def _connected_components(nodes: Set[int], edges: List[Tuple[int, int]]) -> int:
    """Counts connected components in the image-pair graph."""
    adjacency: Dict[int, Set[int]] = {n: set() for n in nodes}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)

    unvisited, components = set(nodes), 0
    while unvisited:
        stack, components = [unvisited.pop()], components + 1
        while stack:
            for neighbour in adjacency[stack.pop()]:
                if neighbour in unvisited:
                    unvisited.remove(neighbour)
                    stack.append(neighbour)
    return components


def _free_intrinsic_params(project: Project) -> int:
    """Counts intrinsic unknowns the solve is allowed to vary."""
    settings = project.solve_settings
    total = 0
    for group in project.camera_groups.values():
        if group.locked or not group.images:
            continue
        camera = pycolmap.Camera.create_from_model_name(0, group.model, 1.0, 2, 2)
        if settings.refine_focal:
            total += len(camera.focal_length_idxs())
        if settings.refine_principal_point:
            total += len(camera.principal_point_idxs())
        if settings.refine_distortion:
            total += len(camera.extra_params_idxs())
    return total


def presolve_diagnostics(project: Project) -> List[Diagnostic]:
    """Checks that can be made before solving, from observations alone."""
    found: List[Diagnostic] = []

    thin = [s for s, obs in project.points.items() if len(obs) < 2]
    if thin:
        found.append(
            Diagnostic(
                WARNING,
                f"{len(thin)} point set(s) are marked in only one image and cannot be "
                f"triangulated: {_brief(thin)}.",
            )
        )

    counts = {
        idx: sum(1 for obs in project.points.values() if idx in obs)
        for idx in range(len(project.image_paths))
    }
    sparse = [idx for idx, count in counts.items() if count < 3]
    if sparse:
        found.append(
            Diagnostic(
                WARNING,
                f"{len(sparse)} image(s) have fewer than 3 marked points and cannot be "
                f"registered: {_brief(sparse)}.",
            )
        )

    linked = [idx for idx, count in counts.items() if count >= 3]
    edges = [
        (a, b)
        for i, a in enumerate(linked)
        for b in linked[i + 1 :]
        if sum(1 for obs in project.points.values() if a in obs and b in obs) >= 3
    ]
    if linked:
        components = _connected_components(set(linked), edges)
        if components > 1:
            found.append(
                Diagnostic(
                    WARNING,
                    f"The images form {components} disconnected groups; each pair needs "
                    "at least 3 shared points to be linked. COLMAP will only solve the "
                    "largest group.",
                )
            )

    if PYCOLMAP_AVAILABLE:
        observations = project.observation_count()
        unknowns = (
            6 * max(len(linked) - 1, 0)
            + 3 * len(project.points)
            + _free_intrinsic_params(project)
        )
        if 2 * observations < unknowns:
            found.append(
                Diagnostic(
                    WARNING,
                    f"Only {2 * observations} measurements for {unknowns} unknowns. Mark "
                    "more points, use a simpler camera model, or lock intrinsics.",
                )
            )

    for group in project.camera_groups.values():
        if len({project.image_dimensions.get(i) for i in group.images}) > 1:
            found.append(
                Diagnostic(
                    ERROR,
                    f"Images {_brief(sorted(group.images))} are grouped but have mixed "
                    "resolutions. One camera must have a single resolution.",
                )
            )

    ungrouped = [
        idx
        for idx in range(len(project.image_paths))
        if project.group_of_image(idx) is None
    ]
    if ungrouped:
        found.append(
            Diagnostic(
                ERROR,
                f"{len(ungrouped)} image(s) belong to no camera group and will be "
                f"ignored: {_brief(ungrouped)}. Assign them in the Cameras tab.",
            )
        )

    return found


def diagnose(
    project: Project,
    reconstruction,
    results: Dict[str, Any],
    camera_ids: Dict[int, int],
    rejected: Optional[List[int]] = None,
    dropped: int = 0,
    dropped_images: Optional[List[int]] = None,
) -> List[Diagnostic]:
    """Post-solve quality and degeneracy checks."""
    found = presolve_diagnostics(project)

    if dropped:
        where = f" on image(s) {_brief(dropped_images)}" if dropped_images else ""
        found.append(
            Diagnostic(
                WARNING,
                f"{dropped} point(s) were dropped after refinement because their rays were "
                f"too parallel or their reprojection error too large{where}. Mark them from "
                "more widely separated images.",
            )
        )

    if rejected:
        images = _images_of_cameras(project, camera_ids, rejected)
        found.append(
            Diagnostic(
                WARNING,
                f"{len(images)} image(s) refined to implausible intrinsics and were held "
                f"at their starting values: {_brief(images)}. They are seen by too few "
                "points; group them with other images of the same camera or lock them.",
            )
        )

    registered = set(results["registered_indices"])
    unregistered = [
        idx
        for idx in range(len(project.image_paths))
        if idx not in registered
        and sum(1 for obs in project.points.values() if idx in obs) >= 3
    ]
    if unregistered:
        found.append(
            Diagnostic(
                WARNING,
                f"{len(unregistered)} image(s) with enough points failed to register: "
                f"{_brief(unregistered)}. They likely share too few points with the rest.",
            )
        )

    mean_error = reconstruction.compute_mean_reprojection_error()
    found.append(
        Diagnostic(
            WARNING if mean_error > 3.0 else INFO,
            f"Mean reprojection error {mean_error:.2f} px across "
            f"{reconstruction.num_points3D()} points.",
        )
    )

    found.extend(_structure_diagnostics(results["points_3d"]))
    found.extend(_triangulation_diagnostics(reconstruction))
    found.extend(_intrinsic_diagnostics(project, reconstruction, camera_ids))
    return found


def _structure_diagnostics(points: List[List[float]]) -> List[Diagnostic]:
    """Flags planar or collinear point clouds, which leave intrinsics weakly constrained.

    The spread is measured over the inlier core rather than every point: one poorly
    triangulated point can sit orders of magnitude away and would dominate the singular
    values, making any scene look collinear.
    """
    xyz = np.asarray(points, dtype=np.float64)
    if len(xyz) < 4:
        return []

    found = []
    radii = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
    core = xyz[radii <= np.percentile(radii, STRUCTURE_CORE_PERCENTILE)]
    if len(core) < 4:
        core = xyz
    spread = np.linalg.svd(core - core.mean(axis=0), compute_uv=False)
    if spread[0] <= 0:
        return found

    if spread[1] / spread[0] < DEGENERACY_RATIO:
        found.append(
            Diagnostic(
                ERROR,
                "The solved points are almost collinear, which cannot define a 3D scene. "
                "Mark points spread across all three dimensions.",
            )
        )
    elif spread[2] / spread[0] < DEGENERACY_RATIO:
        found.append(
            Diagnostic(
                WARNING,
                f"The solved points are almost planar (thickness {spread[2] / spread[0]:.4f} "
                "of width). Focal length and distortion are weakly constrained here; lock "
                "the camera intrinsics or mark points off the plane.",
            )
        )
    return found


def _triangulation_diagnostics(reconstruction) -> List[Diagnostic]:
    """Reports the median triangulation angle, a proxy for baseline strength."""
    centres = {
        image.image_id: image.projection_center()
        for image in reconstruction.images.values()
    }
    angles = []
    for point3d in reconstruction.points3D.values():
        observers = [
            centres[e.image_id]
            for e in point3d.track.elements
            if e.image_id in centres
        ]
        if len(observers) >= 2:
            angles.append(
                max(
                    pycolmap.calculate_triangulation_angle(a, b, point3d.xyz)
                    for i, a in enumerate(observers)
                    for b in observers[i + 1 :]
                )
            )
    if not angles:
        return []

    median = np.degrees(np.median(angles))
    if median < MIN_TRIANGULATION_ANGLE_DEG:
        return [
            Diagnostic(
                WARNING,
                f"Median triangulation angle is only {median:.1f} degrees. The camera "
                "positions are too similar for reliable depth; shoot from wider angles.",
            )
        ]
    return [Diagnostic(INFO, f"Median triangulation angle {median:.1f} degrees.")]


def _intrinsic_diagnostics(
    project: Project, reconstruction, camera_ids: Dict[int, int]
) -> List[Diagnostic]:
    """Warns when independent focal lengths diverge, a silent sign of a weak solve."""
    found = []
    for gid, group in project.camera_groups.items():
        camera_id = camera_ids.get(gid)
        if group.locked or camera_id not in reconstruction.cameras:
            continue
        camera = reconstruction.cameras[camera_id]
        indices = camera.focal_length_idxs()
        if len(indices) < 2:
            continue
        fx, fy = camera.params[indices[0]], camera.params[indices[1]]
        if abs(fx - fy) / max(fx, fy) > FOCAL_DIVERGENCE:
            found.append(
                Diagnostic(
                    WARNING,
                    f"Image(s) {_brief(sorted(group.images))} solved to fx={fx:.0f} and "
                    f"fy={fy:.0f}. Sparse manual points rarely separate the two; prefer a "
                    "shared-focal model such as SIMPLE_RADIAL.",
                )
            )
    return found


def _images_of_cameras(
    project: Project, camera_ids: Dict[int, int], cameras: Sequence[int]
) -> List[int]:
    """Project image indices belonging to the given COLMAP camera ids."""
    gid_of = {camera_id: gid for gid, camera_id in camera_ids.items()}
    images: List[int] = []
    seen = set()
    for camera_id in cameras:
        group = project.camera_groups.get(gid_of.get(camera_id))
        if not group:
            continue
        for idx in group.images:
            if idx not in seen:
                seen.add(idx)
                images.append(idx)
    return sorted(images)


def _brief(values: Sequence[Any], limit: Optional[int] = None) -> str:
    if limit is not None:
        shown, rest = values[:limit], values[limit:]
        text = ", ".join(str(v) for v in shown)
        return text + (", ..." if rest else "")
    return ", ".join(str(v) for v in values)
