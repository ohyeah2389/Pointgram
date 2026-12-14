"""Synthetic-scene tests for the solver, alignment and project modules.

Run with: python -m unittest discover -s tests
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "source"))

import alignment
import project as project_io
import solver
from project import CameraGroup, CoordinateFrame, Measurement, Project

WIDTH, HEIGHT = 1600, 1200
# Ground truth for the camera that generates the observations.
TRUE_FOCAL = 1500.0
TRUE_PARAMS = [TRUE_FOCAL, TRUE_FOCAL, 800.0, 600.0, -0.08, 0.01, 0.0, 0.0]
NOISE_PX = 0.3


def make_scene(planar: bool = False, num_points: int = 40, num_views: int = 5):
    """Builds a Project whose observations come from a known OPENCV camera.

    Returns (project, true 3D points). Image files are empty placeholders; COLMAP only
    needs them to exist because colour extraction is disabled.
    """
    import pycolmap

    rng = np.random.default_rng(0)
    truth = rng.uniform(-1.0, 1.0, (num_points, 3))
    if planar:
        truth[:, 2] = 0.0
    truth[:, 2] += 6.0

    camera = pycolmap.Camera(
        model=pycolmap.CameraModelId.OPENCV,
        width=WIDTH,
        height=HEIGHT,
        params=np.array(TRUE_PARAMS),
    )

    image_dir = tempfile.mkdtemp(prefix="pointgram_images_")
    paths = []
    for i in range(num_views):
        path = os.path.join(image_dir, f"img{i}.jpg")
        open(path, "wb").close()
        paths.append(path)

    scene = Project(
        image_paths=paths,
        image_dimensions={i: (WIDTH, HEIGHT) for i in range(num_views)},
        camera_groups={0: CameraGroup(name="Camera", images=list(range(num_views)))},
    )

    for i, angle in enumerate(np.linspace(-0.5, 0.5, num_views)):
        rotation = pycolmap.Rotation3d(np.array([0.0, angle, 0.0])).matrix()
        centre = np.array([np.sin(angle) * 5.0, 0.15 * angle, 6.0 - np.cos(angle) * 5.0])
        translation = -rotation @ centre
        for set_id, point in enumerate(truth):
            in_camera = rotation @ point + translation
            if in_camera[2] <= 0:
                continue
            xy = camera.img_from_cam(in_camera.reshape(1, 3))[0]
            if 0 <= xy[0] < WIDTH and 0 <= xy[1] < HEIGHT:
                scene.points.setdefault(set_id, {})[i] = tuple(
                    xy + rng.normal(0, NOISE_PX, 2)
                )

    return scene, truth


@unittest.skipUnless(solver.PYCOLMAP_AVAILABLE, "PyCOLMAP is required")
class StagedSolveTest(unittest.TestCase):
    """The two-stage solve exists because refining distortion during mapping fails."""

    @classmethod
    def setUpClass(cls):
        cls.work_dirs = []

    @classmethod
    def tearDownClass(cls):
        for path in cls.work_dirs:
            shutil.rmtree(path, ignore_errors=True)

    def solve(self, scene: Project) -> solver.SolveResult:
        work_dir = os.path.join(tempfile.mkdtemp(prefix="pointgram_work_"), "colmap")
        self.work_dirs.append(os.path.dirname(work_dir))
        return solver.solve(scene, work_dir)

    def solved_focal(self, result: solver.SolveResult) -> float:
        intrinsics = next(iter(result.results["intrinsics"].values()))
        return intrinsics["params"][0]

    def test_simple_radial_recovers_focal_and_all_views(self):
        scene, _ = make_scene()
        scene.camera_groups[0].model = "SIMPLE_RADIAL"
        result = self.solve(scene)

        self.assertEqual(len(result.results["registered_indices"]), 5)
        self.assertAlmostEqual(
            self.solved_focal(result) / TRUE_FOCAL, 1.0, delta=0.02
        )
        # One shared camera means every image reports the same intrinsics.
        groups = {i["group"] for i in result.results["intrinsics"].values()}
        self.assertEqual(len(groups), 1)

    def test_locked_intrinsics_are_untouched(self):
        scene, _ = make_scene()
        scene.camera_groups[0].model = "SIMPLE_RADIAL"
        scene.camera_groups[0].focal_length = 1234.0
        scene.camera_groups[0].locked = True
        result = self.solve(scene)

        self.assertEqual(self.solved_focal(result), 1234.0)

    def test_high_dof_model_still_registers_every_view(self):
        """OPENCV free-running during mapping drops views; staged solving must not."""
        scene, _ = make_scene()
        scene.camera_groups[0].model = "OPENCV"
        result = self.solve(scene)

        self.assertEqual(len(result.results["registered_indices"]), 5)

    def test_reprojection_errors_are_small(self):
        scene, _ = make_scene()
        result = self.solve(scene)
        magnitudes = [
            obs["magnitude"]
            for per_image in result.reprojection_errors.values()
            for obs in per_image.values()
        ]
        self.assertGreater(len(magnitudes), 100)
        self.assertLess(float(np.median(magnitudes)), 1.0)

    def test_planar_scene_is_flagged(self):
        scene, _ = make_scene(planar=True)
        result = self.solve(scene)
        messages = " ".join(d.message for d in result.diagnostics)
        self.assertIn("planar", messages)

    def test_solving_twice_gives_the_same_answer(self):
        scene, _ = make_scene()
        first, second = self.solve(scene), self.solve(scene)
        self.assertEqual(first.summary, second.summary)
        np.testing.assert_allclose(
            first.results["points_3d"], second.results["points_3d"]
        )

    def test_volumetric_scene_is_not_flagged_as_planar(self):
        scene, _ = make_scene()
        result = self.solve(scene)
        messages = " ".join(d.message for d in result.diagnostics)
        self.assertNotIn("planar", messages)

    def test_measurement_rescales_scene_to_metres(self):
        scene, truth = make_scene()
        result = self.solve(scene)
        positions = alignment.set_positions(result.results)
        pair = sorted(positions)[:2]
        target = float(np.linalg.norm(truth[pair[0]] - truth[pair[1]]))
        scene.measurements.append(
            Measurement(a=pair[0], b=pair[1], distance=target, unit="m")
        )

        aligned = alignment.apply(
            result.results, alignment.compute(scene, result.results)
        )
        scaled = alignment.set_positions(aligned)
        self.assertAlmostEqual(
            float(np.linalg.norm(scaled[pair[0]] - scaled[pair[1]])), target, places=6
        )

        # A third point's distance should now also match the true scene.
        other = sorted(positions)[2]
        expected = float(np.linalg.norm(truth[pair[0]] - truth[other]))
        self.assertAlmostEqual(
            float(np.linalg.norm(scaled[pair[0]] - scaled[other])),
            expected,
            delta=0.05 * expected,
        )


class ScaleTest(unittest.TestCase):
    def test_geometric_mean_of_inconsistent_measurements(self):
        positions = {0: np.zeros(3), 1: np.array([1.0, 0, 0]), 2: np.array([2.0, 0, 0])}
        measurements = [
            Measurement(a=0, b=1, distance=2.0, unit="m"),
            Measurement(a=0, b=2, distance=8.0, unit="m"),  # implies scale 4
        ]
        scale, residuals, _ = alignment.solve_scale(positions, measurements)

        self.assertAlmostEqual(scale, np.sqrt(2.0 * 4.0), places=9)
        self.assertGreater(residuals[0], 0)  # first measurement over-scaled
        self.assertLess(residuals[1], 0)

    def test_units_convert_to_metres(self):
        positions = {0: np.zeros(3), 1: np.array([1.0, 0, 0])}
        scale, _, _ = alignment.solve_scale(
            positions, [Measurement(a=0, b=1, distance=250.0, unit="mm")]
        )
        self.assertAlmostEqual(scale, 0.25, places=9)

    def test_unsolved_point_sets_are_skipped(self):
        scale, residuals, notes = alignment.solve_scale(
            {0: np.zeros(3)}, [Measurement(a=0, b=9, distance=1.0, unit="m")]
        )
        self.assertEqual(scale, 1.0)
        self.assertFalse(residuals)
        self.assertTrue(notes)


class FrameTest(unittest.TestCase):
    def setUp(self):
        # A right triangle lying in a plane tilted away from every axis.
        self.positions = {
            0: np.array([1.0, 2.0, 3.0]),
            1: np.array([2.0, 2.5, 3.5]),
            2: np.array([1.0, 3.0, 3.2]),
        }

    def align(self, **kwargs):
        frame = CoordinateFrame(origin=0, axis=1, plane=2, **kwargs)
        rotation, origin = alignment.frame_basis(self.positions, frame)
        moved = alignment.Alignment(rotation=rotation, origin=origin)
        return {k: moved.apply_points(v)[0] for k, v in self.positions.items()}

    def test_origin_lands_at_zero_and_axis_on_x(self):
        moved = self.align()
        np.testing.assert_allclose(moved[0], np.zeros(3), atol=1e-9)
        self.assertGreater(moved[1][0], 0)
        self.assertAlmostEqual(moved[1][1], 0.0, places=9)
        self.assertAlmostEqual(moved[1][2], 0.0, places=9)

    def test_all_three_picks_are_coplanar_at_z_zero(self):
        moved = self.align()
        for point in moved.values():
            self.assertAlmostEqual(point[2], 0.0, places=9)

    def test_axis_can_define_y_instead(self):
        moved = self.align(axis_name="y")
        self.assertGreater(moved[1][1], 0)
        self.assertAlmostEqual(moved[1][0], 0.0, places=9)

    def test_flip_up_reverses_the_normal(self):
        default = alignment.frame_basis(
            self.positions, CoordinateFrame(origin=0, axis=1, plane=2)
        )[0]
        flipped = alignment.frame_basis(
            self.positions, CoordinateFrame(origin=0, axis=1, plane=2, flip_up=True)
        )[0]
        np.testing.assert_allclose(default[2], -flipped[2], atol=1e-9)

    def test_rotation_is_orthonormal(self):
        rotation = alignment.frame_basis(
            self.positions, CoordinateFrame(origin=0, axis=1, plane=2)
        )[0]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=9)

    def test_incomplete_or_degenerate_picks_return_none(self):
        self.assertIsNone(
            alignment.frame_basis(self.positions, CoordinateFrame(origin=0, axis=1))
        )
        collinear = {0: np.zeros(3), 1: np.array([1.0, 0, 0]), 2: np.array([2.0, 0, 0])}
        self.assertIsNone(
            alignment.frame_basis(collinear, CoordinateFrame(origin=0, axis=1, plane=2))
        )

    def test_poses_follow_the_points(self):
        results = {
            "points_3d": [self.positions[i].tolist() for i in sorted(self.positions)],
            "point_ids": sorted(self.positions),
            "poses": {0: {"R": np.eye(3).tolist(), "t": self.positions[0].tolist()}},
            "intrinsics": {},
            "registered_indices": [0],
        }
        frame = CoordinateFrame(origin=0, axis=1, plane=2)
        scene = Project(points={k: {} for k in self.positions}, coordinate_frame=frame)
        aligned = alignment.apply(results, alignment.compute(scene, results))

        # The camera sat on the frame origin, so it must end up there.
        np.testing.assert_allclose(aligned["poses"][0]["t"], np.zeros(3), atol=1e-9)


class ProjectFileTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="pointgram_project_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def path(self, name: str) -> str:
        return os.path.join(self.dir, name)

    def test_round_trip_preserves_every_field(self):
        original = Project(
            image_paths=["a.jpg", "b.jpg"],
            image_dimensions={0: (100, 80), 1: (100, 80)},
            points={3: {0: (1.5, 2.5), 1: (3.5, 4.5)}},
            point_set_names={3: "wheel"},
            camera_groups={
                0: CameraGroup(
                    name="Body", model="RADIAL", images=[0, 1], focal_length=900.0, locked=True
                )
            },
            measurements=[Measurement(a=3, b=4, distance=12.0, unit="in")],
            coordinate_frame=CoordinateFrame(origin=3, axis=4, axis_name="y", plane=5, flip_up=True),
        )
        original.solve_settings.refine_distortion = False

        project_io.save(self.path("p.json"), original)
        loaded = project_io.load(self.path("p.json"))

        self.assertEqual(loaded.points, original.points)
        self.assertEqual(loaded.image_dimensions, original.image_dimensions)
        self.assertEqual(loaded.camera_groups, original.camera_groups)
        self.assertEqual(loaded.measurements, original.measurements)
        self.assertEqual(loaded.coordinate_frame, original.coordinate_frame)
        self.assertEqual(loaded.solve_settings, original.solve_settings)

    def test_v1_file_gains_one_camera_group_per_image(self):
        import json

        with open(self.path("v1.json"), "w") as f:
            json.dump(
                {
                    "image_paths": ["one.jpg", "two.jpg"],
                    "point_data": {"0": {"0": [1.0, 2.0], "1": [3.0, 4.0]}},
                    "point_set_names": {"0": "nose"},
                    "image_dimensions": {"0": [640, 480], "1": [640, 480]},
                },
                f,
            )

        loaded = project_io.load(self.path("v1.json"))
        self.assertEqual(len(loaded.camera_groups), 2)
        self.assertEqual(
            [g.images for g in loaded.camera_groups.values()], [[0], [1]]
        )
        self.assertEqual(loaded.point_set_names[0], "nose")
        self.assertEqual(loaded.points[0][1], (3.0, 4.0))

    def test_malformed_entries_are_skipped_not_fatal(self):
        import json

        with open(self.path("bad.json"), "w") as f:
            json.dump(
                {
                    "image_paths": ["one.jpg"],
                    "point_data": {"0": {"0": [1.0, 2.0], "x": [3.0, 4.0]}},
                    "image_dimensions": {"0": [0, 480]},
                    "measurements": [{"a": 1}],
                },
                f,
            )

        loaded = project_io.load(self.path("bad.json"))
        self.assertEqual(list(loaded.points[0]), [0])
        self.assertFalse(loaded.image_dimensions)
        self.assertFalse(loaded.measurements)

    def test_invalid_file_raises(self):
        import json

        with open(self.path("nope.json"), "w") as f:
            json.dump({"nothing": True}, f)
        with self.assertRaises(ValueError):
            project_io.load(self.path("nope.json"))


class GroupingTest(unittest.TestCase):
    def test_assigning_an_image_empties_and_drops_its_old_group(self):
        scene = Project(image_paths=["a.jpg", "b.jpg"])
        first = scene.add_camera_group("A", [0])
        second = scene.add_camera_group("B", [1])

        scene.assign_image_to_group(0, second)
        self.assertNotIn(first, scene.camera_groups)
        self.assertEqual(scene.camera_groups[second].images, [0, 1])
        self.assertEqual(scene.group_of_image(0), second)


class DiagnosticsTest(unittest.TestCase):
    def test_single_view_point_sets_and_sparse_images_are_reported(self):
        scene = Project(
            image_paths=["a.jpg", "b.jpg"],
            image_dimensions={0: (10, 10), 1: (10, 10)},
            points={0: {0: (1.0, 1.0)}},
            camera_groups={0: CameraGroup(images=[0, 1])},
        )
        messages = " ".join(d.message for d in solver.presolve_diagnostics(scene))
        self.assertIn("only one image", messages)
        self.assertIn("fewer than 3 marked points", messages)

    def test_disconnected_images_are_reported(self):
        # Two pairs that share no point sets with each other.
        points = {}
        for set_id in range(3):
            points[set_id] = {0: (1.0, 1.0), 1: (2.0, 2.0)}
        for set_id in range(3, 6):
            points[set_id] = {2: (1.0, 1.0), 3: (2.0, 2.0)}
        scene = Project(
            image_paths=["a", "b", "c", "d"],
            image_dimensions={i: (10, 10) for i in range(4)},
            points=points,
            camera_groups={0: CameraGroup(images=[0, 1, 2, 3])},
        )
        messages = " ".join(d.message for d in solver.presolve_diagnostics(scene))
        self.assertIn("2 disconnected groups", messages)

    def test_mixed_resolution_group_is_an_error(self):
        scene = Project(
            image_paths=["a", "b"],
            image_dimensions={0: (10, 10), 1: (20, 20)},
            camera_groups={0: CameraGroup(name="Mixed", images=[0, 1])},
        )
        found = solver.presolve_diagnostics(scene)
        self.assertTrue(
            any(d.level == solver.ERROR and "resolutions" in d.message for d in found)
        )

    def test_ungrouped_images_are_an_error(self):
        scene = Project(image_paths=["a", "b"], image_dimensions={0: (10, 10)})
        found = solver.presolve_diagnostics(scene)
        self.assertTrue(
            any(d.level == solver.ERROR and "no camera group" in d.message for d in found)
        )

    def test_rejected_cameras_are_named_by_image_index(self):
        scene = Project(
            image_paths=["long_filename_a.jpg", "long_filename_b.jpg", "c.jpg"],
            image_dimensions={i: (10, 10) for i in range(3)},
            camera_groups={
                0: CameraGroup(name="long_filename_a", images=[0]),
                1: CameraGroup(name="long_filename_b", images=[1]),
                2: CameraGroup(name="c", images=[2]),
            },
        )

        class Reconstruction:
            def compute_mean_reprojection_error(self):
                return 0.5

            def num_points3D(self):
                return 0

            images = {}
            cameras = {}
            points3D = {}

        found = solver.diagnose(
            scene,
            Reconstruction(),
            {"registered_indices": [0, 1, 2], "points_3d": []},
            {0: 10, 1: 11, 2: 12},
            rejected=[10, 11],
            dropped=2,
            dropped_images=[0, 2],
        )
        implausible = next(d.message for d in found if "implausible" in d.message)
        self.assertIn("0, 1", implausible)
        self.assertNotIn("long_filename", implausible)
        dropped = next(d.message for d in found if "dropped" in d.message)
        self.assertIn("0, 2", dropped)

    def test_collinear_structure_is_an_error(self):
        line = [[float(i), 0.0, 0.0] for i in range(10)]
        found = solver._structure_diagnostics(line)
        self.assertEqual(found[0].level, solver.ERROR)
        self.assertIn("collinear", found[0].message)

    def test_one_distant_point_does_not_make_a_solid_scene_look_collinear(self):
        rng = np.random.default_rng(0)
        cloud = rng.uniform(-1.0, 1.0, size=(60, 3)).tolist()
        cloud.append([90000.0, 90000.0, 90000.0])
        found = solver._structure_diagnostics(cloud)
        self.assertEqual([], [d for d in found if d.level == solver.ERROR])

    def test_a_genuinely_planar_scene_is_still_flagged_despite_an_outlier(self):
        rng = np.random.default_rng(0)
        plane = rng.uniform(-1.0, 1.0, size=(60, 3))
        plane[:, 2] = 0.0
        cloud = plane.tolist() + [[90000.0, 90000.0, 0.0]]
        messages = " ".join(d.message for d in solver._structure_diagnostics(cloud))
        self.assertIn("planar", messages)


class ReliabilityTest(unittest.TestCase):
    def test_errors_are_summarised_per_image(self):
        errors = {
            10: {0: {"magnitude": 0.5}, 1: {"magnitude": 4.0}},
            11: {0: {"magnitude": 0.7}},
            12: {1: {"magnitude": 2.0}},
        }
        found = solver.image_reliability(errors)
        self.assertAlmostEqual(found[0].mean, 0.6)
        self.assertEqual(found[0].max, 0.7)
        self.assertEqual(found[0].count, 2)
        self.assertEqual(found[1].worst[0], (10, 4.0))
        self.assertEqual(found[1].count, 2)

    def test_worst_list_is_capped(self):
        errors = {i: {0: {"magnitude": float(i)}} for i in range(20)}
        found = solver.image_reliability(errors, limit=3)
        self.assertEqual([set_id for set_id, _ in found[0].worst], [19, 18, 17])


if __name__ == "__main__":
    unittest.main(verbosity=2)
