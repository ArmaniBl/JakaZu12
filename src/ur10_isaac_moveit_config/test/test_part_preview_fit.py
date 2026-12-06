"""Known CAD/scan poses test automatic fitting without robot or camera access."""
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from welding_sim.part_preview_fit import fit_preview, mesh_arrays, sample_supported_surface, top_surface, workpiece_points
from welding_sim.workpiece_model import preview_object,PREVIEW_TYPE

MODEL=Path(__file__).resolve().parent/'fixtures/slotted-88x40x5.json'
CATALOG = Path(__file__).resolve().parents[2]/'jaka_zu12_moveit_config/config/workpiece_models'


class PartPreviewTests(unittest.TestCase):
    def setUp(self):
        self.model=json.loads(MODEL.read_text())
        self.vertices,self.surface=top_surface(self.model['vertices_mm'],self.model['triangles'])

    def test_startup_is_real_mesh_not_cube(self):
        obj=preview_object(self.model)
        self.assertEqual(obj.id,'welding_workpiece')
        self.assertEqual(obj.type.key,PREVIEW_TYPE)
        self.assertFalse(obj.primitives)
        self.assertEqual(len(obj.meshes),1)
        np.testing.assert_allclose(np.ptp(self.vertices,axis=0),[.04,.088,.005],atol=1e-7)

    def test_recovers_pose_with_background_and_noise(self):
        rng=np.random.default_rng(13)
        rotation=Rotation.from_euler('xyz',[3.,-4.,32.],degrees=True).as_matrix()
        translation=np.array([-.3,-.7,.01])
        measured=self.surface@rotation.T+translation+rng.normal(0,.00015,self.surface.shape)
        measured=measured[rng.choice(len(measured),int(len(measured)*.85),False)]
        background=np.column_stack([rng.uniform(-.12,-.09,150),rng.uniform(-.71,-.68,150),rng.normal(.015,.0003,150)])
        transform,quality=fit_preview(np.vstack([measured,background]),self.model['vertices_mm'],self.model['triangles'])
        self.assertLess(np.linalg.norm(transform[:3,3]-translation),.002)
        error=Rotation.from_matrix(transform[:3,:3]@rotation.T).magnitude()
        self.assertLess(np.degrees(error),3.)
        self.assertGreater(quality['model_coverage'],.9)
        self.assertFalse(quality['execution_ready'])

    def test_mismatched_surface_does_not_move_model(self):
        scan=self.surface.copy();scan[:,:2]*=4
        with self.assertRaises(ValueError):
            fit_preview(scan,self.model['vertices_mm'],self.model['triangles'])

    def test_side_view_can_refine_pose_from_about_half_the_plate(self):
        rotation = Rotation.from_euler('z', 32., degrees=True).as_matrix()
        translation = np.array([-.3, -.7, .01])
        reference = np.eye(4)
        reference[:3,:3] = rotation
        reference[:3,3] = translation + [.002, 0., 0.]
        visible = self.surface[self.surface[:,0] < .001]
        self.assertLess(len(visible) / len(self.surface), .55)
        transform, quality = fit_preview(visible @ rotation.T + translation,
                                         self.model['vertices_mm'], self.model['triangles'], reference)
        self.assertTrue(quality['partial_surface'])
        self.assertGreaterEqual(quality['model_coverage'], .50)
        np.testing.assert_allclose(transform[:3,3], translation, atol=.001)

    def test_small_partial_strip_is_not_a_full_match(self):
        measured=self.surface[self.surface[:,0]>.014]
        with self.assertRaises(ValueError):
            fit_preview(measured,self.model['vertices_mm'],self.model['triangles'])

    def test_wave_outline_fits_three_edges_and_discards_table_points(self):
        model = json.loads((CATALOG / '05-wave-butt.json').read_text())
        x = np.linspace(-.10, .10, 125)
        y = np.linspace(-.051, .051, 75)
        edges = np.concatenate([
            np.column_stack((x, np.full_like(x, side))) for side in (-.06, .06)
        ] + [np.column_stack((np.full_like(y, -.10), y))])
        rotation = Rotation.from_euler('z', 11., degrees=True).as_matrix()
        translation = np.array([-.023, -.784, .010])
        surface = np.column_stack((edges, np.full(len(edges), .006))) @ rotation.T + translation
        tx, ty = np.meshgrid(np.linspace(-.3, .15, 70), np.linspace(-1., -.6, 70))
        tabletop = np.column_stack((tx.ravel(), ty.ravel(), np.full(tx.size, .010)))
        noise = np.array([[-.24, -.82, .016], [.074, -.66, .016]])
        cloud = np.concatenate((tabletop, noise, surface))
        reference = np.eye(4)
        reference[:3, 3] = [-.285, -.690, .010]

        np.testing.assert_array_equal(workpiece_points(cloud, .010), surface)
        transform, quality = fit_preview(cloud, model['vertices_mm'], model['triangles'],
                                         reference, table_top=.010, wave_outline=True)
        np.testing.assert_allclose(transform[:3, 3], translation, atol=.001)
        np.testing.assert_allclose(transform[:3, :3], rotation, atol=.01)
        self.assertEqual(quality['outline_sides'], 3)
        self.assertFalse(quality['execution_ready'])
        json.dumps(quality)


class RaisedPartPreviewTests(unittest.TestCase):
    def test_pipe_arc_updates_position_when_base_plate_is_occluded(self):
        model = json.loads((CATALOG / '04-pipe-plate.json').read_text())
        vertices, faces = mesh_arrays(model['vertices_mm'], model['triangles'])
        surface = sample_supported_surface(vertices, faces)
        arc = surface[(surface[:, 2] > .010) & (surface[:, 0] > .004)]
        reference = np.eye(4)
        reference[:3, :3] = Rotation.from_euler('z', 8., degrees=True).as_matrix()
        translation = np.array([-.073, -.742, .010])
        reference[:3, 3] = translation + [-.15, .02, 0.]
        scan = arc @ reference[:3, :3].T + translation

        transform, quality = fit_preview(scan, model['vertices_mm'], model['triangles'],
                                         reference, table_top=translation[2], allow_pipe_view=True)

        np.testing.assert_allclose(transform[:3, 3], translation, atol=.002)
        np.testing.assert_allclose(transform[:3, :3], reference[:3, :3])
        self.assertEqual(quality['yaw_source'], 'current_scene')
        self.assertFalse(quality['execution_ready'])

    def test_recovers_moved_cad_from_one_side(self):
        rotation = Rotation.from_euler('z', 19., degrees=True).as_matrix()
        translation = np.array([-.27, -.71, .012])
        reference = np.eye(4)
        reference[:3, :3] = rotation
        reference[:3, 3] = translation + [.10, .07, 0.]
        rng = np.random.default_rng(22)
        for name in ('02-tee-gusset', '04-pipe-plate'):
            with self.subTest(name=name):
                model = json.loads((CATALOG / f'{name}.json').read_text())
                vertices, faces = mesh_arrays(model['vertices_mm'], model['triangles'])
                surface = sample_supported_surface(vertices, faces)
                visible = surface[surface[:, 1] < np.median(surface[:, 1])]
                self.assertLessEqual(len(visible) / len(surface), .5)
                scan = visible @ rotation.T + translation + rng.normal(0, .00035, visible.shape)
                transform, quality = fit_preview(scan, model['vertices_mm'], model['triangles'],
                                                 reference, table_top=translation[2])
                np.testing.assert_allclose(transform[:3, 3], translation, atol=.004)
                error = Rotation.from_matrix(transform[:3, :3] @ rotation.T).magnitude()
                self.assertLess(np.degrees(error), 4.)
                self.assertGreater(quality['scan_coverage'], .95)
                self.assertFalse(quality['execution_ready'])

    def test_flat_scan_does_not_move_raised_model(self):
        model = json.loads((CATALOG / '04-pipe-plate.json').read_text())
        x, y = np.meshgrid(np.linspace(-.1, .1, 80), np.linspace(-.06, .06, 50))
        scan = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .008)))
        with self.assertRaisesRegex(ValueError, 'above the base'):
            fit_preview(scan, model['vertices_mm'], model['triangles'], table_top=0.)


if __name__=='__main__':unittest.main()
