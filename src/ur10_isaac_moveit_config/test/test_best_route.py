import unittest
from types import SimpleNamespace as NS
from copy import deepcopy
from unittest.mock import Mock, patch
from moveit_msgs.msg import RobotState,RobotTrajectory
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from welding_sim.runner import PROBE_STANDOFF_M, WeldingRunner
from welding_sim.profiles import ISAAC, JAKA
from welding_sim.geometry import FaceContour
from test_table_limits import TableLimitsTests
import numpy as np
class BestRouteTests(unittest.TestCase):
 def setUp(self):
  self.clearance = Mock()
  self.clearance.minimum.return_value = dict(clearance_m=.020, link='Link_5', stage='complete')
  patcher = patch('welding_sim.runner.TableClearance', return_value=self.clearance)
  patcher.start()
  self.addCleanup(patcher.stop)

 def test_front_sections_cover_entire_selected_seam_in_both_directions(self):
  from scipy.spatial.transform import Rotation
  vertices = np.array([[0.,0.,0.],[.1,0.,0.],[.1,.03,0.],[.12,.03,0.]])
  edge = FaceContour('seam_tee_base_front', vertices, np.array([0.,0.,1.]), kind='weld',
                     segment_normals=np.array([[0.,1.,1.],[-1.,0.,1.],[0.,1.,1.]])/np.sqrt(2.))
  seam, points, nominal = edge.path(begin=.05, finish=.95, offset=.01)
  for direction in (1, -1):
   joint, tcp = seam[::direction], points[::direction]
   parts = WeldingRunner.front_sections(edge, joint, nominal, 90., 60., offset=.01, vertical_clearance=.01)
   self.assertEqual(len(parts), 3)
   self.assertEqual(len({part[0].id for part in parts}), 3)
   np.testing.assert_allclose(np.concatenate([parts[0][1], *(part[1][1:] for part in parts[1:])]), joint)
   for _, actual, shifted, quaternions in parts:
    np.testing.assert_allclose(np.diff(shifted-actual, axis=0), 0., atol=1e-12)
    look = actual-shifted
    look /= np.linalg.norm(look,axis=1,keepdims=True)
    np.testing.assert_allclose(Rotation.from_quat(quaternions).as_matrix()[:,:,2], look, atol=1e-12)

 def test_steered_front_keeps_the_full_seam_and_aims_into_the_joint(self):
  from scipy.spatial.transform import Rotation
  front=np.array([0.,1.,1.])
  vertices=np.array([[0.,0.,0.],[.17,0.,0.],[.17,.039,0.],
                     [.178,.039,0.],[.178,0.,0.],[.2,0.,0.]])
  edge=FaceContour('seam_tee_base_front', vertices, np.array([0.,0.,1.]), kind='weld',
                   segment_normals=np.array([front,[-1.,0.,1.],front,[1.,0.,1.],front])/np.sqrt(2.))
  seam,_,nominal=edge.path(offset=.015)
  sections=WeldingRunner.front_sections(edge,seam,nominal,0.,25.,offset=.015,
                                        vertical_clearance=.011,steered=True)
  self.assertEqual(len(sections),5)
  np.testing.assert_allclose(np.concatenate([sections[0][1],*(section[1][1:] for section in sections[1:])]),seam)
  for _,joint,tool,orientations in sections:
   aim=(joint-tool)/np.linalg.norm(joint-tool,axis=1,keepdims=True)
   np.testing.assert_allclose(Rotation.from_quat(orientations).as_matrix()[:,:,2],aim,atol=1e-10)
  left=sections[1][2][0]-sections[1][1][0]
  right=sections[3][2][0]-sections[3][1][0]
  np.testing.assert_allclose(np.array([-left[0],left[1],left[2]]),right)
  self.assertGreater(left[1],0.)

 def fixture(self):
  state=RobotState(joint_state=JointState(name=list(JAKA.joints),position=[0.]*6))
  scene=TableLimitsTests().scene();published=[]
  fake=NS(args=NS(orientation_mode='fixed',tilt=0.,tilt_direction=0.,max_tilt=45.,orientation_timeout=120.),profile=JAKA,
   initial_scene=scene,settled_state=lambda:deepcopy(state),fresh_state=lambda:deepcopy(state),report={},
   display=NS(publish=published.append),get_logger=lambda:NS(info=lambda _:None),call=lambda *args:NS(scene=deepcopy(scene)))
  calls=[]
  def plan(paths):
   cost=[3.,1.,2.,4.][len(calls)];calls.append(cost)
   t=RobotTrajectory();t.joint_trajectory.joint_names=list(JAKA.joints)
   a=JointTrajectoryPoint(positions=[0.]*6);b=JointTrajectoryPoint(positions=[cost,0.,0.,0.,0.,0.]);b.time_from_start.sec=1
   t.joint_trajectory.points=[a,b];fake.report['candidate_cost']=cost;fake.cartesian_targets={'chosen':cost};fake.joint_targets={}
   return [('complete',t)]
  fake.plan_fixed=plan
  fake.remote_parameter=Mock()
  fake.planning_floor=None
  fake.check_world_collisions_enabled=Mock()
  fake.check_body_path=Mock()
  fake.end_state=WeldingRunner.end_state
  paths=[(None,np.zeros((2,3)),np.zeros((2,3)),np.array([0.,0.,0.,1.]))]
  return fake,paths,published
 def test_probe_below_tabletop_is_rejected_before_search(self):
  f,p,published=self.fixture()
  self.clearance.tabletop=.011 + PROBE_STANDOFF_M
  f.args.probe_standoff=True
  f.report['selection']=[dict(probe_contacts=[
   dict(station=station,side=side,position_m=[x,y,.011])
   for station,x in ((1,.4),(2,.8)) for side,y in (('A',-.007),('B',.007))])]
  with self.assertRaisesRegex(RuntimeError,r'1A.*-\d+\.\d mm.*0\.0 mm'):
   WeldingRunner.plan_best(f,p)
  self.assertEqual(f.report['probe_height_check']['point'],'1A')
  self.assertFalse(published)

 def test_selects_best_complete_route_instead_of_first_and_restores_targets(self):
  f,p,published=self.fixture();stages=WeldingRunner.plan_best(f,p)
  self.assertEqual(stages[0][1].joint_trajectory.points[-1].positions[0],1.)
  self.assertEqual(f.cartesian_targets,{'chosen':1.});self.assertEqual(len(published),1)
  self.assertEqual(f.report['optimization']['complete_candidates'],4)
  self.assertIsNone(f.optimization_start)
  f.check_body_path.assert_called_once_with('complete',stages[0][1],published[0].trajectory_start.joint_state)

 def test_front_route_uses_a_single_contour_and_prefers_the_smallest_lift(self):
  f,paths,published=self.fixture()
  seam=np.array([[0.,0.,0.],[.17,0.,0.],[.17,.039,0.],
                 [.178,.039,0.],[.178,0.,0.],[.2,0.,0.]])
  edge=FaceContour('seam_tee_base_front',seam,np.array([0.,0.,1.]),kind='weld')
  _,_,orientation=edge.path()
  paths=[(edge,seam,seam+(0.,0.,.010),orientation)]
  f.args.orientation_mode='auto'
  f.args.offset=.010
  plan=f.plan_fixed
  def try_plan(sections, **options):
   if f.plan_fixed.call_count == 1 or options:
    raise RuntimeError('Nominal route blocked')
   return plan(sections)
  f.plan_fixed=Mock(side_effect=try_plan)
  options=[(f'front_continuous_{height}mm','forward',paths,0.,0.,0.) for height in (0,15,20)]
  with patch('welding_sim.runner.front_contour_candidates',return_value=options):
   stages=WeldingRunner.plan_best(f,paths)
  for call in f.plan_fixed.call_args_list:
   [(planned_edge,planned_seam,_,_)]=call.args[0]
   self.assertIs(planned_edge,edge)
   np.testing.assert_array_equal(planned_seam,seam)
  self.assertEqual(f.report['chosen_orientation']['orientation_profile'],'front_continuous')
  self.assertEqual(f.report['chosen_orientation']['front_lift_mm'],15)
  self.assertEqual(stages[0][1].joint_trajectory.points[-1].positions[0],3.)
  self.assertEqual(len(published),1)

 def test_automatic_jaka_search_adjusts_offset_and_keeps_the_same_seam(self):
  f,_,published=self.fixture()
  edge=FaceContour('seam_test',np.array([[0.,0.,0.],[.08,0.,0.]]),np.array([0.,0.,1.]),kind='weld')
  seam,points,q=edge.path(offset=.030)
  clearance=f.profile.path_vertical_clearance(edge)
  paths=[(edge,seam,points+(0.,0.,clearance),q)]
  f.args.orientation_mode='auto'
  f.args.offset=.030
  base_plan=f.plan_fixed
  def try_candidate(candidate, *, offset=.030):
   _,joint,tcp,_=candidate[0]
   np.testing.assert_array_equal(joint,seam)
   np.testing.assert_allclose(tcp[:,2]-joint[:,2], offset+clearance)
   if offset != .015:
    raise RuntimeError('Rejected by MoveIt')
   return base_plan(candidate)
  f.plan_fixed=Mock(side_effect=try_candidate)
  with patch('welding_sim.runner.route_candidates',return_value=[('fixed','forward',paths,0.,0.,0.)]):
   WeldingRunner.plan_best(f,paths)
  self.assertEqual(f.report['chosen_orientation']['offset_m'],.015)
  self.assertEqual([attempt['offset_m'] for attempt in f.report['orientation_attempts']],
                   [.030,.015,.0225,.0375,.045])
  self.assertEqual(f.args.offset,.030)
  self.assertEqual(len(published),1)

 def test_full_search_reaches_candidates_after_seventy(self):
  f,p,published=self.fixture()
  f.args.orientation_timeout=0
  f.args.orientation_mode='auto'
  plan = f.plan_fixed
  def try_candidate(paths):
   if f.plan_fixed.call_count < 80:
    raise RuntimeError('Rejected by MoveIt')
   return plan(paths)
  f.plan_fixed=Mock(side_effect=try_candidate)
  options=[('fixed','forward',p,0.,0.,float(roll)) for roll in range(80)]
  with patch('welding_sim.runner.route_candidates',return_value=options):
   WeldingRunner.plan_best(f,p)
  self.assertEqual(f.plan_fixed.call_count,80)
  self.assertEqual(f.report['orientation_search']['stop_reason'],'all_candidates')
  self.assertEqual(f.report['orientation_search']['complete'],1)
  self.assertEqual(len(published),1)

 def test_search_timeout_reports_untried_candidates(self):
  f,p,published=self.fixture()
  f.args.orientation_timeout=5
  f.plan_fixed=Mock(side_effect=RuntimeError('Rejected by MoveIt'))
  with patch('welding_sim.runner.time.monotonic',side_effect=[0.,0.,5.,5.]):
   with self.assertRaisesRegex(RuntimeError,'5 s time limit after 1/4 attempts'):
    WeldingRunner.plan_best(f,p)
  self.assertEqual(f.report['orientation_search']['stop_reason'],'timeout')
  self.assertFalse(published)

 def test_below_tabletop_candidate_is_rejected_and_low_clearance_route_is_selected(self):
  f,p,published=self.fixture()
  self.clearance.minimum.side_effect = [
   dict(clearance_m=margin, link='Link_5', stage='complete') for margin in (.025,-.004,.004,.018)]
  stages=WeldingRunner.plan_best(f,p)
  self.assertEqual(stages[0][1].joint_trajectory.points[-1].positions[0],2.)
  self.assertEqual(f.report['chosen_orientation']['table_clearance']['clearance_m'],.004)
  self.assertEqual(f.report['orientation_attempts'][1]['status'],'failed')

 def test_collision_failure_prevents_publishing_selected_route(self):
  f,p,published=self.fixture()
  f.check_body_path.side_effect=RuntimeError('Whole-body collision check failed')
  with self.assertRaisesRegex(RuntimeError,'Whole-body collision'):
   WeldingRunner.plan_best(f,p)
  self.assertFalse(published)
 def test_collision_on_best_candidate_uses_next_validated_route(self):
  f,p,published=self.fixture()
  f.check_body_path.side_effect=[RuntimeError('Whole-body collision check failed'),None]
  stages=WeldingRunner.plan_best(f,p)
  self.assertEqual(stages[0][1].joint_trajectory.points[-1].positions[0],2.)
  self.assertEqual(f.cartesian_targets,{'chosen':2.})
  self.assertEqual(len(f.report['validation_failures']),1)
  self.assertEqual(len(published),1)
 def test_scene_change_invalidates_selected_plan(self):
  f,p,published=self.fixture();f.call=lambda *args:NS(scene=NS(world=NS(collision_objects=[]),robot_state=f.initial_scene.robot_state))
  with self.assertRaisesRegex(RuntimeError,'scene changed'):WeldingRunner.plan_best(f,p)
  self.assertFalse(published)

 def test_isaac_optimizes_without_jaka_workspace_walls(self):
  f,p,published=self.fixture()
  f.profile=ISAAC
  f.args.orientation_mode='auto'
  f.initial_scene.world.collision_objects.clear()
  for method in ('settled_state','fresh_state'):
   original=getattr(f,method)
   def sim_state(original=original):
    state=original()
    state.joint_state.name=list(ISAAC.joints)
    return state
   setattr(f,method,sim_state)
  plan=f.plan_fixed
  def sim_plan(paths):
   stages=plan(paths)
   stages[0][1].joint_trajectory.joint_names=list(ISAAC.joints)
   return stages
  f.plan_fixed=sim_plan
  options=[(0.,0.,float(roll)) for roll in range(4)]
  with patch('welding_sim.runner.candidates',return_value=options):
   stages=WeldingRunner.plan_best(f,p)
  self.assertEqual(stages[0][1].joint_trajectory.points[-1].positions[0],1.)
  self.assertEqual(len(published),1)
