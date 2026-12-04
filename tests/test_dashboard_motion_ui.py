"""Dashboard callback regressions, with no camera, RTDE or hardware writes."""
import ast
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock
from robot_controller.adaptive_board_test import AdaptiveBoardTest

class DashboardMotionTests(unittest.TestCase):
    def setUp(self):
        self.board=object.__new__(AdaptiveBoardTest); self.board.pending=('valid',); self.board.last=None
        self.corner=object.__new__(AdaptiveBoardTest); self.corner.pending=('pvalid',); self.corner.last=None
        self.grip=Mock(); self.grip.blocks_arm.return_value=False
        self.grip.config=None
        tree=ast.parse((Path(__file__).resolve().parents[1]/'app.py').read_text(encoding='utf-8'))
        names={'grid_summary','corner_summary','grid_plan_output','corner_output','arm_access_status','arm_blocked_result','grid_execute','corner_execute','release_arm_access'}
        tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        self.env=dict(work_lock=threading.RLock(),board_test=self.board,corner_test=self.corner,gripper=self.grip,
                      gr=Mock(update=lambda **kw:kw),grid_route_frame=lambda *a:'grid',corner_frame=lambda *a:'corner',grip_action=Mock())
        exec(compile(tree,'app.py','exec'),self.env)
    def test_grid_plan_enables_attempt_but_not_confirmation(self):
        r=self.env['grid_plan_output']({'plan_id':'valid'})
        self.assertFalse(r[5]);self.assertEqual(r[-1],{'interactive':True})
        self.assertFalse(self.env['grid_plan_output']({})[-1]['interactive'])
    def test_alternate_route_visible_but_not_runnable(self):
        result={'cell':'F0','planned_route':[{'precision_geometry':{'estimated_gap_mm':3.,'closest_pair':'shoulder/body'}}], 'alternate_preview_only':True,'selected_z_add_mm':20,'transit_z_add_mm':50,'transit_z_m':.05675,'plan_id':None}
        out=self.env['grid_plan_output'](result)
        self.assertIn('chỉ mô phỏng',out[0]);self.assertIn('shoulder/body',out[0]);self.assertEqual(out[2],result);self.assertFalse(out[-1]['interactive'])
    def test_corner_plan_enables_attempt(self):
        r=self.env['corner_output']({'plan_id':'pvalid'})
        self.assertFalse(r[5]);self.assertTrue(r[-2]['interactive'])
    def test_unchecked_grid_preserves_plan_and_no_motion(self):
        r=self.env['grid_execute']('valid',False,False)
        self.assertEqual(r[1]['stage'],'review_required');self.assertFalse(r[1]['motion_command_attempted'])
        self.assertEqual(r[-2],'valid');self.assertTrue(r[-1]['interactive']);self.assertTrue(self.corner.can_review('pvalid'))
    def test_unchecked_corner_preserves_plan_and_no_motion(self):
        r=self.env['corner_execute']('pvalid',False,False)
        self.assertFalse(r[1]['motion_command_attempted']);self.assertEqual(r[3],'pvalid');self.assertTrue(r[4]['interactive'])
        self.assertTrue(self.board.can_review('valid'))
    def test_gripper_interlock_preserves_grid_and_corner(self):
        self.grip.blocks_arm.return_value=True
        for kind,token in [('grid','valid'),('corner','pvalid')]:
            r=self.env[kind+'_execute'](token,True,False)
            self.assertEqual(r[1]['stage'],'gripper_interlock');self.assertFalse(r[1]['motion_command_attempted'])
        self.assertTrue(self.board.can_review('valid'));self.assertTrue(self.corner.can_review('pvalid'))
        self.assertIn('bị khóa',self.env['arm_access_status']())
    def test_stale_token_no_motion(self):
        r=self.env['grid_execute']('stale',True,False)
        self.assertEqual(r[1]['stage'],'plan_invalid');self.assertFalse(r[-1]['interactive']);self.assertTrue(self.board.can_review('valid'))
    def test_publishing_invalidates_plan(self):
        r=self.env['grid_execute']('valid',True,True)
        self.assertFalse(r[1]['motion_command_attempted']);self.assertFalse(self.board.can_review('valid'))
    def test_release_uses_existing_guarded_disconnect(self):
        self.grip.config=('hardware','COM3',2,115200);self.grip.blocks_arm.return_value=True
        self.env['grip_action'].return_value=('guarded',None,'--',{'arm_blocked':True})
        r=self.env['release_arm_access'](False)
        self.env['grip_action'].assert_called_once_with('disconnect',False)
        self.assertEqual(len(r),9);self.assertIn('bị khóa',r[-1]);self.assertEqual(r[5:8],(False,False,False))
    def test_confirmed_valid_route_delegates_exactly_once(self):
        def execute(token,ok):
            self.board.pending=None
            return {'cell':'E4','reached':True,'motion_command_attempted':True}
        self.board.execute_reviewed=Mock(side_effect=execute)
        r=self.env['grid_execute']('valid',True,False)
        self.board.execute_reviewed.assert_called_once_with('valid',True)
        self.assertTrue(r[1]['reached']);self.assertFalse(r[-1]['interactive'])
