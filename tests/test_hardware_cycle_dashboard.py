import ast
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

class HardwareCycleDashboardTests(unittest.TestCase):
    def setUp(self):
        app=(Path(__file__).resolve().parents[1]/'app.py').read_text(encoding='utf-8')
        tree=ast.parse(app)
        tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='run_hardware_cycle']
        self.cycle=Mock(authority=None)
        self.env=dict(work_lock=threading.RLock(),hardware_cycle=self.cycle,board_test=Mock(),corner_test=Mock(),hover=Mock())
        exec(compile(tree,'app.py','exec'),self.env)
        self.run_ui=self.env['run_hardware_cycle']
    def test_no_authority_no_dispatch(self):
        _,r,confirmed=self.run_ui('E4','E5',True,False)
        self.assertFalse(r['motion_command_attempted']);self.assertFalse(confirmed)
        self.cycle.run.assert_not_called()
    def test_confirmation_and_publish_guards(self):
        self.cycle.authority=Mock()
        for ok,pub in [(False,False),(True,True)]:
            self.assertEqual(self.run_ui('E4','E5',ok,pub)[1]['status'],'blocked')
        self.cycle.run.assert_not_called()
    def test_trusted_provider_delegation(self):
        self.cycle.authority=Mock();self.cycle.run.return_value={'completed':True,'home_reached':True}
        msg,r,confirmed=self.run_ui('E4','E5',True,False)
        self.cycle.run.assert_called_once_with('E4','E5',confirmed=True,publishing=False)
        self.env['board_test'].clear.assert_called_once();self.env['corner_test'].clear.assert_called_once()
        self.assertIn('Hoàn tất',msg);self.assertFalse(confirmed)
    def test_exception_not_misreported_as_no_motion(self):
        self.cycle.authority=Mock();self.cycle.run.side_effect=RuntimeError('network')
        _,r,_=self.run_ui('E4','E5',True,False)
        self.assertEqual(r['status'],'unknown');self.assertNotIn('motion_command_attempted',r)
