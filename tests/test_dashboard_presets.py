import ast
import json
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class DashboardPresetTests(unittest.TestCase):
    def test_gripper_defaults_match_config(self):
        data=json.loads((ROOT/'config/gripper_ui_presets.json').read_text(encoding="utf-8"))
        self.assertEqual(data, {'open_mm':130,'close_mm':1,'custom_mm':40})
        tree=ast.parse((ROOT/'app.py').read_text(encoding='utf-8'))
        for name,key in [('grip_open','open_mm'),('grip_close','close_mm'),('grip_target','custom_mm')]:
            node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
            value=next(k.value for k in node.value.keywords if k.arg=='value')
            self.assertEqual(eval(compile(ast.Expression(value),'app.py','eval'),{'GRIPPER_PRESETS':data}),data[key])
    def test_preset_fields_not_connected_to_motion_on_change(self):
        tree=ast.parse((ROOT/'app.py').read_text(encoding='utf-8'))
        for n in ast.walk(tree):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id in ('grip_open','grip_close','grip_target'):
                self.assertNotIn(n.func.attr,('change','input','submit','load'))
    def test_native_tab_and_dialog_contract(self):
        src=(ROOT/'app.py').read_text(encoding='utf-8')
        self.assertIn('with gr.Tabs(selected="camera", elem_id="dashboard-nav")',src)
        self.assertIn('nav_tab.select(nav_handler(page_id)',src)
        self.assertIn('kwargs["buttons"] = []',src)
        js=(ROOT/'ui/image_viewer.js').read_text(encoding="utf-8")
        self.assertIn('d.showModal()',js)
        self.assertIn('document.body.append(d)',js)
