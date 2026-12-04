"""Regression checks for the V7.26.1 UI-only patch."""
import ast
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / 'app.py').read_text(encoding='utf-8')
CSS = (ROOT / 'ui/dashboard.css').read_text(encoding='utf-8')
JS = (ROOT / 'ui/image_viewer.js').read_text(encoding='utf-8')

class LayoutTests(unittest.TestCase):
    def test_nav_is_separate_native_tabs(self):
        self.assertIn('gr.Tabs(selected="camera", elem_id="dashboard-nav")', APP)
        self.assertIn('nav_tab.select(nav_handler(page_id)', APP)
        self.assertNotIn('navigation=gr.Radio', APP)
        self.assertLess(APP.index('elem_id="dashboard-nav"'), APP.index('elem_id="dashboard-workspace"'))
        self.assertIn('#dashboard-pages > :is(.tab-nav,[role="tablist"]) { display: none', CSS)
    def test_nav_callbacks_only_select_page(self):
        tree = ast.parse(APP)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('dashboard_tab','nav_handler')]
        gr = Mock(Tabs=lambda **kw:kw, skip=lambda:'SKIP')
        env = {'gr':gr}
        exec(compile(tree,'app.py','exec'),env)
        for name in ('camera','calibration','robot','gripper','pick','survey'):
            cb=env['nav_handler'](name)
            self.assertEqual(cb(Mock(selected=True)), {'selected':name})
            self.assertEqual(cb(Mock(selected=False)), 'SKIP')
    def test_image_fullscreen_compatibility(self):
        tree=ast.parse(APP);tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='dashboard_image']
        import inspect
        def modern(*,buttons=None,**kwargs): return buttons,kwargs
        def legacy(*,show_fullscreen_button=True,**kwargs): return show_fullscreen_button,kwargs
        for factory,expected in [(modern,[]),(legacy,False)]:
            env={'inspect':inspect,'gr':Mock(Image=factory)}
            exec(compile(tree,'app.py','exec'),env)
            self.assertEqual(env['dashboard_image'](height=280),(expected,{'height':280}))
    def test_top_layer_and_cleanup(self):
        self.assertIn("document.createElement('dialog')", JS)
        self.assertIn('d.showModal()', JS)
        self.assertIn("d.addEventListener('close'", JS)
        self.assertIn('d.remove()', JS)
        self.assertNotIn('fetch(',JS)
        self.assertNotIn('getUserMedia(',JS)
    def test_all_images_have_independent_viewers(self):
        for id_ in ('camera-input','camera-overlay','camera-rectified','camera-yolo','camera-a0'):
            self.assertIn(f'elem_id="{id_}"',APP)
            self.assertIn(f'image_zoom("{id_}")',APP)
        self.assertIn('button.click(fn=None, inputs=None, outputs=None, js=',APP)
    def test_layout_has_no_nested_control_scroll(self):
        self.assertNotRegex(CSS,r'#dashboard-controls\s*\{[^}]*overflow-y')
        self.assertIn('flex: 0 1 42%',CSS)
        self.assertIn('flex: 1 1 0',CSS)
        self.assertIn('flex-direction: column',CSS)
