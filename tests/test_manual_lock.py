"""V7.8 removes manual image corner selection (including legacy API)."""
import ast
import tempfile
import unittest
from pathlib import Path
import numpy as np
from vision.fixed_camera import FixedCamera

class RemovedManualLockTest(unittest.TestCase):
    def test_no_manual_ui(self):
        source=(Path(__file__).resolve().parents[1]/'app.py').read_text(encoding='utf-8')
        functions={n.name for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
        self.assertFalse(functions & {'manual_snapshot','manual_click','lock_manual','draw_manual'})
        self.assertNotIn('Khóa 4 góc thủ công',source)
    def test_manual_lock_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            f=FixedCamera(Path(t)/'session.json')
            img=np.zeros((640,640,3),np.uint8); p=[[100,100],[500,100],[100,550],[500,550]]
            self.assertFalse(hasattr(f,'freeze_manual'))
            with self.assertRaises(ValueError): f.save_corners(img,p,'manual')
            self.assertIsNone(f.data['corners'])
