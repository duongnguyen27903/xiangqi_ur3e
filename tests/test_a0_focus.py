import unittest
import numpy as np
from vision.a0_focus import highlight_a0, locked_diagram, RED

class A0FocusTest(unittest.TestCase):
    def test_four_orientations(self):
        p=np.array([[70,70],[70,330],[330,70],[330,330]])
        for perm in ([0,1,2,3],[1,0,3,2],[2,3,0,1],[3,2,1,0]):
            q=p[perm]; source=q.copy()
            img=np.zeros((400,400,3),np.uint8)
            highlight_a0(img,q)
            ys,xs=np.where(np.all(img==RED,axis=2))
            self.assertTrue(np.any(np.hypot(xs-q[0,0],ys-q[0,1])<25))
            np.testing.assert_array_equal(q,source)
            diagram=locked_diagram(q,[400,400]); self.assertEqual(diagram.ndim,3)
    def test_invalid(self):
        with self.assertRaises(ValueError): highlight_a0(np.zeros((100,100,3),np.uint8),[[0,0]])
        with self.assertRaises(ValueError): locked_diagram([[0,0],[0,20],[20,0],[150,20]],[100,100])

if __name__=='__main__': unittest.main()
