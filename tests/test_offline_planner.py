import copy,json,unittest
from pathlib import Path
import numpy as np
from robot_controller.offline_planner import Planner,HOME,CELLS,pose_error,edge,segment_distance,load_candidates,rrt_connect
from robot_controller.planner_view import draw_route
DATA=json.loads((Path(__file__).resolve().parents[1]/'planner_data/reachability_reference.json').read_text(encoding='utf-8'))

class TestOfflinePlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.p=Planner(DATA)
    def test_native_survey(self):
        self.assertEqual(len(self.p.nodes),540)
        self.assertEqual(sum(bool(x) for x in self.p.nodes.values()),522)
        self.assertEqual(self.p.coverage()['native_cells'],90)
    def test_registration_and_tcp_binding(self):
        with self.assertRaises(ValueError):load_candidates(DATA,'wrong')
        d=copy.copy(DATA);d['expected_tcp_offset_m_rad']=[0,0,.1,0,0,0]
        with self.assertRaises(ValueError):load_candidates(d)
    def test_nominal_fk_close_to_survey(self):
        errors=[pose_error(a.q,a.pose)[0] for row in self.p.nodes.values() for a in row]
        self.assertLess(max(errors),.004)
    def test_segment_distance(self):
        a,b,c,d=map(np.array,([0,0,0],[1,0,0],[.5,-1,0],[.5,1,0]));self.assertAlmostEqual(segment_distance(a,b,c,d),0)
        c+=np.array([0,0,1]);d+=np.array([0,0,1]);self.assertAlmostEqual(segment_distance(a,b,c,d),1)
    def test_90_home_routes(self):
        c=self.p.route_coverage(20);self.assertEqual(c['preview_cells'],90);self.assertFalse(c['motion_authorized']);self.assertFalse(c['real_collision_validated'])
    def test_difficult_pair_routes(self):
        for a,b in [('J8','J0'),('E8','H3'),('A0','J0'),('E8','J0'),('F8','A0')]:
            r=self.p.plan(a,b);self.assertEqual(r['status'],'proxy_preview_found');self.assertFalse(r['motion_command_attempted']);self.assertFalse(r['native_path_validated']);self.assertFalse(r['motion_authorized']);self.assertEqual(len(r['legs']),7)
            self.assertTrue(np.allclose(r['legs'][0]['preview_q_rad'][0],HOME));self.assertTrue(np.allclose(r['legs'][-1]['preview_q_rad'][-1],HOME))
            for l in r['legs']:
                for q,t in zip(l['preview_q_rad'],l['preview_q_rad'][1:]):self.assertTrue(edge(self.p.model,q,t,l['type'].startswith('L')))
            for l,n in zip(r['legs'],r['legs'][1:]):self.assertTrue(np.allclose(l['preview_q_rad'][-1],n['preview_q_rad'][0]))
            self.assertIn('<svg',draw_route(r,DATA,50))
    def test_extra_ik_not_native(self):
        a=self.p.candidates('E8',20,True);self.assertTrue(any(not x.native for x in a));self.assertTrue(all(x.origin=='nominal_multistart' for x in a if not x.native))
    def test_invalid_height(self):
        with self.assertRaises(ValueError):self.p.plan('E8',work_h=0)
    def test_rrt_detour(self):
        class M:
            def valid(self,q):return np.linalg.norm(np.asarray(q)[:2])>.2
        a=np.array([-1.,0,0,0,0,0]);b=np.array([1.,0,0,0,0,0]);p=rrt_connect(M(),a,b,iterations=350)
        self.assertIsNotNone(p);self.assertTrue(np.allclose(p[0],a));self.assertTrue(np.allclose(p[-1],b))
        self.assertTrue(all(edge(M(),q,r) for q,r in zip(p,p[1:])))
