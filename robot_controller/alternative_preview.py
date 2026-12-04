"""Research-only alternate joint-space route search. No executable review token.
Existing 5 mm proxy screening remains in force; the multi-part tool model is
an additional diagnostic, not a substitute or a validated collision geometry.
"""
import math
import time
import numpy as np
from robot_controller.adaptive_motion import NativePlanner, RouteRejected, HEIGHTS
from robot_controller import motion_cycle as cycle
from robot_controller.offline_planner import ProxyModel, sample_edge, rrt_connect
from robot_controller import test_a0_motion as motion

class SearchBudget(RouteRejected): pass

class MarginModel:
    def __init__(self,model,margin,deadline):
        self.model,self.margin,self.deadline=model,margin,deadline
    def tick(self):
        if time.monotonic()>self.deadline:raise SearchBudget('Alternate preview search budget exhausted')
    def check(self,q):
        self.tick();return self.model.check(q)
    def valid(self,q):return self.check(q)[0]>=self.margin

class AlternativePlanner(NativePlanner):
    """Joint path research. No execution, even if mistakenly passed to recheck."""
    def __init__(self,*args,deadline,allow_rrt=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.guard=MarginModel(self.model,self.margin,deadline)
        self.allow_rrt=allow_rrt
    def solve(self,p,seed):
        self.guard.tick();return super().solve(p,seed)
    def check_samples(self,qs):
        self.guard.tick();return super().check_samples(qs)
    def recheck(self,*args):
        raise RuntimeError('Research-only alternate route cannot execute')
    def _options(self,p,cell,h):
        # Survey/native seeds plus diverse shoulder/elbow/wrist hints. The controller
        # must solve and screen every resulting IK; hints are never commanded.
        hints=[self.q,*self.seeds(cell,h),self.home]
        for shoulder in (0,90,-90,180):
            for elbow in (90,-90):
                hints.append(np.deg2rad([shoulder,-90,elbow,-90,-90 if elbow>0 else 90,0]))
        options=[]
        for seed in hints:
            self.guard.tick()
            try:q=self.solve(p,seed)
            except SearchBudget:raise
            except RouteRejected:continue
            if not any(np.max(abs(q-x))<1e-4 for x in options):options.append(q)
        return sorted(options,key=lambda q:float(np.linalg.norm(q-self.q)))
    def _path(self,q):
        self.guard.tick()
        samples=sample_edge(self.q,q,step=.035)
        try:self.check_samples(samples);path=[self.q,q]
        except SearchBudget:raise
        except RouteRejected:
            if not self.allow_rrt:raise
            path=rrt_connect(self.guard,self.q,q,iterations=100,seed=22)
            if path is None:raise RouteRejected('RRT-Connect did not find a sampled proxy route')
        samples=[]
        for a,b in zip(path,path[1:]):
            self.guard.tick()
            edge=sample_edge(a,b,step=.035)
            self.check_samples(edge)
            cycle.joint_limits(self.ctl,a,b)
            # Denser native checks for every preview sample (not a swept proof).
            for x in edge:
                self.guard.tick()
                if not self.ctl.isJointsWithinSafetyLimits(x.tolist()):raise RouteRejected('Native joint limits on alternate sample')
            samples.extend(edge if not samples else edge[1:])
        return samples,path
    def joint_candidate(self,name,p,q):
        samples,path=self._path(q)
        self.record(name,'PREVIEW_J_PATH',p,q,samples)
        self.legs[-1].preview_waypoints=[np.asarray(x).tolist() for x in path]
    def transfer_preview(self,name,p,cell=None,h=None,lower=None):
        p=motion.vec(p).copy(); errors=[]; candidates=[]
        # Evaluate feasible branches and prefer larger sampled minimum clearance.
        # Bound the work to the best few native hints; not an exhaustive IK search.
        start=(self.pos.copy(),self.q.copy(),list(self.legs))
        for rank,q in enumerate(self._options(p,cell,h)[:6]):
            self.pos,self.q,self.legs=start[0].copy(),start[1].copy(),list(start[2])
            try:
                self.joint_candidate(name,p,q)
                if lower is not None:self.linear(cell+'_lower',lower)
                new=self.legs[len(start[2]):]
                score=min(l.gap_mm for l in new)
                candidates.append((score,-sum(len(l.samples) for l in new),rank,self.pos.copy(),self.q.copy(),list(self.legs)))
                # RRT is expensive; direct phase compares all bounded options.
                if self.allow_rrt:break
            except SearchBudget:
                if candidates:break
                raise
            except ValueError as e:errors.append(f'branch {rank}: {e}')
        if not candidates:
            self.pos,self.q,self.legs=start
            raise RouteRejected(name+': '+('; '.join(errors[-4:]) or 'No native IK candidates'))
        _,_,rank,self.pos,self.q,self.legs=max(candidates,key=lambda x:x[:2])
        self.legs[len(start[2])].preview_branch_rank=rank
    def visit(self,cell,p,h):
        a=p.copy();a[2]=self.transit
        if not cycle.at_home(self.q,self.home):self.vertical(cell+'_vertical_to_transit',self.transit)
        self.transfer_preview(cell+'_alternate_J',a,cell,h,lower=p)
    def return_home(self):
        if cycle.at_home(self.q,self.home):return
        if self.pos[2]<self.transit:self.vertical('home_lift',self.transit)
        self.joint_candidate('home_alternate_J',None,self.home)
    def report(self):
        result=super().report()
        for r,l in zip(result,self.legs):
            if hasattr(l,'preview_waypoints'):
                r['preview_joint_waypoints_rad']=l.preview_waypoints
                r['preview_branch_rank']=getattr(l,'preview_branch_rank',None)
            r['motion_authorized']=False
        return result

def choose_alternative_preview(ctl,pos,q,home,cells,nodes,survey,source,dest,requested,preferred,contact,piece,home_only=False,model=None,margin_mm=5.,budget_s=12.):
    """Exact requested work Z. Try direct joint branches, then bounded RRT.
    No relaxation of the old proxy threshold or known survey exclusions.
    """
    if not all(math.isfinite(x) for x in (requested,preferred,contact,piece,margin_mm,budget_s)) or requested<=piece or preferred<=piece or margin_mm<=0 or budget_s<=0:
        raise RouteRejected('Invalid alternate preview parameters')
    model=model or ProxyModel(contact/1000,piece/1000)
    deadline=time.monotonic()+budget_s
    def seeds(c,h):return [a.q for a in nodes.get((c,h),[])]+[np.array(s['q_rad']) for s in survey.get('seeds',[])]
    def allowed(c,h):return (c,h) not in nodes or bool(nodes[c,h])
    def pose(c,h):p=motion.vec(cells[c]).copy();p[2]+=h/1000;return p
    attempts=[]; selected=[source]+([dest] if dest else [])
    if not home_only and any(not allowed(c,requested) for c in selected):
        error=RouteRejected('Exact work height excluded by matching survey');error.attempts=attempts;raise error
    heights=sorted({max(preferred,requested),requested,*[h for h in HEIGHTS if requested<=h<=max(preferred,requested)]},reverse=True)
    for use_rrt in (False,True):
        for h in heights:
            if time.monotonic()>deadline:break
            if not home_only and any(not allowed(c,h) for c in selected):continue
            pl=AlternativePlanner(ctl,pos,q,home,(contact+h)/1000,model,seeds,margin_mm=margin_mm,deadline=deadline,allow_rrt=use_rrt)
            attempt={'work_z_add_mm':requested,'transit_z_add_mm':h,'method':'RRT-Connect' if use_rrt else 'multi-IK joint preview'}
            try:
                if home_only:pl.return_home()
                else:
                    pl.visit(source,pose(source,requested),h)
                    if dest:pl.visit(dest,pose(dest,requested),h);pl.return_home()
                attempts.append(dict(attempt,status='preview_candidate'))
                return pl,requested,h,attempts
            except ValueError as e:attempts.append(dict(attempt,status='rejected',reason=str(e)))
    error=RouteRejected('No alternate preview within search budget; no motion sent');error.attempts=attempts;raise error


def geometry_diagnostics(route,table_z_mm,piece_height_mm,opening_mm=130):
    from robot_controller.precision_model import PrecisionModel, PROFILE
    model=PrecisionModel(table_z_mm/1000,piece_height_mm/1000,(),opening_mm)
    for leg in route:
        leg['precision_geometry']=model.diagnose(leg['sampled_q_rad'])
    return {'profile':PROFILE,'opening_mm':opening_mm,'opening_source':'reference UI open preset, not measured',
            'scene':'unknown; no piece snapshot in Robot/Calibration','scope':'diagnostic only; no execution'}
