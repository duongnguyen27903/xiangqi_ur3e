"""Native adaptive commissioning routes. No survey or proxy result is a safety approval.
Plan stationary, review exact route, then explicitly execute it. No auto recovery.
"""
import math
import json
import numpy as np
from robot_controller import motion_cycle as cycle
from robot_controller import test_a0_motion as motion
from robot_controller.offline_planner import ProxyModel, sample_edge, load_candidates

HEIGHTS=(20,30,50,75,100,150)
NOTICE=('Native IK and sampled joint limits + estimated capsule screening only. '
        'Actual tool, swept robot geometry, held pieces and environment not validated. '
        'Supervised empty-tool commissioning only; never use for unattended play.')

class RouteRejected(ValueError): pass

def survey_for(root, identity, expected, ip, cells):
    live=root/'calibration_v7/reachability/reachability.json'
    bundled=root/'planner_data/reachability_reference.json'
    errors=[]
    for path in (live,bundled):
        if not path.exists():continue
        try:
            data=json.loads(path.read_text(encoding='utf-8'))
            nodes=load_candidates(data,identity)
            if data.get('robot_ip')!=ip or not np.allclose(data['expected_tcp_offset_m_rad'],expected,atol=1e-6,rtol=0):
                raise ValueError('Robot IP or TCP mismatch')
            for row in data['rows']:
                p=np.array(cells[row['cell']],float);p[2]+=row['z_add_mm']/1000
                if not np.allclose(p,row['pose_m_rad'],atol=1e-6,rtol=0):raise ValueError('Board pose mismatch')
            # Use a stable, platform-independent relative path in logs and tests.
            return data,nodes,path.relative_to(root).as_posix()
        except (ValueError,KeyError,TypeError,OSError) as e:errors.append(str(e))
    raise RouteRejected('No matching complete survey. Reuse matching JSON or survey again: '+ '; '.join(errors))

class NativePlanner:
    def __init__(self,ctl,pos,q,home,transit,model,seeds,margin_mm=5.,joint_rank=0):
        self.ctl=ctl;self.pos=motion.vec(pos).copy();self.q=motion.vec(q).copy();self.home=motion.vec(home);self.transit=float(transit)
        self.model=model;self.seeds=seeds;self.margin=margin_mm/1000;self.legs=[];self.joint_rank=joint_rank
    def check_samples(self,qs):
        gap,reason=min((self.model.check(q) for q in qs),key=lambda x:x[0])
        if gap<self.margin:raise RouteRejected(f'Proxy clearance {gap*1000:.2f} mm at {reason}; review/model required (threshold {self.margin*1000:g} mm)')
        return gap,reason
    def solve(self,p,seed):
        try:return cycle.ik(self.ctl,p,seed)
        except ValueError as e:raise RouteRejected(str(e)) from e
    def record(self,name,kind,p,q,samples):
        gap,reason=self.check_samples(samples)
        leg=cycle.Leg(name,kind,None if p is None else p.copy(),q.copy())
        leg.samples=[np.asarray(x).copy() for x in samples];leg.start_q=self.q.copy();leg.start_pose=self.pos.copy()
        leg.gap_mm=gap*1000;leg.closest_pair=reason
        self.legs.append(leg);self.q=q.copy()
        if p is not None:self.pos=p.copy()
    def joint(self,name,p,cell=None,height=None):
        seeds=[self.q]+self.seeds(cell,height)+[self.home]; failures=[]; options=[]
        for seed in seeds:
            try:
                q=self.solve(p,seed)
                if not any(np.max(abs(q-a))<1e-4 for a in options):options.append(q)
            except RouteRejected as e:failures.append(str(e))
        options.sort(key=lambda q:np.linalg.norm(q-self.q))
        valid_count=0
        for q in options:
            try:
                samples=sample_edge(self.q,q,step=.035)
                cycle.joint_limits(self.ctl,self.q,q)
                self.check_samples(samples)
                if valid_count<self.joint_rank:valid_count+=1;continue
                self.record(name,'J',p,q,samples);return
            except ValueError as e:failures.append(str(e))
        raise RouteRejected(name+': '+('; '.join(failures[-3:]) or 'no IK candidates'))
    def linear_samples(self,start,end,q):
        R0=motion.cv2.Rodrigues(start[3:])[0];R1=motion.cv2.Rodrigues(end[3:])[0]
        w=motion.cv2.Rodrigues(R0.T@R1)[0].reshape(3)
        steps=max(1,math.ceil(np.linalg.norm(end[:3]-start[:3])/.005),math.ceil(np.linalg.norm(w)/.02));qs=[q.copy()]
        for i in range(1,steps+1):
            t=i/steps;p=np.r_[start[:3]+t*(end[:3]-start[:3]),motion.cv2.Rodrigues(R0@motion.cv2.Rodrigues(w*t)[0])[0].reshape(3)]
            try:
                nq=self.solve(p,q)
                # A large change over a 5 mm sample is an unresolved branch/singularity,
                # not a proof that the pose is unreachable. Do not execute that preview.
                if np.max(abs(nq-q))>.35:raise RouteRejected('IK branch discontinuity')
                cycle.joint_limits(self.ctl,q,nq)
                qs.extend(sample_edge(q,nq,step=.035)[1:]);q=nq
            except RouteRejected as e:raise RouteRejected(f'Cartesian sample {i}/{steps}: {e}') from e
        return q,qs
    def linear(self,name,p):
        p=motion.vec(p).copy()
        if np.linalg.norm(p[:3]-self.pos[:3])<1e-7 and motion.angle(p,self.pos)<1e-7:return
        try:q,qs=self.linear_samples(self.pos,p,self.q);self.record(name,'L',p,q,qs)
        except RouteRejected as e:raise RouteRejected(name+': '+str(e)) from e
    def vertical(self,name,z):
        p=self.pos.copy();p[2]=z;self.linear(name,p)
    def visit(self,cell,p,h):
        a=p.copy();a[2]=self.transit
        if cycle.at_home(self.q,self.home):self.joint(cell+'_approach_J',a,cell,h)
        else:
            # No sideways move below the selected transit plane. Vertical move at current XY
            # can be either up or down; the complete route must be physically reviewed.
            self.vertical(cell+'_vertical_to_transit',self.transit)
            self.linear(cell+'_transfer_L',a)
        self.linear(cell+'_lower',p)
    def return_home(self):
        if cycle.at_home(self.q,self.home):return
        if self.pos[2]<self.transit:self.vertical('home_lift',self.transit)
        cycle.joint_limits(self.ctl,self.q,self.home)
        self.record('home_J','J',None,self.home,sample_edge(self.q,self.home,step=.035))
    def report(self):
        return [{**l.data(),'start_q_rad':l.start_q.tolist(),'start_m_rad':l.start_pose.tolist(),'min_proxy_gap_mm':round(l.gap_mm,3),'closest_proxy_pair':l.closest_pair,'sampled_q_rad':[q.tolist() for q in l.samples]} for l in self.legs]
    def recheck(self,actual,q,leg):
        if not motion.arrived(actual,leg.start_pose) or np.max(abs(q-leg.start_q))>.02:raise RuntimeError('Start/IK branch changed since preview; re-plan')
        if leg.kind=='J':
            cycle.joint_limits(self.ctl,q,leg.q);self.check_samples(sample_edge(q,leg.q,step=.035))
            if leg.pose is not None:
                solved=self.solve(leg.pose,leg.q)
                if np.max(abs(solved-leg.q))>.02:raise RuntimeError('Joint IK changed since preview')
        else:
            end,qs=self.linear_samples(actual,leg.pose,q);self.check_samples(qs)
            if np.max(abs(end-leg.q))>.02:raise RuntimeError('Cartesian IK branch changed since preview')
    @staticmethod
    def check_end(actual,q,leg):
        if np.max(abs(q-leg.q))>.02:raise RuntimeError('Actual joint configuration differs from reviewed plan; abort remaining legs')


def choose_route(ctl,pos,q,home,cells,nodes,survey,source,dest,requested,preferred,contact,piece,home_only=False,model=None,margin_mm=5.):
    """Choose a fully native-screened route before any command. Exact cycle work height;
    single-point hover may reduce requested height or try a higher hover at the
    piece-height + margin boundary, explicitly shown in the reviewed preview.
    Survey rejects known unavailable sampled heights; all chosen poses rechecked live.
    """
    model=model or ProxyModel(contact/1000,piece/1000)
    if not math.isfinite(requested) or requested<=piece:raise RouteRejected('Requested hover must exceed piece height')
    if not math.isfinite(preferred) or preferred<=piece:raise RouteRejected('Invalid preferred transit')
    if not math.isfinite(margin_mm) or margin_mm<=0:raise RouteRejected('Invalid proxy margin')
    def seeds(cell,h):
        return [a.q for a in nodes.get((cell,h),[])]+[np.array(s['q_rad']) for s in survey.get('seeds',[])]
    def allowed(c,h):return (c,h) not in nodes or bool(nodes[c,h])
    def pose(c,h):p=motion.vec(cells[c]).copy();p[2]+=h/1000;return p
    attempts=[]; selected=[source]+([dest] if dest else [])
    work_options=[requested] if dest or home_only else sorted({requested,*[h for h in HEIGHTS if piece<h<=requested]},reverse=True)
    # At the nominal plane boundary, sampling/FK error can reject the exact
    # hover. Try higher existing survey heights, not a reduced collision margin.
    # Never change a two-point cycle or HOME work height.
    if not dest and not home_only and requested <= piece + margin_mm:
        work_options += [h for h in HEIGHTS if requested < h <= preferred]
    for work in work_options:
        if not home_only and any(not allowed(c,work) for c in selected):
            attempts.append({'work_z_add_mm':work,'status':'survey_rejected_work'});continue
        # Do not silently choose higher than the preferred transit (except exact requested work).
        heights=sorted({max(preferred,work),work,*[h for h in HEIGHTS if work<=h<=max(preferred,work)]},reverse=True)
        for h in heights:
            if not home_only and any(not allowed(c,h) for c in selected):
                attempts.append({'work_z_add_mm':work,'transit_z_add_mm':h,'status':'survey_rejected_transit'});continue
            for rank in range(3 if not home_only and cycle.at_home(q,home) else 1):
                planner=NativePlanner(ctl,pos,q,home,(contact+h)/1000,model,seeds,margin_mm,joint_rank=rank)
                try:
                    if home_only:planner.return_home()
                    else:
                        planner.visit(source,pose(source,work),h)
                        if dest:planner.visit(dest,pose(dest,work),h);planner.return_home()
                    attempts.append({'work_z_add_mm':work,'transit_z_add_mm':h,'joint_branch_rank':rank,'status':'native_proxy_candidate'})
                    return planner,work,h,attempts
                except ValueError as e:attempts.append({'work_z_add_mm':work,'transit_z_add_mm':h,'joint_branch_rank':rank,'status':'rejected','reason':str(e)})
    error=RouteRejected('No reviewed candidate route found; see height_attempts. No motion sent.')
    error.attempts=attempts;raise error
