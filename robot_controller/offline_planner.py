"""V7.22: OFFLINE research planner. Never imports RTDE or sends motion.
Nominal UR3e DH + approximate capsule geometry, not safety-rated collision model.
Native survey poses remain candidates, never permissions. All generated paths are previews.
"""
from dataclasses import dataclass
from functools import lru_cache
import heapq
import math
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

HOME = np.deg2rad([0,-90,0,-90,0,0])
CELLS = tuple(f'{c}{n}' for c in 'ABCDEFGHIJ' for n in range(9))
DH = ((0,.15185,math.pi/2),(-.24355,0,0),(-.2132,0,0),(0,.13105,math.pi/2),(0,.08535,-math.pi/2),(0,.0921,0))
NOTICE = ('OFFLINE ONLY: nominal UR3e geometry, estimated capsule sizes, unknown real gripper/obstacles; '
          'not a validated collision-free path, not a robot program, not authorized for motion.')


def vec(x):
    a=np.asarray(x,dtype=float)
    if a.shape!=(6,) or not np.isfinite(a).all(): raise ValueError('Expected six finite values')
    return a


def frames(q,tcp=.175):
    T=np.eye(4); f=[T.copy()]
    for th,(a,d,al) in zip(vec(q),DH):
        c,s=math.cos(th),math.sin(th); C,S=math.cos(al),math.sin(al)
        T=T@np.array(((c,-s*C,s*S,a*c),(s,c*C,-c*S,a*s),(0,S,C,d),(0,0,0,1)))
        f.append(T.copy())
    tip=T.copy(); tip[:3,3]+=tcp*T[:3,2]; f.append(tip)
    return f


def fk(q):
    f=frames(q)[-1]; return np.r_[f[:3,3],Rotation.from_matrix(f[:3,:3]).as_rotvec()]


def pose_error(q,p):
    t=frames(q)[-1]; r=Rotation.from_rotvec(p[3:]).as_matrix()
    return float(np.linalg.norm(t[:3,3]-p[:3])),float(Rotation.from_matrix(r.T@t[:3,:3]).magnitude())


def segment_distance(a,b,c,d):
    # Minimum of boundary projections and the interior stationary point.
    u=b-a; v=d-c; w=a-c; uu=float(u@u); vv=float(v@v); uv=float(u@v)
    def point(x,y,z):
        e=z-y; den=float(e@e); t=np.clip(float((x-y)@e)/den,0,1) if den>1e-14 else 0.
        return float(np.linalg.norm(x-y-t*e))
    m=min(point(a,c,d),point(b,c,d),point(c,a,b),point(d,a,b))
    det=uu*vv-uv*uv
    if det>1e-14:
        uw=float(u@w); vw=float(v@w); s=(uv*vw-vv*uw)/det; t=(uu*vw-uv*uw)/det
        if 0<=s<=1 and 0<=t<=1: m=min(m,float(np.linalg.norm(w+s*u-t*v)))
    return m


@dataclass
class Candidate:
    cell: str
    height: int
    q: np.ndarray
    pose: np.ndarray
    origin: str
    native: bool


class ProxyModel:
    """Estimated capsules. Dimensions are research assumptions, not manufacturer mesh."""
    def __init__(self,table_z=.00675,piece_height=.010,tool_radius=.025):
        self.floor=float(table_z)+float(piece_height); self.tool_radius=float(tool_radius)
        if not 0<self.tool_radius<.175: raise ValueError('Invalid proxy tool radius')
    def capsules(self,q):
        f=frames(q); p=[x[:3,3] for x in f]; z=f[1][:3,2]
        # Nominal link offsets from UR description; radii are explicitly estimates.
        # DH frame origins are not the centres of the physical links.
        a=p[1]+.120*z; b=p[2]+.120*z; c=p[2]+.027*z; d=p[3]+.027*z
        tr=self.tool_radius; tool_end=p[7]-tr*f[6][:3,2]
        return [('base',np.array([0.,0.,.045]),np.array([0.,0.,.095]),.062),
                ('shoulder',p[1],a,.048),('upper',a,b,.043),('forearm',c,d,.035),
                ('wrist1',d,p[4],.035),('wrist2',p[4],p[5],.033),
                ('wrist3',p[5],p[6],.032),('tool',p[6],tool_end,tr)]
    @lru_cache(maxsize=100000)
    def _check(self,key):
        q=np.array(key); caps=self.capsules(q); min_gap=math.inf; reason=''
        # Skip physically connected adjacent capsules only; forearm/upper joint offsets
        # may be part of the same joint assembly. All non-adjacent pairs are evaluated.
        for i,(n,a,b,r) in enumerate(caps):
            if i>=2:
                gap=min(a[2],b[2])-r-self.floor
                if gap<min_gap: min_gap,reason=gap,n+'/plane'
            for j in range(i+2,len(caps)):
                if (i,j) in ((3,5),(4,6),(5,7)): # overlapping adjacent wrist assembly proxy
                    continue
                m,c,d,s=caps[j]; gap=segment_distance(a,b,c,d)-r-s
                if gap<min_gap: min_gap,reason=gap,n+'/'+m
        return float(min_gap),reason
    def check(self,q): return self._check(tuple(np.round(vec(q),7)))
    def valid(self,q): return self.check(q)[0]>=0


def load_candidates(data,expected_registration=None):
    if not data.get('complete') or data.get('checked_count')!=540: raise ValueError('Survey must be complete (540)')
    if expected_registration and data.get('registration_id')!=expected_registration: raise ValueError('Registration mismatch')
    if not np.allclose(vec(data['expected_tcp_offset_m_rad']),[0,0,.175,0,0,0],atol=1e-6,rtol=0): raise ValueError('TCP differs from nominal model')
    expected={(c,h) for c in CELLS for h in (20,30,50,75,100,150)}
    actual={(r['cell'],r['z_add_mm']) for r in data['rows']}
    if actual!=expected or len(data['rows'])!=540: raise ValueError('Invalid survey grid')
    out={k:[] for k in expected}
    for row in data['rows']:
        if row['status']!='candidate' or row.get('native_pose_limits') is not True: continue
        k=row['cell'],row['z_add_mm']; p=vec(row['pose_m_rad'])
        for a in row['attempts']:
            if not (a.get('ik') and a.get('joint_limits')): continue
            q=vec(a['q_rad'])
            if any(np.max(np.abs(q-b.q))<1e-4 for b in out[k]): continue
            out[k].append(Candidate(k[0],k[1],q,p,a['seed'],True))
    return out


def nominal_ik(p,seeds,max_seeds=12):
    """Extra nominal solutions, NEVER marked controller-validated."""
    p=vec(p); R=Rotation.from_rotvec(p[3:]).as_matrix()
    def residual(q):
        t=frames(q)[-1]; return np.r_[10*(t[:3,3]-p[:3]),Rotation.from_matrix(R.T@t[:3,:3]).as_rotvec()]
    out=[]
    for seed in seeds[:max_seeds]:
        q0=np.clip(vec(seed),-2*np.pi+1e-6,2*np.pi-1e-6)
        sol=least_squares(residual,q0,bounds=(-2*np.pi,2*np.pi),max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        pe,re=pose_error(sol.x,p)
        if pe>.0002 or re>.001: continue
        if not any(np.max(np.abs((sol.x-q+np.pi)%(2*np.pi)-np.pi))<.02 for q in out):out.append(sol.x)
    return out


def sample_edge(a,b,step=.06):
    a=vec(a); b=vec(b); n=max(2,math.ceil(np.max(np.abs(b-a))/step))
    return [a+(b-a)*i/n for i in range(n+1)]


def edge(model,a,b,cartesian=False):
    samples=sample_edge(a,b)
    if cartesian:
        start=fk(a); end=fk(b); R0=Rotation.from_rotvec(start[3:]);R1=Rotation.from_rotvec(end[3:]); delta=(R0.inv()*R1).as_rotvec()
        # Preview fidelity tolerance only, not a safety limit. Local joint interpolants approximate MoveL.
        for i,q in enumerate(samples):
            t=i/(len(samples)-1); pose=fk(q)
            if np.linalg.norm(pose[:3]-(start[:3]+t*(end[:3]-start[:3])))>.004:return False
            if ( (R0*Rotation.from_rotvec(delta*t)).inv()*Rotation.from_rotvec(pose[3:]) ).magnitude()>.035:return False
    return all(model.valid(q) for q in samples)


def rrt_connect(model,a,b,iterations=350,seed=22):
    """Bounded bidirectional RRT-Connect, joint-space preview only."""
    a,b=vec(a),vec(b)
    if not(model.valid(a) and model.valid(b)):return None
    if edge(model,a,b):return [a,b]
    rng=np.random.default_rng(seed); trees=[([a],[-1]),([b],[-1])]; flipped=False
    def extend(tree,target):
        qs,parents=tree; idx=int(np.argmin(np.linalg.norm(np.array(qs)-target,axis=1))); d=target-qs[idx]; norm=np.linalg.norm(d)
        if norm<1e-9:return idx,True
        q=qs[idx]+d*min(1.,.28/norm)
        if not edge(model,qs[idx],q):return None,False
        qs.append(q);parents.append(idx);return len(qs)-1,norm<=.28
    def trace(tree,i):
        qs,par=tree; path=[]
        while i>=0:path.append(qs[i]);i=par[i]
        return path[::-1]
    lo=np.maximum(-2*np.pi,np.minimum(a,b)-1.6);hi=np.minimum(2*np.pi,np.maximum(a,b)+1.6)
    for i in range(iterations):
        t=trees[1][0][0] if i%5==0 else rng.uniform(lo,hi)
        idx,_=extend(trees[0],t)
        if idx is not None:
            target=trees[0][0][idx]
            for _ in range(60):
                j,done=extend(trees[1],target)
                if j is None:break
                if done:
                    path=trace(trees[0],idx)+trace(trees[1],j)[-2::-1]
                    if flipped:path=path[::-1]
                    return path
        trees.reverse();flipped=not flipped
    return None


class Planner:
    def __init__(self,data,expected_registration=None,model=None,home=HOME):
        self.data=data; self.nodes=load_candidates(data,expected_registration); self.model=model or ProxyModel();self.home=vec(home)
        self.pose_by_key={(r['cell'],r['z_add_mm']):vec(r['pose_m_rad']) for r in data['rows']}
    def candidates(self,cell,h,extra=False):
        k=(cell,h); out=list(self.nodes[k]); p=self.pose_by_key[k]
        if extra:
            seeds=[a.q for a in out]+[vec(a['q_rad']) for a in self.data['seeds']]
            # Explore elbow sign, wrist branch and shoulder branch, independently of qnear.
            for a in list(seeds)[:3]:
                for base,elbow,wrist in ((0,-1,1),(math.pi,1,-1),(0,1,-1),(math.pi,-1,-1)):
                    q=a.copy();q[0]=(q[0]+base+np.pi)%(2*np.pi)-np.pi;q[2]*=elbow;q[4]*=wrist;seeds.append(q)
            for q in nominal_ik(p,seeds,16):
                if not any(np.max(np.abs((q-a.q+np.pi)%(2*np.pi)-np.pi))<.03 for a in out):out.append(Candidate(cell,h,q,p,'nominal_multistart',False))
        return sorted(out,key=lambda a:(not self.model.valid(a.q),not a.native,-self.model.check(a.q)[0]))
    def coverage(self):
        rows=[]
        for cell in CELLS:
            native=[]; proxy=[]
            for h in (20,30,50,75,100,150):
                candidates=self.nodes[cell,h]
                if candidates:native.append(h)
                if any(self.model.valid(a.q) for a in candidates):proxy.append(h)
            rows.append({'cell':cell,'native_heights':native,'proxy_clear_heights':proxy,'proxy_clearance_known_real':False})
        return {'registration_id':self.data['registration_id'],'native_cells':sum(bool(r['native_heights']) for r in rows),'proxy_cells':sum(bool(r['proxy_clear_heights']) for r in rows),'rows':rows,'motion_authorized':False,'notice':NOTICE}
    def approaches(self,cell,work_h,extra=False):
        # Prefer +50 when possible, then other surveyed heights; never assume a fixed transit.
        lows=[a for a in self.candidates(cell,work_h,extra) if self.model.valid(a.q)]
        out=[]
        for h in (50,75,100,150,30,20):
            if h<=work_h:continue
            for high in self.candidates(cell,h,False):
                if not self.model.valid(high.q):continue
                for low in lows:
                    if edge(self.model,high.q,low.q,cartesian=True):
                        out.append((high,low))
        return out
    def transfer(self,a,b):
        # A graph over adjacent grid positions at one height, preserving vertical tool orientation.
        # No arbitrary joint-space rotations while simulating a carried piece.
        if a.height!=b.height:return None
        h=a.height;start=(a.cell,-1);goal=(b.cell,-2); nodes={start:a,goal:b}
        for cell in CELLS:
            for i,c in enumerate(self.nodes[cell,h]):
                if self.model.valid(c.q):nodes[cell,i]=c
        bycell={c:[] for c in CELLS}
        for k in nodes:bycell[k[0]].append(k)
        pq=[(0.,start)];dist={start:0.};prev={};expanded=set()
        while pq:
            cost,k=heapq.heappop(pq)
            if k in expanded:continue
            if k==goal:
                path=[k]
                while k!=start:k=prev[k];path.append(k)
                return [nodes[x].q for x in path[::-1]]
            expanded.add(k); c=k[0];x=ord(c[0]);y=int(c[1]);neigh=[c]
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                if 65<=x+dx<=74 and 0<=y+dy<=8:neigh.append(chr(x+dx)+str(y+dy))
            for nc in neigh:
                for n in bycell[nc]:
                    if n in expanded or n==k:continue
                    q=nodes[k].q; t=nodes[n].q
                    d=float(np.linalg.norm(t-q)); new=cost+d
                    if new>=dist.get(n,math.inf) or not edge(self.model,q,t,cartesian=True):continue
                    dist[n]=new;prev[n]=k;heapq.heappush(pq,(new,n))
        return None
    def plan(self,source,dest=None,work_h=20,extra=False):
        if source not in CELLS or (dest is not None and dest not in CELLS):raise ValueError('Invalid cell')
        if work_h not in (20,30,50):raise ValueError('Preview height must be 20, 30, or 50')
        report={'source':source,'destination':dest,'work_z_add_mm':work_h,'motion_authorized':False,'motion_command_attempted':False,'notice':NOTICE,'registration_id':self.data['registration_id'],'status':'no_preview_found','legs':[], 'native_path_validated':False,'real_collision_validated':False,'gripper_actuated':False}
        src=self.approaches(source,work_h,extra); dst=self.approaches(dest,work_h,extra) if dest else []
        report['source_approaches']=len(src);report['destination_approaches']=len(dst)
        # bounded search, ranked by distance from Home; direct before RRT
        src.sort(key=lambda ab: (not ab[0].native or not ab[1].native,np.linalg.norm(ab[0].q-self.home)))
        def leg(name,kind,path):return {'name':name,'type':kind,'preview_q_rad':[q.tolist() for q in path]}
        for high,low in src:
            path=rrt_connect(self.model,self.home,high.q,iterations=120)
            if path is None:continue
            legs=[leg('home_to_source','J_preview',path),leg('source_lower','L_sample_preview',[high.q,low.q]),leg('source_lift','L_sample_preview',[low.q,high.q])]
            if dest:
                for dh,dl in dst:
                    if dh.height!=high.height:continue
                    transfer=self.transfer(high,dh)
                    if transfer is None:continue
                    ret=rrt_connect(self.model,dh.q,self.home,iterations=120)
                    if ret is None:continue
                    legs+= [leg('transfer','L_grid_preview',transfer),leg('destination_lower','L_sample_preview',[dh.q,dl.q]),leg('destination_lift','L_sample_preview',[dl.q,dh.q]),leg('return_home','J_preview',ret)]
                    report.update(status='proxy_preview_found',transit_z_add_mm=high.height,legs=legs,survey_endpoints_only=all(x.native for x in (high,low,dh,dl)))
                    return self.annotate(report)
            else:
                report.update(status='proxy_preview_found',transit_z_add_mm=high.height,legs=legs+[leg('return_home','J_preview',path[::-1])],survey_endpoints_only=high.native and low.native)
                return self.annotate(report)
        return report

    def annotate(self,report):
        minimum=(math.inf,'','')
        for leg in report['legs']:
            points=leg['preview_q_rad']; gap=(math.inf,'')
            for a,b in zip(points,points[1:]):
                for q in sample_edge(a,b):
                    current=self.model.check(q)
                    if current[0]<gap[0]:gap=current
            leg['min_proxy_gap_mm']=round(gap[0]*1000,3);leg['closest_proxy_pair']=gap[1]
            if gap[0]<minimum[0]:minimum=(gap[0],gap[1],leg['name'])
        report.update(min_proxy_gap_mm=round(minimum[0]*1000,3),closest_proxy_pair=minimum[1],closest_proxy_leg=minimum[2])
        return report

    def route_coverage(self,work_h=20,progress=lambda n,total:None):
        rows=[]
        for i,cell in enumerate(CELLS):
            r=self.plan(cell,work_h=work_h)
            rows.append({k:r.get(k) for k in ('source','status','transit_z_add_mm','min_proxy_gap_mm','closest_proxy_pair')})
            progress(i+1,len(CELLS))
        return {'registration_id':self.data['registration_id'],'work_z_add_mm':work_h,'preview_cells':sum(r['status']=='proxy_preview_found' for r in rows),'total_cells':90,'rows':rows,'motion_authorized':False,'native_path_validated':False,'real_collision_validated':False,'notice':NOTICE}


def report_file(path):return json.loads(Path(path).read_text(encoding='utf-8'))
