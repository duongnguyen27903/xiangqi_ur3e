"""SVG preview only, no robot interface."""
import html
import numpy as np
from robot_controller.offline_planner import frames, sample_edge


def route_samples(report):
    result=[]
    for leg in report.get('legs',[]):
        qs=leg['preview_q_rad']
        for a,b in zip(qs,qs[1:]):
            for q in sample_edge(a,b):result.append((leg['name'],q))
    return result


def draw_route(report,data,percent=0):
    samples=route_samples(report)
    if not samples:return '<p>Không tìm được tuyến mô phỏng. Không gửi lệnh robot.</p>'
    i=min(len(samples)-1,max(0,round(float(percent)/100*(len(samples)-1))))
    name,q=samples[i];p=np.array([x[:3,3] for x in frames(q)])*1000
    tips=np.array([frames(x)[-1][:3,3] for _,x in samples])*1000
    grid={r['cell']:np.array(r['pose_m_rad'][:3])*1000 for r in data['rows'] if r['z_add_mm']==20}
    items=[]
    def xy(pt):return (170+pt[0]*.43,35-pt[1]*.43)
    def yz(pt):return (495+pt[1]*.43,330-pt[2]*.43)
    def line(a,b,stroke,width=1):
        items.append(f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"/>')
    def dot(a,rad,color):items.append(f'<circle cx="{a[0]:.2f}" cy="{a[1]:.2f}" r="{rad}" fill="{color}"/>')
    def poly(points,color,width):
        s=' '.join(f'{x:.2f},{y:.2f}' for x,y in points);items.append(f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>')
    for c,pt in grid.items():
        x,y=c[0],int(c[1]);n=chr(ord(x)+1)+str(y);m=x+str(y+1)
        if n in grid:line(xy(pt),xy(grid[n]),'#a49b8b')
        if m in grid:line(xy(pt),xy(grid[m]),'#a49b8b')
        if c in (report['source'],report.get('destination')):dot(xy(pt),4,'#d69234')
    line(yz([-200,-560,6.75]),yz([200,100,6.75]),'#97816a',3)
    dot(xy([0,0,0]),8,'#64748b');dot(yz([0,0,0]),8,'#64748b')
    for transform in (xy,yz):
        poly([transform(t) for t in tips],'#248f75',2)
        poly([transform(t) for t in p],'#3d6490',6)
        for j,t in enumerate(p):dot(transform(t),4 if j<7 else 5,'#e49c36' if j==7 else '#71849b')
    items.append('<text x="16" y="19" fill="#64748b" font-size="12">XY (nhìn từ trên)</text><text x="350" y="19" fill="#64748b" font-size="12">YZ (nhìn ngang)</text>')
    return f'<svg viewBox="0 0 680 350" width="100%" xmlns="http://www.w3.org/2000/svg">{"".join(items)}</svg><p>Chặng {html.escape(name)} · mẫu {i+1}/{len(samples)} · đường xanh lá = TCP mô phỏng. Xương robot danh định, không phải mesh thật.</p>'
