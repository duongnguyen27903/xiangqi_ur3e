"""Standalone offline CLI: no camera, network, robot connection or motion."""
import argparse,json
from pathlib import Path
from robot_controller.offline_planner import Planner,report_file
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--survey',type=Path,default=ROOT/'planner_data/reachability_reference.json')
    ap.add_argument('--source',default='E8');ap.add_argument('--destination',default='J0')
    ap.add_argument('--height',type=int,choices=[20,30,50],default=20)
    ap.add_argument('--coverage',action='store_true');ap.add_argument('--extra-ik',action='store_true')
    ap.add_argument('--output',type=Path,default=ROOT/'calibration_v7/planner/offline_cli.json')
    args=ap.parse_args();p=Planner(report_file(args.survey));r=p.route_coverage(args.height) if args.coverage else p.plan(args.source,args.destination,args.height,args.extra_ik)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in r.items() if k not in ('legs','rows')},indent=2));print(args.output)
