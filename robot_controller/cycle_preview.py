"""Offline state machine: no adapters for RTDE or Modbus writes by design."""
import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from robot_controller.grasp_verification import classify, simulated_feedback

LEG_NAMES=('approach_source','lower_pick','lift_with_piece','transfer_with_piece','lower_place','lift_empty','home_J')
SCENARIOS=('normal','miss','ambiguous','fault','release_failed','camera_failed')


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def expected_sequence(d):
    return [{'action':'gripper_open','mm':d['open_mm']},
            {'action':'arm_preview','leg':'approach_source'},{'action':'arm_preview','leg':'lower_pick'},
            {'action':'gripper_close','mm':d['close_mm']},{'action':'operator_verify_grasp'},
            *[{'action':'arm_preview','leg':n} for n in LEG_NAMES[2:5]],
            {'action':'gripper_open','mm':d['open_mm']},{'action':'operator_verify_release'},
            *[{'action':'arm_preview','leg':n} for n in LEG_NAMES[5:]],{'action':'camera_verify'}]


def audit(plan, taught, margin=5):
    margin=float(plan.get("proxy_review_margin_mm",margin))
    if not math.isfinite(margin) or margin<=0:raise ValueError("Invalid review margin")
    if plan.get('stage')!='preview_ready' or plan.get('dry_run') is not True or any(plan.get(k) is not False for k in ('motion_authorized','motion_command_attempted','gripper_actuated','real_collision_validated')):
        raise ValueError('Require a read-only preview')
    if set(taught.get('samples',{}))!={'pick','place'} or plan.get('device')!=taught.get('device'):
        raise ValueError('Taught profile mismatch')
    if plan.get('registration_id')!=taught.get('registration_id') or plan.get('taught_digest')!=digest(taught):
        raise ValueError('Preview not bound to current taught profile; generate fresh preview')
    if plan.get('sequence')!=expected_sequence(taught['device']):raise ValueError('Unexpected cycle sequence')
    route=plan['planned_route']
    if tuple(x['name'] for x in route)!=LEG_NAMES:raise ValueError('Unexpected route order')
    blockers=['Research-only model; exact tool, accessories, payload and swept volumes not validated',
              'Physical execution coordinator is not enabled']
    if plan.get('scene',{}).get('status')!='snapshot_unverified':blockers.append('No occupancy snapshot')
    else:blockers.append('Vision snapshot is not physical collision validation')
    rows=[]
    for leg in route:
        if leg.get('motion_authorized') is not False:raise ValueError('Unexpected executable leg')
        qs=leg.get('sampled_q_rad',[])
        if not qs or any(len(q)!=6 or not all(math.isfinite(v) for v in q) for q in qs):raise ValueError('Invalid joint samples')
        old=float(leg['min_proxy_gap_mm']); g=leg['precision_geometry']; new=float(g['estimated_gap_mm'])
        if not math.isfinite(old) or not math.isfinite(new):raise ValueError('Invalid diagnostic gap')
        flagged=old<margin or new<margin or g.get('possible_overlap') is not False
        if flagged:blockers.append(f"{leg['name']}: estimated clearance below review threshold")
        rows.append({'leg':leg['name'],'samples':len(qs),'legacy_gap_mm':old,'precision_gap_mm':new,
                     'closest_pair':g['closest_pair'],'review_required':flagged,
                     'held_offset_hypothesis':leg.get('held_offset_hypothesis'),
                     'observed_release_opening_hypothesis':leg.get('observed_release_opening_hypothesis')})
    return {'legs':rows,'blockers':blockers,'motion_authorized':False,'real_collision_validated':False}


def begin(plan,taught,scenario):
    if scenario not in SCENARIOS:raise ValueError('Unknown simulation scenario')
    a=audit(plan,taught)
    return {'mode':'offline_simulation','status':'running','scenario':scenario,'index':0,'history':[],
            'plan_digest':digest(plan),'taught_digest':digest(taught),'source':plan['cell'],'destination':plan['destination'],
            'audit':a,'motion_authorized':False,'motion_command_attempted':False,'gripper_actuated':False,
            'real_collision_validated':False,'started_utc':datetime.now(timezone.utc).isoformat()}


def advance(state,plan,taught):
    if state.get('mode')!='offline_simulation' or state.get('status')!='running':raise ValueError('Start a new simulation')
    if digest(plan)!=state['plan_digest'] or digest(taught)!=state['taught_digest']:raise ValueError('Preview/profile changed; restart')
    out=copy.deepcopy(state); i=out['index']; step=plan['sequence'][i]; action=step['action']; event={'step':i+1,**step,'simulated':True,'result':'simulated'}
    if action=='arm_preview':
        event['diagnostic']=next(x for x in out['audit']['legs'] if x['leg']==step['leg'])
    elif action in ('operator_verify_grasp','operator_verify_release'):
        phase='pick' if action=='operator_verify_grasp' else 'place'
        feedback=simulated_feedback(taught,phase,out['scenario']); evidence=classify(taught,feedback,phase)
        event['feedback']=feedback;event['evidence']=evidence
        if evidence['classification']!=('grasp_candidate' if phase=='pick' else 'release_candidate'):
            out['status']='stopped';event['result']='blocked_simulation'
        else:event['result']='candidate_only_simulated_operator_confirmation'
    elif action=='camera_verify':
        if out['scenario']=='camera_failed':out['status']='stopped';event['result']='simulated_camera_mismatch'
        else:event['result']='synthetic_board_match_not_real_camera'
    out['history'].append(event);out['index']=i+1
    if out['index']==len(plan['sequence']) and out['status']=='running':out['status']='simulation_complete'
    return out
