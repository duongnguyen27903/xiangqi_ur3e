"""Read-only interpretation of SUSGRIP evidence, not proof of grasp or release."""
import math


def classify(data, info, phase):
    result={'phase':phase,'classification':'unknown','reason':'Incomplete or inconsistent feedback',
            'grasp_verified':False,'release_verified':False,'motion_authorized':False}
    try:
        d=data['device']; s=info['status']; m=info['motion']; sample=data['samples'][phase]
        if phase not in ('pick','place'):raise ValueError('Invalid phase')
        if not (info['verified'] is True and info['normal_mode'] is True and s['ready'] is True and
                s['moving'] is False and s['emcy'] is False and s['error']==0):
            raise ValueError('Device not stationary and ready')
        if list(info['connection'])!=list(d['connection']) or list(info['firmware'])!=list(d['firmware']) or info['offset_mm']!=d['offset_mm']:
            raise ValueError('Device identity mismatch')
        if any(m[k]!=d[k] for k in ('speed_mm_s','force_percent')):raise ValueError('Device setting mismatch')
        target=d['close_mm' if phase=='pick' else 'open_mm']; pos=s['position_mm']; code=s['object_code']; state=s['object_state']
        if m['target_mm']!=target:raise ValueError('Last command target differs from taught profile')
        expected={0:'NONE',1:'CLOSING_CONTACT',2:'OPENING_CONTACT',241:'CLOSING_FULL_FORCE',242:'OPENING_FULL_FORCE'}
        if expected.get(code)!=state or not math.isfinite(pos):raise ValueError('Inconsistent feedback')
        if not 0<=pos<=130:raise ValueError('Position out of nominal range')
        result.update(target_mm=target,actual_mm=pos,object_state=state,object_code=code,
                      motor_marms=s.get('motor_marms'),observed_sample_mm=sample['position_mm'])
        if phase=='pick' and code in (1,241) and target<pos<d['open_mm'] and abs(pos-sample['position_mm'])<=1:
            result.update(classification='grasp_candidate',reason='Closing resistance and position near taught sample; object identity/retention not proven')
        elif phase=='pick' and code==0 and abs(pos-target)<=1:
            result.update(classification='miss_candidate',reason='Target reached without contact indication; no automatic retry')
        elif phase=='place' and code==0 and abs(pos-target)<=1 and abs(pos-sample['position_mm'])<=1:
            result.update(classification='release_candidate',reason='Open position and no object indication; placement not proven')
        else: result.update(reason='Feedback outside provisional sample pattern')
    except (KeyError,TypeError,ValueError,OverflowError) as e:
        result['reason']=str(e)
    return result


def simulated_feedback(data, phase, scenario):
    """Synthetic observations, never sent to the driver."""
    d=data['device']; s=data['samples'][phase]; target=d['close_mm' if phase=='pick' else 'open_mm']
    pos=s['position_mm']; state=s['object_state']; code={'NONE':0,'CLOSING_CONTACT':1,'CLOSING_FULL_FORCE':241}.get(state,-1)
    if phase=='pick' and scenario=='miss':pos=target;code=0;state='NONE'
    if phase=='pick' and scenario=='ambiguous':pos=s['position_mm'];code=0;state='NONE'
    if phase=='pick' and scenario=='fault':code=0;state='NONE'
    if phase=='place' and scenario=='release_failed':pos=d['close_mm'];code=242;state='OPENING_FULL_FORCE'
    fault=phase=='pick' and scenario=='fault'
    return {'connection':d['connection'],'firmware':d['firmware'],'offset_mm':d['offset_mm'],
            'verified':True,'normal_mode':True,'motion':{'target_mm':target,'speed_mm_s':d['speed_mm_s'],'force_percent':d['force_percent']},
            'status':{'position_mm':pos,'object_code':code,'object_state':state,'ready':not fault,'moving':False,'emcy':False,'error':20 if fault else 0}}
