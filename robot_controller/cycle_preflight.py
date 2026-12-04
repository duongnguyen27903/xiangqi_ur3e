"""Consolidate existing native-query preview and review, without issuing motion."""
from robot_controller.cycle_preview import audit
from robot_controller.grasp_verification import classify
from vision.fixed_camera import atomic_json
import math
from vision.project_datum import project_datum, reference_z_mm


def compare_contact_candidate(plan, candidate_mm=None):
    """Record operator-proposed reference for diagnosis only, never a motion target."""
    ref=(plan.get('measured_contact_reference') or {}).get('reference_z_mm')
    candidate=reference_z_mm() if candidate_mm is None else float(candidate_mm)
    if not math.isfinite(candidate):raise ValueError('Invalid contact candidate')
    observed=None if ref is None else float(ref)
    return {'candidate_z_mm':candidate,'measured_min_z_mm':observed,
            'below_measured_min_mm':None if observed is None else observed-candidate,
            'below_taught_pick_mm':float(plan['pick_pose_m_rad'][2])*1000-candidate,
            'below_taught_place_mm':float(plan['place_pose_m_rad'][2])*1000-candidate,
            'physical_surface_validated':False,'motion_authorized':False,
            'note':'Operator-declared project datum; no target, offset, or collision bound changed.'}


def feedback_after_move(pick_place, info, target):
    """Interpret the already-returned real response; no extra device request/write."""
    if not info.get('connection') or info['connection'][0] != 'hardware':
        return None
    try:
        taught = pick_place.load()
        d = taught['device']
        phase = 'pick' if target == d['close_mm'] else 'place' if target == d['open_mm'] else None
        if phase is None:
            return None
        return classify(taught, info, phase)
    except Exception as exc:
        # A diagnostic failure must not rewrite the outcome of an already sent command.
        return {'classification': 'unknown', 'reason': str(exc), 'motion_authorized': False,
                'grasp_verified': False, 'release_verified': False}


def review(pick_place, plan):
    """No promotion of a diagnostic route, even if controller reports no fault."""
    a = audit(plan, pick_place.load())
    report = {'source': plan['cell'], 'destination': plan['destination'],
              'stage': 'blocked_for_physical_execution', 'motion_authorized': False,
              'motion_command_attempted': False, 'gripper_actuated': False,
              'real_collision_validated': False, 'audit': a,
              'piece_diameter_mm': plan.get('piece_diameter_mm'),
              'contact_candidate':compare_contact_candidate(plan),
              'project_datum':project_datum(),
              'reference_z_min_mm': (plan.get('measured_contact_reference') or {}).get('reference_z_mm'),
              'notice': 'Native IK and diagnostic geometry only; no commissioned loaded route; hardware executor is not enabled in dashboard.'}
    atomic_json(pick_place.directory/'last_cycle_preflight.json', report)
    return report
