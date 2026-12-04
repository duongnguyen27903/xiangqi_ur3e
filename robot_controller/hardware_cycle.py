"""Hardware orchestration for a separately commissioned loaded route.

This is NOT a route authority. The present PickPlace.preview output is not a
commissioned route and cannot be consumed by this executor. No production
route authority is supplied by this version. Never expose the authority as a
browser option, file flag, or request parameter.
"""
from datetime import datetime, timezone
from uuid import uuid4
import numpy as np
from robot_controller import motion_cycle as motion
from robot_controller import test_a0_motion as arm
from robot_controller.cycle_preview import LEG_NAMES, digest
from robot_controller.grasp_verification import classify
from vision.fixed_camera import atomic_json


class HardwareCycle:
    """Run one supervised cycle with exclusive ownership of both devices.

    The integration must supply an independent commissioned-route authority:
    prepare(src, dst, reg, taught) returns a one-use reviewed route object with
    real Leg objects, recheck(ctl, pose, q, leg), check_end(pose,q,leg),
    check_environment(phase), and verify(phase, feedback). Those callbacks
    must validate actual geometry, occupancy, and independent observations;
    this module does not certify geometry or promote preview diagnostics.
    """
    def __init__(self, pick_place, work_lock, authority=None):
        self.pp = pick_place
        self.work_lock = work_lock
        self.authority = authority

    def run(self, src, dst, *, confirmed, publishing=False, cancelled=lambda: False):
        log = {'cycle_id': uuid4().hex, 'source': src, 'destination': dst,
               'started_utc': datetime.now(timezone.utc).isoformat(),
               'stage': 'preflight', 'status': 'blocked', 'events': [],
               'motion_command_attempted': False, 'gripper_command_attempted': False,
               'completed': False, 'home_reached': False}
        directory = self.pp.directory / 'hardware_cycles'
        path = directory / (log['cycle_id'] + '.json')

        def save():
            atomic_json(path, log)

        with self.work_lock, self.pp.grip.lock:
            try:
                if cancelled(): raise RuntimeError('Game task cancelled before start')
                if not confirmed or publishing:
                    raise RuntimeError('Supervised cycle confirmation required; game publishing must be off')
                if self.authority is None:
                    raise RuntimeError('No commissioned loaded-route authority; preview cannot execute')
                reg, key = self.pp.context()
                taught = self.pp.load()
                original = digest(taught)
                pick, place = self.pp.targets(reg, taught, src, dst)
                device = taught['device']
                grip = self.pp.grip
                if not grip.config or grip.config[0] != 'hardware' or grip.uncertain:
                    raise RuntimeError('Verified hardware gripper connection required')
                def device_check(info):
                    s = info['status']; m = info['motion']
                    if (list(info['connection']) != list(device['connection']) or
                        list(info['firmware']) != list(device['firmware']) or
                        info['offset_mm'] != device['offset_mm'] or
                        any(m[k] != device[k] for k in ('speed_mm_s', 'force_percent')) or
                        not info['verified'] or not info['normal_mode'] or not s['ready'] or
                        s['moving'] or s['emcy'] or s['error'] != 0):
                        raise RuntimeError('Gripper profile or ready state changed')
                device_check(grip.inspect())
                home = self.pp.board.home_q()
                ip = key['robot_ip']; tcp = arm.vec(key['expected_tcp_offset_m_rad'])
                # Only a trusted in-process commissioned route provider; no preview JSON.
                route = self.authority.prepare(src, dst, reg, taught)
                legs = tuple(route.legs)
                if (tuple(x.name for x in legs) != LEG_NAMES or
                    any(not isinstance(x, motion.Leg) for x in legs) or
                    tuple(x.kind for x in legs) != ('J','L','L','L','L','L','J')):
                    raise ValueError('Unexpected commissioned leg sequence')
                for leg in legs:
                    arm.vec(leg.q)
                    if leg.pose is not None: arm.vec(leg.pose)
                    if leg.kind == 'L' and leg.pose is None: raise ValueError('Missing Cartesian pose')
                if (not np.allclose(legs[1].pose, pick, atol=1e-8, rtol=0) or
                    not np.allclose(legs[4].pose, place, atol=1e-8, rtol=0) or
                    legs[-1].pose is not None or not np.allclose(legs[-1].q, home, atol=1e-8, rtol=0)):
                    raise ValueError('Commissioned endpoints differ from taught pick/place/Home')
                route_identity = digest([x.data() for x in legs])
                def context_check():
                    if self.pp.context()[1] != key or digest(self.pp.load()) != original:
                        raise RuntimeError('Robot/registration/taught configuration changed')
                    if digest([x.data() for x in legs]) != route_identity:
                        raise RuntimeError('Reviewed route changed')
                    if not np.array_equal(self.pp.board.home_q(), home):
                        raise RuntimeError('Home changed')
                def guard(phase):
                    if cancelled(): raise RuntimeError('Game task cancelled: '+phase)
                    context_check()
                    route.check_environment(phase)  # must raise on invalid scene/conditions
                def verify(phase, info):
                    if route.verify(phase, info) is not True:
                        raise RuntimeError('Independent verification failed: ' + phase)
                guard('initial')
                with self.pp.hover.receive(ip) as rr:
                    _, q, _ = arm.state(rr, True)
                    if not motion.at_home(q, home): raise RuntimeError('Cycle must start at reviewed Home')
                # Keep the gripper session connected throughout; other app actions
                # remain excluded by work_lock and the gripper session lock.
                # Close the arm's RTDE control program between legs, allowing the
                # existing stationary/STOPPED check to protect each gripper command.
                log['status'] = 'running'
                log['registration_id'] = key['registration_id']
                log['taught_digest'] = original
                log['route_digest'] = route_identity
                save()
                verify('initial_empty', grip.inspect())
                def grip_step(name, target, phase):
                    guard(name)
                    device_check(grip.inspect())
                    log['stage'] = name
                    event = {'action': name, 'target_mm': target, 'attempted': True, 'completed': False}
                    log['events'].append(event); log['gripper_command_attempted'] = True
                    save()
                    info = grip.move(target, confirmed=confirmed, publishing=publishing)
                    device_check(info)
                    result = classify(taught, info, phase)
                    event['feedback'] = info; event['classification'] = result
                    save()
                    expected = 'grasp_candidate' if phase == 'pick' else 'release_candidate'
                    if result['classification'] != expected:
                        raise RuntimeError('Unexpected gripper response: '+result['classification'])
                    verify(name, info)
                    event['completed'] = True; save()
                def arm_step(leg, held):
                    guard(leg.name)
                    info = grip.inspect(); device_check(info)
                    phase = 'pick' if held else 'place'
                    expected = 'grasp_candidate' if held else 'release_candidate'
                    if classify(taught, info, phase)['classification'] != expected:
                        raise RuntimeError('Gripper state changed before '+leg.name)
                    log['stage'] = leg.name
                    event = {'action': leg.name, 'held': held, 'motion_command_attempted': False, 'completed': False}
                    log['events'].append(event); save()
                    try:
                        with self.pp.hover.receive(ip) as rr:
                            arm.state(rr, True)
                            with self.pp.hover.control(ip) as ctl:
                                self.pp.hover.check_tcp(ctl, tcp)
                                # Re-use the existing native checks, settling and stop-on-fault
                                # behavior. No fallback plan, no automatic recovery or retry.
                                actual, q = motion.execute(ctl, rr, [leg], event, arm.SPEED,
                                    lambda: guard(leg.name), joint_speed=.15,
                                    pre_leg=lambda p, q, l: route.recheck(ctl, p, q, l),
                                    post_leg=route.check_end)
                        event['actual_m_rad'] = actual.tolist(); event['actual_q_rad'] = q.tolist()
                        if leg.name == 'home_J': log['home_reached'] = motion.at_home(q, home)
                        info = grip.inspect(); device_check(info)
                        if classify(taught, info, phase)['classification'] != expected:
                            raise RuntimeError('Gripper state changed during '+leg.name)
                        verify(leg.name, info)
                        event['completed'] = True
                    finally:
                        log['motion_command_attempted'] |= bool(event['motion_command_attempted'])
                        save()
                grip_step('open_empty', device['open_mm'], 'place')
                for leg in legs[:2]: arm_step(leg, False)
                grip_step('close_pick', device['close_mm'], 'pick')
                for leg in legs[2:5]: arm_step(leg, True)
                grip_step('open_place', device['open_mm'], 'place')
                for leg in legs[5:]: arm_step(leg, False)
                if not log['home_reached']: raise RuntimeError('Home not confirmed')
                guard('final'); verify('final_board', grip.inspect())
                log.update(stage='complete', status='complete', completed=True)
            except Exception as exc:
                log['error'] = str(exc)
                if log['status'] == 'running': log['status'] = 'stopped'
                # Never issue Home/open/close or retry after any failure.
            finally:
                log['finished_utc'] = datetime.now(timezone.utc).isoformat()
                save()
        return log
