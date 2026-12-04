"""SG.2.1 firmware 2.4.6. No UR3e arm control, no persistent config writes."""
from dataclasses import dataclass, asdict
from threading import RLock
import time
from .rtu import RTU, ProtocolError

OBJ = {0:'NONE',1:'CLOSING_CONTACT',2:'OPENING_CONTACT',241:'CLOSING_FULL_FORCE',242:'OPENING_FULL_FORCE'}
ERRORS = {0:'NONE',1:'INVALID_COMMAND',2:'GRASP_FAILURE',3:'UNDER_VOLTAGE',4:'OVER_VOLTAGE',5:'OVER_CURRENT',17:'INTERNAL_FAILURE',18:'MEMORY',19:'INVALID_FINGER_DATA',20:'MECHANICALLY_BLOCKED'}
def signed(v): return v-65536 if v & 0x8000 else v

def integer(v,lo,hi,name):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not lo<=v<=hi or int(v)!=v:
        raise ValueError(f'{name}: integer {lo}..{hi} required')
    return int(v)

@dataclass(frozen=True)
class Status:
    mode: str
    raw: tuple
    position_mm: int
    speed_mm_s: int
    motor_marms: int
    error: int
    moving: bool
    object_code: int
    emcy: bool
    voltage_v: float
    current_a: float
    @property
    def object_detected(self): return self.object_code in (1,2,241,242)
    @property
    def object_state(self): return OBJ.get(self.object_code, f"UNKNOWN_{self.object_code}")
    @property
    def fault(self): return self.error!=0
    @property
    def ready(self): return not self.fault and not self.emcy and not self.moving
    def as_dict(self): return {**asdict(self),'object_state':self.object_state,'error_text':ERRORS.get(self.error,'UNKNOWN'),'ready':self.ready}

def decode(raw, mode='hardware'):
    r=tuple(raw)
    if len(r)!=10 or r[0]!=0x562f or any(not 0<=v<=65535 for v in r): raise ProtocolError(f'Wrong status: {r}')
    if r[4]>255 or r[5] not in (0,1) or r[6] not in OBJ or r[7] not in (0,65535): raise ProtocolError(f'Unknown status bits: {r}')
    return Status(mode,r,r[1],signed(r[2]),signed(r[3]),r[4],bool(r[5]),r[6],bool(r[7]),r[8]/1000,r[9]/1000)

class GripperController:
    def __init__(self, mode='simulation', port=None, slave=2, baud=115200, transport_factory=RTU, travel_min=None, travel_max=None):
        if mode not in ('simulation','hardware'): raise ValueError('mode')
        self.mode=mode; self.port=port; self.slave=slave; self.baud=baud
        self.travel_min=None if travel_min is None else integer(travel_min,0,65535,'min'); self.travel_max=None if travel_max is None else integer(travel_max,0,65535,'max')
        self.last_parameters=None
        self._factory=transport_factory; self._bus=None; self._armed=False; self._lock=RLock(); self.version=None; self._verified=False
        self._target=None; self._direction=0; self._sequence=0
    @property
    def armed(self): return self._armed
    def connect(self):
        with self._lock:
            if self._bus: return self.status()
            if self.mode=='hardware' and not self.port: raise ValueError('Select COM port')
            self._bus=self._factory(self.port,slave=self.slave,baud=self.baud) if self.mode=='hardware' else SimBus()
            try:
                self.version=tuple(self._bus.read_inputs(0x100,5))
                self._verified=len(self.version)==5 and self.version[:2]==(2,4) and 5<=self.version[2]<=255
                s=self.status(); return s
            except Exception:
                self.disconnect(); raise
    def _require(self):
        if self._bus is None: raise RuntimeError('Not connected')
    def status(self):
        with self._lock:
            self._require()
            try:
                s=decode(self._bus.read_inputs(0,10),self.mode)
                if s.fault or s.emcy: self._armed=False
                return s
            except Exception:
                self._armed=False; raise
    def inspect(self):
        with self._lock:
            self._require()
            try:
                s=self.status()
                motion=self._bus.read_holding(0,7)
                mode=self._bus.read_holding(0x101,1)[0]
                offset=signed(self._bus.read_holding(0x10a,1)[0])
                ocp,uncaged,hold,decay=self._bus.read_holding(0x110,4)
                return {'firmware':self.version,'verified':self._verified,'status':s.as_dict(),'motion':dict(zip(('emcy','target_mm','speed_mm_s','accel_mm_s2','force_percent','deform_mm','collision_marms'),motion)), 'normal_mode':mode==0,'offset_mm':offset,'ocp_ma':ocp,'uncaged':uncaged,'hold_ms':hold,'decay':decay}
            except Exception:
                self._armed=False; raise
    def _check(self,info):
        s=info['status']
        if not info['verified']: raise RuntimeError('Firmware outside SG.2.1 scope (2.4.5..2.4.255)')
        if not info['normal_mode']: raise RuntimeError('Device is in IO Only mode; digital input overrides Modbus motion')
        if s['error'] or s['emcy']: raise RuntimeError(f"Device ERROR={s['error']} / EMCY={s['emcy']}; inspect before recovery")
    def position_limits(self, offset=0):
        # SG.2.1 p14,33-34: nominal 1..130 mm, shifted by configured offset.
        lo,hi=max(0,1+offset),min(65535,130+offset)
        if self.travel_min is not None: lo=max(lo,self.travel_min)
        if self.travel_max is not None: hi=min(hi,self.travel_max)
        if lo>hi: raise ValueError('No supported nonnegative position in configured range')
        return lo,hi
    def arm(self, *, operator_confirmed=False):
        """Optional GUI session flag, not required by the V7 API. No writes."""
        with self._lock:
            self._armed=False
            self._check(self.inspect()); self._armed=True
    def disarm(self):
        """Clear GUI session flag only. Does not stop motion or lock direct API."""
        with self._lock: self._armed=False
    def move_to(self, position_mm, speed_mm_s=None, force_percent=None, accel_mm_s2=None, deform_mm=None, collision_marms=None, *, allow_step=None):
        """Native command. Omitted parameters stay unchanged. ACK is not arrival.
        No GUI arm or step confirmation. Device protection/settings are untouched.
        """
        with self._lock:
            self._require()
            self._target=None; self._sequence+=1; self.last_parameters=None
            try:
                info=self.inspect(); self._check(info)
                lo,hi=self.position_limits(info['offset_mm'])
                p=integer(position_mm,lo,hi,'position')
                if force_percent is not None and info['uncaged']!=0:
                    raise ValueError('SG.2.1 gives conflicting Uncaged force units; percent writes unsupported in this mode')
                args=[(2,speed_mm_s,0,240,'speed'),(3,accel_mm_s2,0,65535,'accel'),(4,force_percent,0,100,'force'),(5,deform_mm,1,65535,'deform'),(6,collision_marms,0,65535,'collision')]
                params=[(a,integer(v,l,h,n)) for a,v,l,h,n in args if v is not None]
                # Validate all supplied values before any write; only write requested fields.
                # Position executes immediately, so send parameters first. The device
                # may clamp speed/accel; read back actual values rather than reject clamps.
                for a,v in params: self._bus.write_single(a,v)
                actual=self._bus.read_holding(2,5)
                self.last_parameters=dict(zip(('speed_mm_s','accel_mm_s2','force_percent','deform_mm','collision_marms'),actual))
                for a,v in params:
                    if a in (4,5,6) and actual[a-2]!=v:
                        raise ProtocolError(f'Unexpected readback at {a:#06x}; position not sent')
                pre=self.status()
                if pre.fault or pre.emcy: raise RuntimeError('Device fault/EMCY after parameter write')
                delta=p-pre.position_mm
                self._bus.write_single(1,p)
                self._target=p; self._direction=(delta>0)-(delta<0)
                return self.status()
            except Exception:
                self._armed=False; self._target=None; raise
    def open(self,position_mm=60,**kwargs): return self.move_to(position_mm,**kwargs)
    def close(self,position_mm=30,**kwargs): return self.move_to(position_mm,**kwargs)
    def wait_until_done(self,timeout=20,poll=.15):
        """Returns reached / contact / full_force; never asserts a piece is held."""
        if not 0<poll or not 0<timeout: raise ValueError('poll/timeout')
        with self._lock:
            target=self._target; direction=self._direction; sequence=self._sequence
        if target is None: raise RuntimeError('No command to monitor')
        deadline=time.monotonic()+timeout; started=time.monotonic(); stable=0; previous=None
        while time.monotonic()<deadline:
            with self._lock:
                if self._sequence!=sequence or self._target!=target: raise RuntimeError('Command changed; use physical stop if needed')
                s=self.status()
                if s.fault or s.emcy: raise RuntimeError(f'Fault/EMCY: {s.as_dict()}')
                if not s.moving and time.monotonic()-started>=.25:
                    result=None
                    if s.object_code in ((1,241) if direction<0 else (2,242) if direction>0 else (1,2,241,242)):
                        result='full_force' if s.object_code in (241,242) else 'contact'
                    elif s.object_code==0 and abs(s.position_mm-target)<=1: result='reached'
                    stable=(stable+1 if result==previous else 1) if result else 0
                    previous=result
                    if stable>=2: return result,s
                else: stable=0; previous=None
            time.sleep(poll)
        self.disarm(); raise TimeoutError('No confirmed completion; motion may continue; use physical stop')
    def stop(self):
        """Software EMCY drops holding force; can drop objects. Not a safety-rated stop."""
        with self._lock:
            self._armed=False; self._target=None; self._require()
            if not self._verified: raise RuntimeError('Firmware not verified; use physical stop')
            if self._bus.read_holding(0x101,1)[0]!=0: raise RuntimeError('IO-only overrides EMCY; use physical stop')
            self._bus.write_single(0,65535)
            s=self.status()
            if not s.emcy: raise ProtocolError('EMCY not confirmed; use physical stop')
            return s
    def release_emcy(self):
        """Explicit device EMCY release clears errors (SG.2.1 p44). Never automatic."""
        with self._lock:
            self._require(); self._armed=False; self._target=None; self._sequence+=1
            if not self._verified or self._bus.read_holding(0x101,1)[0]!=0:
                raise RuntimeError('Require supported firmware and Normal mode for EMCY release')
            self._bus.write_single(0,0)
            return self.status()
    def disconnect(self):
        with self._lock:
            self._armed=False; self._verified=False; self._target=None
            if self._bus:
                try: self._bus.close()
                finally: self._bus=None

class SimBus:
    def __init__(self,*args,**kwargs):
        self.r=[0x562f,48,0,0,0,0,0,0,24430,1]
        self.h={**dict(enumerate([0,48,10,60,10,3,1200])),0x101:0,0x10a:0,0x110:1500,0x111:0,0x112:2000,0x113:10}
        self.writes=[]; self.closed=False
    def read_inputs(self,a=0,n=10): return (self.r[a:a+n] if a<0x100 else [2,4,6,2026,5][a-0x100:a-0x100+n])
    def read_holding(self,a,n): return [self.h[a+i] for i in range(n)]
    def write_multiple(self,a,values):
        self.writes.append((16,a,list(values))); self.h.update({a+i:v for i,v in enumerate(values)})
    def write_single(self,a,v):
        self.writes.append((6,a,v)); self.h[a]=v
        if a==1: self.r[1]=v; self.r[6]=0
        elif a==0:
            self.r[7]=v; self.r[6]=0
            if v==0: self.r[4]=0
    def close(self): self.closed=True
