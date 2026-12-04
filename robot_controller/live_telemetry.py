"""Read-only monitoring; independent of RTDE Control and work_lock."""
import math
import threading
import time
from datetime import datetime


def default_receiver(ip):
    from rtde_receive import RTDEReceiveInterface
    return RTDEReceiveInterface(ip, 10.0)


class LiveTelemetry:
    def __init__(self, factory=default_receiver):
        self.factory=factory; self.lock=threading.Lock(); self.rr=None; self.ip=None
        self.last_timestamp=None; self.last_change=0.; self.retry_at=0.

    def _close(self):
        rr,self.rr=self.rr,None
        self.ip=None; self.last_timestamp=None
        if rr is not None:
            try: rr.disconnect()
            except Exception: pass

    def close(self):
        with self.lock: self._close()

    def read(self, enabled, ip, contact_mm):
        empty=(None,None,None,None,'Tắt theo dõi')
        if not self.lock.acquire(blocking=False):
            return (*empty[:4],'Đang đọc RTDE')
        try:
            if not enabled:
                self._close(); self.retry_at=0.; return empty
            if self.rr is not None and self.ip!=ip: self._close()
            now=time.monotonic()
            if self.rr is None:
                if now<self.retry_at: return (*empty[:4],'Đang chờ kết nối lại RTDE Receive')
                self.rr=self.factory(ip); self.ip=ip
            rr=self.rr
            if not rr.isConnected(): raise RuntimeError('RTDE Receive disconnected')
            stamp=float(rr.getTimestamp()); pose=list(rr.getActualTCPPose()); v=list(rr.getActualTCPSpeed())
            scale=float(rr.getSpeedScaling())
            if len(pose)!=6 or len(v)!=6 or not all(map(math.isfinite,[stamp,scale,*pose,*v,contact_mm])): raise ValueError('Invalid RTDE sample')
            now=time.monotonic()
            if stamp!=self.last_timestamp:
                self.last_timestamp=stamp; self.last_change=now
            elif now-self.last_change>2.: raise RuntimeError('RTDE sample stale')
            z=pose[2]*1000
            return (round(z,3),round(z-contact_mm,3),round(math.sqrt(sum(x*x for x in v[:3])),4),round(scale*100,1),f'RTDE Receive · {datetime.now().strftime("%H:%M:%S")} · robot mode {rr.getRobotMode()} / safety {rr.getSafetyMode()}')
        except Exception as e:
            self._close(); self.retry_at=time.monotonic()+3.
            return (*empty[:4],f'Không có dữ liệu mới: {e}')
        finally: self.lock.release()
