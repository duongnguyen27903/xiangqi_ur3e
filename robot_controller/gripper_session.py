"""Independent supervised gripper commissioning. No UR motion or auto recovery."""
from threading import RLock
from susgrip_control import GripperController
from susgrip_control.controller import integer


class GripperSession:
    def __init__(self, stationary, factory=GripperController):
        self.stationary = stationary
        self.factory = factory
        self.lock = RLock()
        self.driver = None
        self.config = None
        self.uncertain = False

    def blocks_arm(self):
        with self.lock:
            return self.uncertain or (self.driver is not None and self.config[0] == 'hardware')

    def connect(self, mode, port, slave, baud):
        with self.lock:
            if self.driver is not None:
                raise RuntimeError('Đã kết nối. Ngắt kết nối trước khi đổi cấu hình.')
            if mode not in ('simulation', 'hardware') or (self.uncertain and mode != 'hardware'):
                raise ValueError('Cần kiểm tra lại tay gắp thật trước khi đổi chế độ.')
            port = str(port).strip()
            slave = integer(slave, 1, 247, 'ID')
            baud = integer(baud, 1, 10000000, 'baud')
            g = self.factory(mode=mode, port=port, slave=slave, baud=baud)
            try:
                g.connect()
                info = g.inspect()
                limits = g.position_limits(info['offset_mm'])
            except Exception:
                g.disconnect()
                raise
            self.driver, self.config = g, (mode, port, slave, baud)
            return self._report(info, limits=limits, outcome='connected_read_only')

    def _require(self):
        if self.driver is None:
            raise RuntimeError('Chưa kết nối tay gắp.')
        return self.driver

    def _report(self, info, limits=None, outcome=None):
        return {**info, 'connection':list(self.config), 'limits_mm':list(limits if limits is not None else self.driver.position_limits(info['offset_mm'])), 'outcome':outcome, 'arm_blocked':self.blocks_arm(), 'grasp_verified':False}

    def inspect(self):
        with self.lock:
            return self._report(self._require().inspect())

    def move(self, target, *, confirmed, speed=None, force=None, publishing=False):
        with self.lock:
            g = self._require()
            hardware = self.config[0] == 'hardware'
            if hardware and (not confirmed or publishing):
                raise RuntimeError('Tắt gửi game và xác nhận vùng kẹp thông thoáng, robot đứng yên.')
            info = g.inspect()
            if not info['verified'] or not info['normal_mode'] or not info['status']['ready']:
                raise RuntimeError('Tay gắp chưa sẵn sàng; kiểm tra trạng thái/lỗi trước khi thử.')
            target = integer(target, *g.position_limits(info['offset_mm']), 'position')
            if hardware:
                if self.uncertain:
                    raise RuntimeError('Lệnh trước chưa xác nhận; kiểm tra trực tiếp và đọc trạng thái trước khi ngắt phiên.')
                self.stationary()
            try:
                if hardware: self.uncertain = True
                g.move_to(target, speed_mm_s=speed, force_percent=force)
                outcome, _ = g.wait_until_done()
                info = g.inspect()
                if not info['status']['ready']:
                    raise RuntimeError('Tay gắp chưa đứng yên hoặc có lỗi sau lệnh.')
                if hardware: self.uncertain = False
                return self._report(info, outcome=outcome)
            except Exception:
                # Never retry or clear a fault. A failed acknowledgement is not proof of no movement.
                raise

    def disconnect(self, confirmed_empty=False):
        with self.lock:
            g = self._require()
            if self.config[0] == 'hardware':
                info = g.inspect()
                if not confirmed_empty or not info['status']['ready']:
                    raise RuntimeError('Chỉ trả quyền điều khiển cánh tay khi đã kiểm tra tay gắp rỗng, đứng yên và không lỗi.')
                self.stationary()
            g.disconnect()
            self.driver, self.config, self.uncertain = None, None, False
            return {'outcome':'disconnected', 'grasp_verified':False, 'arm_blocked':False}

    def close(self):
        # Process exit is not a stop. No register writes.
        with self.lock:
            if self.driver is not None:
                self.driver.disconnect()
                self.driver, self.config = None, None
