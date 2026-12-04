import unittest, struct
from susgrip_control import GripperController, decode, ProtocolError
from susgrip_control.controller import SimBus
from susgrip_control.rtu import RTU,frame,crc16

class FakeSerial:
    def __init__(self,**kw): self.buf=b''; self.sent=[]; self.corrupt=False; self.exception=False
    def reset_input_buffer(self): self.buf=b''
    def flush(self): pass
    def write(self,data):
        self.sent.append(data); sid,fc=data[:2]; a,n=struct.unpack('>HH',data[2:6]);
        if self.exception: body=bytes([sid,fc|128,2])
        elif fc in (3,4): body=bytes([sid,fc,n*2])+struct.pack('>'+'H'*n,*range(n))
        else: body=data[:6]
        self.buf=frame(body)
        if self.corrupt: self.buf=self.buf[:-1]+bytes([self.buf[-1]^1])
        return len(data)
    def read(self,n): out,self.buf=self.buf[:n],self.buf[n:]; return out
    def close(self): pass

class Tests(unittest.TestCase):
    def setUp(self):
        self.bus=SimBus(); self.g=GripperController('hardware','COM3',transport_factory=lambda *a,**kw:self.bus); self.g.connect()
    def tearDown(self): self.g.disconnect()
    def arm(self): self.g.arm(operator_confirmed=True)
    def test_user_sample(self):
        s=decode([22063,1,0,64894,0,0,241,0,24100,0]); self.assertEqual(s.motor_marms,-642); self.assertEqual(s.object_state,'CLOSING_FULL_FORCE'); self.assertEqual(s.position_mm,1); self.assertEqual(s.voltage_v,24.1)
    def test_open_object(self): self.assertEqual(decode([22063,30,65535,0,0,0,242,0,24000,1]).object_state,'OPENING_FULL_FORCE')
    def test_connect_read_only(self): self.assertEqual(self.bus.writes,[]); self.assertEqual(self.g.version,(2,4,6,2026,5))
    def test_direct_api_no_arm(self):
        self.g.move_to(60); self.assertEqual(self.bus.writes,[(6,1,60)])
        self.assertEqual(self.g.wait_until_done()[0],'reached')
    def test_move_order(self):
        self.g.move_to(60,speed_mm_s=80,force_percent=40,accel_mm_s2=500,deform_mm=7,collision_marms=1500)
        self.assertEqual(self.bus.writes,[(6,2,80),(6,3,500),(6,4,40),(6,5,7),(6,6,1500),(6,1,60)])
    def test_step_and_same_target(self):
        self.g.move_to(50); self.g.move_to(50); self.assertEqual(self.bus.writes,[(6,1,50),(6,1,50)])
    def test_native_position_limits(self):
        self.g.move_to(1); self.g.move_to(130)
        with self.assertRaises(ValueError): self.g.move_to(0)
        self.assertEqual(self.bus.writes,[(6,1,1),(6,1,130)])
    def test_io_mode(self):
        self.bus.h[0x101]=1
        with self.assertRaises(RuntimeError): self.g.move_to(60)
        self.assertEqual(self.bus.writes,[])
    def test_uncaged_units(self):
        self.bus.h[0x111]=65535
        with self.assertRaises(ValueError): self.g.move_to(60,force_percent=10)
        self.assertEqual(self.bus.writes,[])
    def test_offset(self):
        self.bus.h[0x10a]=65535
        self.g.move_to(0); self.assertEqual(self.bus.writes,[(6,1,0)])
    def test_wrong_version(self):
        self.g._verified=False
        with self.assertRaises(RuntimeError): self.g.move_to(60)
    def test_bad_fault(self):
        self.arm(); self.bus.r[4]=2
        with self.assertRaises(RuntimeError): self.g.move_to(60)
        self.assertFalse(self.g.armed); self.assertEqual(self.bus.writes,[])
    def test_device_clamping(self):
        original=self.bus.write_single
        self.bus.write_single=lambda a,v:original(a,min(v,100) if a==2 else v)
        self.g.move_to(60,speed_mm_s=200)
        self.assertEqual(self.g.last_parameters['speed_mm_s'],100)
        self.assertEqual(self.bus.writes[-1],(6,1,60))
    def test_stop(self):
        self.arm(); s=self.g.stop(); self.assertTrue(s.emcy); self.assertFalse(self.g.armed); self.assertEqual(self.bus.writes,[(6,0,65535)])
    def test_force_limit(self):
        with self.assertRaises(ValueError): self.g.move_to(60,force_percent=101)
        self.assertEqual(self.bus.writes,[])
    def test_contact_distinct(self):
        self.g.close(30); self.bus.r[1]=35; self.bus.r[6]=241; self.assertEqual(self.g.wait_until_done()[0],'full_force')
    def test_no_arbitrary_config_limits(self):
        self.bus.h.update({0x110:3000,0x112:0,0x113:50,6:3000})
        self.g.move_to(80); self.assertEqual(self.bus.writes,[(6,1,80)])
    def test_release_emcy_explicit(self):
        self.g.stop(); self.g.release_emcy(); self.assertEqual(self.bus.writes,[(6,0,65535),(6,0,0)])
    def test_moving_retarget(self):
        self.bus.r[5]=1; self.g.move_to(60); self.assertEqual(self.bus.writes,[(6,1,60)])
    def test_all_validation_before_write(self):
        with self.assertRaises(ValueError): self.g.move_to(60,speed_mm_s=50,deform_mm=0)
        self.assertEqual(self.bus.writes,[])
    def test_force_readback_mismatch_no_position(self):
        original=self.bus.write_single
        self.bus.write_single=lambda a,v:original(a,99 if a==4 else v)
        with self.assertRaises(ProtocolError): self.g.move_to(60,force_percent=40)
        self.assertEqual(self.bus.writes,[(6,4,99)])
    def test_unknown_obj(self):
        self.arm(); self.bus.r[6]=3
        with self.assertRaises(ProtocolError): self.g.status()
        self.assertFalse(self.g.armed)
    def test_bus_error(self):
        self.arm(); self.bus.read_inputs=lambda *a: (_ for _ in ()).throw(ProtocolError('timeout'))
        with self.assertRaises(ProtocolError): self.g.status()
        self.assertFalse(self.g.armed)

class WireTests(unittest.TestCase):
    def setUp(self): self.r=RTU('COM3',serial_factory=FakeSerial)
    def tearDown(self): self.r.close()
    def test_crc(self): self.assertEqual(crc16(bytes.fromhex('010400040001')),0x0b70)
    def test_read_write(self):
        self.assertEqual(self.r.read_inputs(0,10),list(range(10))); self.assertEqual(self.r.read_holding(0,7),list(range(7))); self.r.write_multiple(2,[10,60,10,3,1200]); self.r.write_single(1,60)
        self.assertEqual(self.r.serial.sent[-1],frame(bytes.fromhex('02060001003c')))
    def test_crc_failure(self):
        self.r.serial.corrupt=True
        with self.assertRaises(ProtocolError): self.r.read_inputs()
    def test_exception(self):
        self.r.serial.exception=True
        with self.assertRaises(ProtocolError): self.r.read_inputs()
    def test_frame_limit(self):
        with self.assertRaises(ValueError): self.r.read_inputs(0,13)
        with self.assertRaises(ValueError): self.r.write_multiple(0,[0]*11)

if __name__=='__main__': unittest.main()
