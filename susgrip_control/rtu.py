"""Independent Modbus RTU transport; no dependency on legacy SusGripLib."""
import struct
import threading
import time

class ProtocolError(RuntimeError): pass

def crc16(data):
    crc=0xffff
    for b in data:
        crc ^= b
        for _ in range(8):
            crc=(crc>>1)^0xa001 if crc&1 else crc>>1
    return crc

def frame(data): return data+struct.pack('<H',crc16(data))

class RTU:
    def __init__(self, port, slave=2, baud=115200, timeout=.7, serial_factory=None):
        if not 1<=slave<=247: raise ValueError('Invalid slave')
        if serial_factory is None:
            import serial
            serial_factory=serial.Serial
        self.serial=serial_factory(port=port,baudrate=baud,bytesize=8,parity='N',stopbits=1,timeout=timeout,write_timeout=timeout)
        self.slave=slave; self.lock=threading.Lock(); self.gap=max(.002,38.5/baud); self.last=0
    def _read(self,n):
        data=self.serial.read(n)
        if len(data)!=n: raise ProtocolError(f'Short response: {data.hex()} ({len(data)}/{n})')
        return data
    def _exchange(self,fc,body,read_bytes=None):
        with self.lock:
            time.sleep(max(0,self.gap-(time.monotonic()-self.last)))
            try:
                self.serial.reset_input_buffer()
                req=frame(bytes([self.slave,fc])+body)
                if self.serial.write(req)!=len(req): raise ProtocolError('Short write')
                self.serial.flush()
                h=self._read(2)
                if h[0]!=self.slave: raise ProtocolError('Wrong slave')
                if h[1]==(fc|128): rest=self._read(3)
                elif h[1]!=fc: raise ProtocolError('Wrong function')
                elif read_bytes is not None:
                    count=self._read(1)
                    if count[0]!=read_bytes: raise ProtocolError('Wrong byte count')
                    rest=count+self._read(read_bytes+2)
                else: rest=self._read(6)
                reply=h+rest
                if frame(reply[:-2])!=reply: raise ProtocolError('CRC mismatch')
                if h[1]&128: raise ProtocolError(f'Modbus exception {rest[0]}')
                return reply[2:-2]
            finally: self.last=time.monotonic()
    def _registers(self,fc,address,count):
        # SG.2.1: maximum received/transmitted frame 30 bytes.
        if not 1<=count<=12 or not 0<=address<=65536-count: raise ValueError('Read range')
        p=self._exchange(fc,struct.pack('>HH',address,count),count*2)
        return list(struct.unpack('>'+('H'*count),p[1:]))
    def read_inputs(self,address=0,count=10):
        return self._registers(4,address,count)
    def read_holding(self,address,count):
        return self._registers(3,address,count)
    def write_single(self,address,value):
        body=struct.pack('>HH',address,value)
        if self._exchange(6,body)!=body: raise ProtocolError('Wrong FC06 acknowledgement')
    def write_multiple(self,address,values):
        n=len(values)
        if not 1<=n<=10 or not 0<=address<=65536-n: raise ValueError('Write range')
        head=struct.pack('>HH',address,n)
        p=self._exchange(16,head+bytes([n*2])+struct.pack('>'+('H'*n),*values))
        if p!=head: raise ProtocolError('Wrong write acknowledgement')
    def close(self):
        with self.lock: self.serial.close()
