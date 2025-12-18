"""
arduino_serial.py

Simple helper to send short commands over serial to an Arduino (or ESP32) device.
This uses pyserial. Install with: pip install pyserial

Usage:
  sender = SerialSender(port='COM3', baud=115200)
  sender.send('ALERT:PERSON')
  sender.close()

For testing without hardware, set port=None and it will print instead of opening serial.
"""

import os
import time
from typing import Optional

try:
    import serial
except Exception:
    serial = None


class SerialSender:
    def __init__(self, port: Optional[str], baud: int = 115200, timeout: float = 1.0):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser = None
        if port is None:
            print("SerialSender running in mock mode (no serial port).")
            return
        if serial is None:
            raise RuntimeError("pyserial not installed. Run: pip install pyserial")
        self._ser = serial.Serial(port, baud, timeout=timeout)
        # Give Arduino time to reset after opening port
        time.sleep(2.0)

    def send(self, message: str):
        data = (message.strip() + "\n").encode('utf-8')
        if self._ser:
            self._ser.write(data)
            print(f"Sent over serial to {self.port}: {message}")
        else:
            print(f"[MOCK SERIAL] {message}")

    def close(self):
        if self._ser and self._ser.is_open:
            self._ser.close()


if __name__ == '__main__':
    s = SerialSender(port=None)
    s.send('ALERT:PERSON')
    s.send('NO_ACTION')
    s.close()
