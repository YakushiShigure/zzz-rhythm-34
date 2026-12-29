"""管理本插件按下的空格。暂停、停止、超时和正常松开可以并发。"""
from threading import RLock, Timer


class SpaceKey:
    def __init__(self):
        self._lock = RLock()
        self._owner = None
        self._alarm = None
        self._serial = 0

    @property
    def down(self):
        with self._lock:
            return self._owner is not None

    def press(self, controller, allowed, *, limit=None):
        with self._lock:
            if self._owner is not None or not allowed():
                return False
            self._serial += 1
            self._owner = controller
            try:
                controller.btn_press("space")
                if limit is not None:
                    self._alarm = Timer(limit, self.release, args=(self._serial,))
                    self._alarm.daemon = True
                    self._alarm.start()
            except BaseException:
                self.release()
                raise
            return True

    def release(self, serial=None):
        with self._lock:
            if self._owner is None or (serial is not None and serial != self._serial):
                return False
            self._owner.btn_release("space")
            self._owner = None
            if self._alarm is not None:
                self._alarm.cancel()
                self._alarm = None
            return True
