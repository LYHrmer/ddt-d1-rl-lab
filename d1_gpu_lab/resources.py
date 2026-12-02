"""Whole-board NVML memory sampling, including the display and other processes."""
import threading
import time

import pynvml


BOARD_LIMIT = 6_500_000_000


class DevicePeak:
    def __init__(self, device=0, interval_s=.005):
        self.device = device
        self.interval = interval_s
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.start_bytes = self.peak = self.samples = 0
        self.error = None

    def sample(self):
        with self.lock:
            used = int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).used)
            self.peak = max(self.peak, used)
            self.samples += 1
            return used

    def _poll(self):
        try:
            while not self.stop.wait(self.interval):
                self.sample()
        except Exception as error:
            self.error = error

    def __enter__(self):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.device)
        self.total = int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).total)
        self.start_bytes = self.sample()
        self.begin = time.monotonic()
        self.thread = threading.Thread(target=self._poll, name="board-memory", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        try:
            self.sample()
        finally:
            pynvml.nvmlShutdown()
        if self.error is not None:
            raise RuntimeError("Lost the board memory measurement") from self.error

    def report(self):
        with self.lock:
            return dict(board_start_bytes=self.start_bytes, board_peak_bytes=self.peak,
                        total_bytes=self.total, limit_bytes=BOARD_LIMIT, within_limit=self.peak <= BOARD_LIMIT,
                        samples=self.samples, requested_interval_ms=1000*self.interval)
