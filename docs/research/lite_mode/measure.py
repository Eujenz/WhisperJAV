"""Run a command; print its wall time and the most memory it and its children held at one moment.

    python measure.py PYTHON -m whisperjav.lite film.wav        # PYTHON: the full path of the interpreter
    needs: psutil
"""

import subprocess
import sys
import time

import psutil

started = time.perf_counter()
process = subprocess.Popen(sys.argv[1:])
watched, most = psutil.Process(process.pid), 0
while process.poll() is None:
    try:
        most = max(most, sum(p.memory_info().rss for p in [watched, *watched.children(recursive=True)]))
    except psutil.Error:
        pass
    time.sleep(0.05)
print(f"exit status {process.returncode}, {time.perf_counter() - started:.2f} s, at most {most / 1e6:.0f} MB of memory")
