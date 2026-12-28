"""Read-only samples of 16 accelerator clocks, power and junction temperatures."""
import csv
from datetime import datetime
from pathlib import Path
import sys
import time
from lease import check

sensors = sorted(p for p in Path('/sys/class/drm').glob('card*/device/hwmon/hwmon*')
                 if (p/'name').read_text().strip() == 'hycu')
assert len(sensors) == 16
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['time','pci','core_MHz','mem_MHz','junction_C','mem_C','power_W','cap_W'])
for step in range(int(sys.argv[1])):
    if step:
        time.sleep(5)
    check()
    ts = datetime.now().isoformat(timespec='seconds')
    for p in sensors:
        def read(name, units=1000000):
            return int((p/name).read_text()) / units
        writer.writerow([ts, (p/'device').resolve().name, read('freq1_input'), read('freq2_input'),
                         read('temp2_input', 1000), read('temp3_input', 1000),
                         read('power1_average'), read('power1_cap')])
    sys.stdout.flush()

