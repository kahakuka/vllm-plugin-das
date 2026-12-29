#!/usr/bin/env bash
set -euo pipefail
hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip pair_rms.hip -o libpair_rms.so
