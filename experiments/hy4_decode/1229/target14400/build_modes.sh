#!/usr/bin/env bash
set -euo pipefail
bash build_ep16.sh
hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip wire_modes.hip -o libwire_modes.so
