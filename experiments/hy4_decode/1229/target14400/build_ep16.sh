#!/usr/bin/env bash
set -euo pipefail
hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip ep16.hip -o libep16.so
