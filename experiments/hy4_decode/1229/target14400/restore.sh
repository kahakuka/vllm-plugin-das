#!/bin/bash
# Work on copies of the container packages. Never patch site-packages in place.
set -euo pipefail
cd -- "$(dirname -- "$0")"
name=${1:?expected the variant name}
dest=${2:-$name}
[[ "$name" =~ ^[a-z][a-z0-9_]+$ && -f "${name}_full.patch" ]]
mkdir -- "$dest"
python3 - "$dest" <<'PY'
import shutil,sys,sysconfig
from pathlib import Path
for package in ['vllm','hcu_vllm_das','hcu_adapter']:
    shutil.copytree(Path(sysconfig.get_path('purelib'))/package,Path(sys.argv[1])/package,
                    symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
PY
patch --batch --fuzz=0 -s -p1 -d "$dest" < "${name}_full.patch"
