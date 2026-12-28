#!/bin/bash
set -eu
python3 -c 'import shutil;shutil.copytree("tp2idx","tp2graph",symlinks=True,ignore=shutil.ignore_patterns("__pycache__"))'
patch -p1 -d tp2graph --no-backup-if-mismatch <../draftgraph.patch
bash diff_tp.sh tp2graph
