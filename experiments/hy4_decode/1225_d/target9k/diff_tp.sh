#!/bin/bash
set -eu
for name in "$@"; do
  diff -urN --exclude='__pycache__' --exclude='*.pyc' row16 "$name" > "$name.patch" || test $? -eq 1
  wc -l "$name.patch"
done
