#!/bin/bash
# Apply a selected overlay patch to the tested row16 baseline in a new directory.
set -euo pipefail
cd -- "$(dirname -- "$0")"
name=${1:?supply overlay name}
[[ "$name" =~ ^[a-z][a-z0-9_]+$ && -f "$name.patch" ]]
test -d row16
test ! -e "$name"
patch --dry-run -s -p1 -d row16 < "$name.patch"
cp -a row16/ "$name"
patch -s -p1 -d "$name" < "$name.patch"
