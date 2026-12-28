#!/bin/bash
set -eu
cd "$(dirname "$0")"
test -d ../mapm16_p32
test ! -e row16
cp -a ../mapm16_p32 row16
file=hcu_vllm_das/hy4_d576.py
grep -q 'if q.shape\[0\]<=12 else (128,64,True)' "row16/$file"
sed -i 's/if q.shape\[0\]<=12 else (128,64,True)/if q.shape[0]<=16 else (128,64,True)/' "row16/$file"
diff -u "mapm16_p32/$file" "row16/$file" > row16.patch || test $? = 1
python3 -m py_compile "row16/$file"
