"""Vary EP16 response and reduction thread counts without changing the sum order."""
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

def build(t):
    n,send,reduce=t
    s=Path('peer25.hip').read_text()
    pre,rest=s.split('__global__ void combine')
    a,b=rest.split('__global__ void reduce')
    a=a.replace('128*j',f'{send}*j').replace('j<6',f'j<{768//send}')
    b=b.replace('blockIdx.x/6, i=blockIdx.x%6*128',f'blockIdx.x/{768//reduce}, i=blockIdx.x%{768//reduce}*{reduce}')
    b=b.replace('combine<<<R*T/2,128',f'combine<<<R*T/2,{send}').replace('reduce<<<rows*6,128',f'reduce<<<rows*{768//reduce},{reduce}')
    Path(f'peer{n}.hip').write_text(pre+'__global__ void combine'+a+'__global__ void reduce'+b)
    Path(f'peer{n}.py').write_text(Path('peer25.py').read_text().replace('libpeer25',f'libpeer{n}'))
    subprocess.run(f'hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer{n}.hip -o libpeer{n}.so'.split(),check=True)

if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(build,[(28,256,128),(29,64,128),(30,128,256),(31,128,64)]))
