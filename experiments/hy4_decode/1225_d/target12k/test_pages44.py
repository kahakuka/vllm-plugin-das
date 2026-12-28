"""Run with PYTHONPATH=$PWD/pages44. No device work is needed."""
from pathlib import Path
from random import Random
from vllm.v1.core import block_pool

assert Path(block_pool.__file__).resolve().is_relative_to(Path("pages44").resolve())
BlockPool = block_pool.BlockPool


def ids(pages):
    return [b.block_id for b in pages]


for caching in (False, True):
    for preference in (False, True):
        pool = BlockPool(65, caching, 64)
        if preference:
            pool._decode_pages = set()
        rand = Random(1229)
        active = []
        for step in range(1200):
            if active and (step % 3 == 0 or not pool.get_num_free_blocks()):
                rand.shuffle(active)
                n = rand.randint(1, len(active))
                pool.free_blocks(active[:n])
                del active[:n]
            queue = pool.free_block_queue
            before = ids(queue.get_all_free_blocks())
            assert len(before) == len(set(before)) == pool.get_num_free_blocks()
            assert set(before).isdisjoint(ids(active))
            assert sorted(before + ids(active)) == list(range(1, 65))
            n = rand.randint(0, len(before))
            ext, partial = rand.choice([False, True]), rand.choice([False, True])
            dirty = set(pool._decode_pages or ())
            chosen = pool.get_new_blocks(n, external=ext, partial_tail=partial)
            expected = sorted(before, key=dirty.__contains__)[:n] if ext else before[:n]
            assert ids(chosen) == expected
            assert all(b.ref_cnt == 1 for b in chosen)
            assert ids(queue.get_all_free_blocks()) == [i for i in before if i not in expected]
            if preference:
                dirty.update(expected if not ext else expected[-1:] if partial else [])
                assert pool._decode_pages == dirty
            else:
                assert pool._decode_pages is None
            active.extend(chosen)
        pool.free_blocks(active)
        assert pool.get_num_free_blocks() == 64
        print("PASS", caching, preference, step + 1)
# Reproduce APC eviction, callbacks, and a partially written last page.
pool = BlockPool(9, True, 64)
pool._decode_pages = set()
blocks = pool.get_new_blocks(8, external=True, partial_tail=True)
assert pool._decode_pages == {8}
seen = []
for block in blocks:
    key = block_pool.make_block_hash_with_group_id(bytes([block.block_id]), 0)
    pool._insert_block_hash(key, block, 64)
    pool._reuse_watchers[block.block_id] = lambda b: seen.append(b.block_id)
pool.free_blocks(reversed(blocks))
fresh = pool.get_new_blocks(7, external=True)
assert ids(fresh) == seen == list(range(7, 0, -1))
assert len(pool.cached_block_hash_to_block) == 1
assert ids(pool.get_new_blocks(1)) == [8]
assert seen[-1] == 8 and len(pool.cached_block_hash_to_block) == 0
print("PASS reuse notifications and cache evictions")
