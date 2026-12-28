"""Prefer unmodified startup-fill pages when assigning external KV blocks."""
from pathlib import Path
import difflib
import shutil

base = Path("qlm")
dest = Path("pages44")
core = Path("vllm/v1/core")
changes = {}


def edit(file, old, new):
    path = core / file
    source = changes.get(path, (base / path).read_text())
    assert source.count(old) == 1, old
    changes[path] = source.replace(old, new)


edit("sched/scheduler.py", "        # Bind after construction so connectors can access the cache manager.", '''        transfer = vllm_config.kv_transfer_config
        if (self.connector is not None and transfer is not None
                and transfer.kv_connector == "DecodeBenchConnector"
                and transfer.get_from_extra_config("startup_fill", False)):
            self.kv_cache_manager.block_pool._decode_pages = set()
            logger.info_once("HY4 startup-fill page preference active")
        # Bind after construction so connectors can access the cache manager.''')
edit("block_pool.py", "        self.num_gpu_blocks = num_gpu_blocks", '''        self.num_gpu_blocks = num_gpu_blocks
        self._decode_pages: set[int] | None = None''')
edit("block_pool.py", "    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:", '''    def _prefer_startup_pages(self, count: int) -> list[KVCacheBlock]:
        # Startup fill happens once. Prefer pages without decode writes for
        # external KV, leaving the rest at the front for subsequent writes.
        queue = self.free_block_queue
        assert self._decode_pages is not None
        chosen = []
        skipped = []
        while len(chosen) < count and queue.num_free_blocks:
            for block in queue.popleft_n(min(count - len(chosen), queue.num_free_blocks)):
                if block.block_id in self._decode_pages:
                    skipped.append(block)
                else:
                    chosen.append(block)
        if skipped:
            logger.info_once("HY4 deferred decoded pages for external KV")
            needed = count - len(chosen)
            if needed:
                logger.info_once("HY4 startup-fill free page fallback")
            chosen.extend(skipped[:needed])
            queue.prepend_n(skipped[needed:])
        return chosen

    def get_new_blocks(self, num_blocks: int, *, external: bool = False,
                       partial_tail: bool = False) -> list[KVCacheBlock]:''')
edit("block_pool.py", "        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)", '''        if external and self._decode_pages is not None:
            ret = self._prefer_startup_pages(num_blocks)
            if partial_tail and ret:
                self._decode_pages.add(ret[-1].block_id)
        else:
            ret = self.free_block_queue.popleft_n(num_blocks)
            if self._decode_pages is not None:
                self._decode_pages.update(b.block_id for b in ret)''')
edit("single_type_kv_cache_manager.py",
     "        allocated_blocks = self.block_pool.get_new_blocks(num_new_blocks)",
     '''        allocated_blocks = self.block_pool.get_new_blocks(
            num_new_blocks, external=True,
            partial_tail=num_total_computed_tokens % self.block_size != 0,
        )''')
for path, new in changes.items():
    compile(new, str(path), "exec")
shutil.copytree(base, dest, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
with open("pages44.patch", "w") as f:
    for path, new in changes.items():
        assert not (dest / path).is_symlink()
        (dest / path).write_text(new)
        f.writelines(difflib.unified_diff((base / path).read_text().splitlines(True),
                      new.splitlines(True), "a/" + str(path), "b/" + str(path)))
