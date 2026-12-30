# SPDX-License-Identifier: Apache-2.0
"""Publish exact standard HY4 prefill prefixes outside the PCP producer."""
from hcu_vllm_das.hy4_decode import ACTIVE
import logging

import torch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from ...hy4_d576 import PCPMetadata, enabled


class HYV4D576ModelState(DefaultModelState):
    def add_request(self, req_index, new_req_data):
        rope = self.rope_state
        tokens = new_req_data.prefill_token_ids
        if (not ACTIVE or rope is None or rope.num_dims != 3 or new_req_data.mm_features
                or self.prompt_embeds_state is not None or tokens is None
                or len(tokens) > rope.max_model_len):
            return super().add_request(req_index, new_req_data)

        # HY4 text rows have identical T/H/W indices and zero position delta.
        if not hasattr(self, "_text_positions"):
            self._text_positions = torch.arange(
                rope.max_model_len, dtype=torch.int32, device=rope.device)
            logging.getLogger("vllm").info("HY4 device text positions active")
        rows = self._text_positions[:len(tokens)].expand(3, -1)
        rope.update_prefill_positions(req_index, rows, 0)

    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                     attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0,
                     model_specific_attn_metadata=None):
        metadata = model_specific_attn_metadata
        if (enabled() and not for_capture and input_batch.num_reqs > 0
                and bool(input_batch.is_prefilling_np[:input_batch.num_reqs].all())):
            metadata = PCPMetadata(input_batch, metadata)
        return super().prepare_attn(
            input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
            kv_cache_config, for_capture, ubatch_idx, metadata)
