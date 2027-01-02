# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A5 packed source-order replay with holes and changing valid counts."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hisparse_source_order import stage_source_pairs


@pytest.mark.parametrize("block", [64, 128])
def test_source_order_replay(block):
    if not is_950():
        pytest.skip("Requires the Ascend 950 mixed-quant MLA layout")
    gen = torch.Generator().manual_seed(124)
    cache = torch.randint(0, 256, (16, block, 1, 320), generator=gen, dtype=torch.uint8)
    table = torch.stack([torch.randperm(8, generator=gen, dtype=torch.int32) + 1 for _ in range(3)])
    requests = torch.tensor([2, 0, 1], dtype=torch.int32)
    logical = torch.full((3, 512), -1, dtype=torch.int32)
    raw = torch.full_like(logical, -1)
    physical = torch.full_like(logical, -1)
    lengths = torch.zeros((3, 1), dtype=torch.int32)
    host = (cache, physical, lengths, table, requests, logical, raw)
    inputs = tuple(t.npu() for t in host)
    stage_source_pairs(*inputs)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        staged = stage_source_pairs(*inputs)
    for sizes in ((512, 495, 0), (15, 16, 17), (0, 511, 512)):
        expected = torch.zeros((3, 512, 320), dtype=torch.uint8)
        logical.fill_(-1)
        raw.fill_(-1)
        physical.fill_(-1)
        for row, n in enumerate(sizes):
            lengths[row, 0] = n
            cols = torch.randperm(512, generator=gen)[:n].sort().values
            ids = torch.randperm(8 * block, generator=gen, dtype=torch.int32)[:n]
            slots = torch.randperm(16 * block, generator=gen, dtype=torch.int32)[:n]
            if n >= 32:
                ids[17] = ids[16]
                slots[17] = slots[16]
            logical[row, cols] = ids
            raw[row, cols] = slots
            physical[row, :n] = slots
            source = table[requests[row], ids.long() // block] * block + ids % block
            order = list(range(n))
            for base in range(0, n - 15, 16):
                pairs = range(base, base + 16, 2)
                if any(source[j] == source[j + 1] for j in pairs):
                    continue
                for j in pairs:
                    if source[j] > source[j + 1]:
                        order[j], order[j + 1] = j + 1, j
            expected[row, :n] = cache.view(-1, 320)[slots[order].long()]
        for device, cpu in zip(inputs, host):
            device.copy_(cpu)
        graph.replay()
        assert torch.equal(staged.cpu().view_as(expected), expected)
