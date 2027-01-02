# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Source-order staging for A5 MXFP4 HiSparse decode."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _compact_source_rows(
    logical_ptr,
    resolved_ptr,
    source_ptr,
    request_ptr,
    key_ptr,
    LOGICAL_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    TABLE_ROWS: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The resolver's device rows still include holes. Its attention indices
    # have already been compacted, so mirror the same stable permutation.
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    req = tl.load(request_ptr + row).to(tl.int32)
    logical = tl.load(logical_ptr + row * LOGICAL_STRIDE + col).to(tl.int32)
    raw = tl.load(resolved_ptr + row * 512 + col)
    valid = raw >= 0
    inside = (req >= 0) & (req < TABLE_ROWS) & (logical >= 0) & (logical < TABLE_COLS * BLOCK)
    table_index = tl.where(inside, req * TABLE_STRIDE + logical // BLOCK, 0)
    page = tl.load(source_ptr + table_index).to(tl.int32)
    # Resident-only pages with no backing host address cannot be ordered
    # against the source. Keep that tile in logical order.
    key = tl.where(valid & inside & (page > 0), page * BLOCK + logical % BLOCK, -1)
    count = tl.sum(valid.to(tl.int32), 0)
    prefix = tl.cumsum(valid.to(tl.int32), 0)
    dst = tl.where(valid, prefix - 1, count + col - prefix)
    tl.store(key_ptr + row * 512 + dst, key)


@triton.jit
def _stage_tiles(cache_ptr, physical_ptr, length_ptr, key_ptr, out_ptr, MAX_ROWS: tl.constexpr):
    tile = tl.program_id(0)
    lane = tl.arange(0, 16)
    offset = tile * 16 + lane
    partner = tile * 16 + (lane ^ 1)
    count = tl.load(length_ptr + tile // 32)
    addr = tl.load(key_ptr + offset)
    other = tl.load(key_ptr + partner)
    hot = tl.load(physical_ptr + offset)
    # One duplicate, unmapped or padded pair disables sorting for all 16 rows.
    live = (offset % 512 < count) & (hot >= 0) & (hot < MAX_ROWS)
    full = tl.sum((live & (addr >= 0) & (addr != other)).to(tl.int32), 0) == 16
    swap = full & tl.where(lane % 2 == 0, addr > other, addr < other)
    selected = tl.where(swap, tl.load(physical_ptr + partner), hot)
    # The resolved attention addresses already include any page padding.
    src = tl.where(live, selected, 0).to(tl.int64) * 320
    byte = tl.arange(0, 512)
    payload = tl.load(cache_ptr + src[:, None] + byte[None, :], mask=live[:, None] & (byte[None, :] < 320), other=0)
    tl.store(out_ptr + offset[:, None] * 320 + byte[None, :], payload, mask=byte[None, :] < 320)


def stage_source_pairs(cache, physical, lengths, source, requests, logical, resolved):
    """Copy compacted hot rows once per group, preserving the direct-read pair order."""
    batch, width = physical.shape
    block = cache.size(1)
    if width != 512 or block not in (64, 128) or cache.shape[2:] != (1, 320) or cache.dtype != torch.uint8:
        raise ValueError("Expected the packed Flash MXFP4 cache and Top-512")
    if cache.stride(-1) != 1 or cache.stride(1) != 320 or cache.stride(0) % 320:
        raise ValueError("Expected whole packed rows in the attention cache")
    if lengths is None or lengths.numel() != batch or requests.numel() < batch or requests.ndim != 1:
        raise ValueError("Expected a valid count and request ID for each decode token")
    if logical.shape != physical.shape or resolved.shape != physical.shape or source.ndim != 2 or not source.numel():
        raise ValueError("Expected matching resolver rows and a nonempty source table")
    if (
        logical.stride(1) != 1
        or source.stride(1) != 1
        or not all(x.is_contiguous() for x in (physical, resolved, requests, lengths))
    ):
        raise ValueError("Unsupported source or resolver strides")
    if any(t.device != cache.device for t in (physical, logical, resolved, lengths, source, requests)):
        raise ValueError("HiSparse tensors must share a device")
    rows = torch.empty((batch * (512 // block), block, 1, 320), device=cache.device, dtype=torch.uint8)
    if batch:
        keys = torch.empty_like(physical, dtype=torch.int32)
        _compact_source_rows[(batch,)](
            logical,
            resolved,
            source,
            requests,
            keys,
            logical.stride(0),
            source.stride(0),
            source.size(0),
            source.size(1),
            block,
        )
        span = (cache.size(0) - 1) * (cache.stride(0) // 320) + block
        _stage_tiles[(batch * 32,)](cache, physical, lengths, keys, rows, span)
    return rows
