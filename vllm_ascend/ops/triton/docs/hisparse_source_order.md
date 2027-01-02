# HiSparse source-order staging

## Description

DeepSeek V4.1 Flash on Ascend 950 DT can opt in through the boolean
`dsv41_stage_source_pairs` in `kv_transfer_config.kv_connector_extra_config`.
The default is false. This targets the mixed-quant MLA implementation that
reads adjacent pairs in ascending physical address order on eligible tiles.
Swapping a row into the hot pool may reverse the order of a pair. This can
change BF16 results even when the selected bytes agree.

The first kernel computes each source row as
`page[request, token // block] * block + token % block`. A prefix sum of
the resolver's valid lanes compacts these keys in attention order. The
second kernel stages each group of 16 hot rows. When all rows are live,
mapped and distinct within each adjacent pair, it writes each pair in
ascending source order. Otherwise it keeps the logical order. Padding
is zero. Follower layers reuse the leader's result.

## Parameters

| Parameter | Direction | Description | Type | Shape |
| --- | --- | --- | --- | --- |
| cache | Input | Hot attention view with whole-row strides | uint8 | pages × block × 1 × 320 |
| physical | Input | Compacted attention addresses | int32 | B × 512 |
| lengths | Input | Valid count in [0, 512] | int32 | B or B × 1 |
| source | Input | Source page table with positive page IDs | int32 | requests × pages per request |
| requests | Input | Request index for each token | int32 | B |
| logical | Input | Original selections with holes | int32 | B × 512 |
| resolved | Input | Resolver rows before compaction, negative for invalid lanes | int32 | B × 512 |
| return value | Output | Contiguous packed KV for MLA | uint8 | (B × 512 / block) × block × 1 × 320 |

## Constraints

Use block sizes 64 or 128 and one decode token per request. Leave disabled
with ordered MLA implementations, batch invariance or speculation. Assume
positive source page IDs for selected rows and signed 32-bit row addresses.
The physical row index includes page padding. A missing source mapping
disables pair sorting for the affected tile. The output uses 160 KiB per
request plus 2 KiB of temporary keys. Inputs and LRU state are read-only.
Compile both kernels before graph capture. The leading dimension of the
launch grid varies with the decode batch. Table and cache strides can
specialize the kernels.

## Origin and Differences

This is an optional adaptation for the A5 packed cache. It consumes native
HiSparse results after the refill event and keeps the original hit and
eviction policy. Prefill and mixed batches follow the existing path.

## Test Cases

Run on a reserved Ascend 950 DT. Require exact byte equality for full and
partial tiles, duplicates, holes, request permutations and graph replay.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_source_order.py
```
