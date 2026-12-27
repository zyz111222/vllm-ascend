# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepEP #66 supports a single MTE runtime per process.

Extend the package's mixed_ll owner to two routing shapes of one precision.
Keep this module lazy so 32/36-core workers never import DeepEP.
"""

from typing import Any

from deep_ep_experimental.megamoe.api import _MegaRuntime  # type: ignore[import-not-found]
from deep_ep_experimental.megamoe.mixed_ll import MixedLL, _View  # type: ignore[import-not-found]
from deep_ep_experimental.megamoe.validation import collective_check  # type: ignore[import-not-found]


class DSparkBuffers(MixedLL):
    """One work stream, disjoint symmetric windows and independent LL epochs."""

    def __init__(self, group, shapes, *, timeout=120, **options):
        collective_check(group, "target/draft shapes", None, (shapes, options))
        self.options = options
        self.buffers = {shape: _View(group, *shape, timeout=timeout, **options) for shape in shapes}
        self._layers = tuple(self.buffers.values())
        target, draft = self._layers
        self._lock = target._lock
        # The MTE plans execute serially on the owner's work stream. Reuse
        # transient scratch only; never alias LL state, inputs or SHMEM.
        if not target.uses_ll and not draft.uses_ll:
            main_ws, draft_ws = target._shared_workspace, draft._shared_workspace
            if main_ws is not None and draft_ws is not None and main_ws.numel() >= draft_ws.numel():
                draft._shared_workspace = main_ws
                del draft_ws
        sizes = tuple(view._mte_symm_bytes for view in self._layers)
        total = sum(sizes)
        valid = len(sizes) == 2 and all(n > 0 and n % (2 << 20) == 0 for n in sizes) and total <= 1 << 30
        error = None if valid else f"Invalid DeepEP target and DSpark symmetric memory sizes {sizes}"
        collective_check(group, "target/draft partition", error, sizes)

        self._runtime = _MegaRuntime(group, total, timeout)
        offset = 0
        bound: list[Any] = []
        try:
            for view, length in zip(self._layers, sizes):
                view._runtime = self._runtime
                view._lock = self._lock
                view._ll_heap_offset = offset
                if view.uses_ll:
                    view._bind_window(other=bound[0]._registered if bound else None)
                    bound.append(view)
                offset += length
        except BaseException:
            for view in reversed(bound):
                view._unbind_window(unused=True)
            self._runtime.close()
            raise
