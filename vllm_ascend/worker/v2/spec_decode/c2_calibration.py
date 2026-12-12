# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_dp_group, get_tp_group
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import model_runner as vllm_model_runner
from vllm.v1.worker.utils import get_uniform_decode_token_count

from vllm_ascend.core.kv_cache_compat import get_group_layout, get_kv_cache_group_block_counts
from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def get_c2_calibration_capacity(kv_cache_config: KVCacheConfig | None) -> int | None:
    """Return the usable ring pages per group, limited by the smallest circular pool."""
    if kv_cache_config is None:
        return None
    circular_groups = [
        i
        for i, group in enumerate(kv_cache_config.kv_cache_groups)
        if is_circular_kv_cache_spec(get_group_layout(group))
    ]
    if not circular_groups:
        return None
    pool_sizes = get_kv_cache_group_block_counts(kv_cache_config)
    return min(pool_sizes[i] for i in circular_groups) - 1  # Reserve page 0.


def _replica_sizes(runner: NPUModelRunner) -> tuple[int, int]:
    tp_size = getattr(getattr(runner, "parallel_config", None), "tensor_parallel_size", 1)
    dp_size = getattr(runner, "dp_size", 1)
    return tp_size, dp_size


def _min_across_replicas(runner: NPUModelRunner, value: int) -> int:
    """Keep sample selection and fallback in step across model replicas."""
    tp_size, dp_size = _replica_sizes(runner)
    if dp_size == 1 and tp_size == 1:
        return value
    agreed = torch.tensor(value, dtype=torch.int64, device="cpu")
    if tp_size > 1:
        torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group)
    if dp_size > 1:
        torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MIN, group=get_dp_group().cpu_group)
    return int(agreed.item())


def should_fallback_at_c2_startup(runner: NPUModelRunner) -> bool:
    """Agree whether every rank can reach the C2 profiling hook before capture."""
    if get_c2_calibration_capacity(runner.kv_cache_config) is None:
        return False
    graph_manager = runner.cudagraph_manager
    ready = (
        runner.adaptive_verification is not None
        and graph_manager is not None
        and graph_manager.needs_capture()
        and runner.req_states.num_reqs == 0
    )
    return not _min_across_replicas(runner, int(ready))


@contextmanager
def startup_c2_capture(runner: NPUModelRunner, *, profile_only: bool) -> Iterator[None]:
    """Scope C2 startup calibration and agree on fallback before graph capture."""
    is_startup_capture = not profile_only and not getattr(runner, "_c2_startup_calibration_done", False)
    previous = getattr(runner, "_startup_capture", False)
    runner._startup_capture = is_startup_capture
    try:
        # Use the shared configuration because the upstream callback can be
        # skipped locally when the adaptive manager or capture plan is absent.
        if (
            is_startup_capture
            and getattr(runner.speculative_config, "enable_adaptive_verification", False)
            and should_fallback_at_c2_startup(runner)
        ):
            logger.warning("C2 startup calibration is unavailable on a rank. Using fixed draft verification.")
            runner._disable_adaptive_verification()
        yield
        if is_startup_capture:
            runner._c2_startup_calibration_done = True
    finally:
        runner._startup_capture = previous


def can_run_c2_calibration(runner: NPUModelRunner) -> bool:
    """Ensure every replica is idle before entering startup C2 calibration."""
    return bool(_min_across_replicas(runner, int(runner.req_states.num_reqs == 0)))


def _merge_batch_plans(
    plans: list[dict[tuple[tuple[str, int], ...], int]],
) -> dict[tuple[tuple[str, int], ...], int]:
    if not plans:
        return {}
    common_keys = sorted(
        set.intersection(*(set(plan) for plan in plans)),
        key=lambda items: (dict(items).get("num_tokens", 0), items),
    )
    return {key: min(plan[key] for plan in plans) for key in common_keys}


def _align_calibration_batches(
    runner: NPUModelRunner,
    batches: list[dict[str, int]],
) -> list[dict[str, int]]:
    """Align the ordered calibration plan across TP and DP replicas before per-sample collectives."""
    tp_size, dp_size = _replica_sizes(runner)
    if dp_size == 1 and tp_size == 1:
        return batches
    plan: dict[tuple[tuple[str, int], ...], int] = {}
    for batch in batches:
        key = tuple(sorted((k, int(v)) for k, v in batch.items()))
        plan[key] = plan.get(key, 0) + 1
    if tp_size > 1:
        gathered: list[Any] = [None] * tp_size
        torch.distributed.all_gather_object(gathered, plan, group=get_tp_group().cpu_group)
        plan = _merge_batch_plans([p for p in gathered if p is not None])
    if dp_size > 1:
        gathered = [None] * dp_size
        torch.distributed.all_gather_object(gathered, plan, group=get_dp_group().cpu_group)
        plan = _merge_batch_plans([p for p in gathered if p is not None])
    return [dict(key) for key, repeats in plan.items() for _ in range(repeats)]


def _calibration_request_count(runner: NPUModelRunner, num_tokens: int) -> int:
    """Mirror vLLM's non-uniform dummy scheduling and count active graph rows."""
    assert runner.cudagraph_manager is not None
    assert runner.speculator is not None and runner.speculative_config is not None
    draft_slots = runner.speculative_config.max_num_new_slots_for_drafting
    legacy = vllm_version_is("0.34.0")
    tokens_per_req = runner.speculator.num_query_per_req + (0 if legacy else draft_slots)
    num_reqs = min(num_tokens, runner.max_num_reqs, runner.max_num_tokens // tokens_per_req)
    num_tokens = min(num_tokens, runner.max_num_tokens - num_reqs * draft_slots)
    if not legacy:
        num_tokens = min(num_tokens, num_reqs * runner.max_model_len)

    max_query_len = cdiv(num_tokens, num_reqs)
    uniform = get_uniform_decode_token_count(num_reqs, num_tokens, max_query_len, decode_graph_eligible=True)
    with runner._dp_metadata_coordination():
        desc, sync = vllm_model_runner.dispatch_cg_and_sync_dp(
            runner.cudagraph_manager,
            num_reqs,
            num_tokens,
            uniform,
            runner.dp_size,
            runner.dp_rank,
            max_query_len=max_query_len,
            parallel_config=runner.parallel_config,
            allow_ubatching=runner.ubatch_runner is not None,
            uniform_decode=uniform == runner.decode_query_len,
        )
    num_reqs = desc.num_reqs or num_reqs
    if not legacy:
        num_reqs = min(max(num_reqs, cdiv(desc.num_tokens, runner.max_model_len)), runner.max_num_reqs)
        if sync is not None:
            uniform = sync.uniform_token_count
        elif desc.cg_mode == CUDAGraphMode.PIECEWISE:
            uniform = None
        if uniform is not None:
            num_reqs = min(num_reqs, desc.num_tokens // uniform)
    return num_reqs


def profile_c2_adaptive_verification(runner: NPUModelRunner, max_ring_reqs: int) -> bool:
    """Seed the cost curves from samples that fit, returning whether calibration succeeded."""
    adaptive = runner.adaptive_verification
    assert adaptive is not None and runner.cudagraph_manager is not None
    max_ring_reqs = _min_across_replicas(runner, max_ring_reqs)
    local_batches = list(adaptive.batches_to_profile(runner.cudagraph_manager.captured_token_counts()))
    batches = _align_calibration_batches(runner, local_batches)
    # vLLM repeats each shape for timing. Dispatch each shape just once
    # before running any forwards, with the same DP policy as the dummy run.
    suitable: set[int] = set()
    if max_ring_reqs > 0:
        for num_tokens in dict.fromkeys(batch["num_tokens"] for batch in batches):
            num_reqs = _calibration_request_count(runner, num_tokens)
            if _min_across_replicas(runner, int(num_reqs <= max_ring_reqs)):
                suitable.add(num_tokens)
    with runner.step_timing.collect() as timings:
        for batch in batches:
            if batch["num_tokens"] in suitable:
                runner._dummy_run(**batch, skip_eplb=True)

    # Without a FULL replay timing, upstream cannot build the draft curve.
    if _min_across_replicas(runner, int(any(sample.full_cudagraph for sample in timings))):
        adaptive.set_initial_cost_curves(timings)
        return True
    logger.warning(
        "C2 adaptive verification collected no full-graph calibration samples with %d usable ring pages. "
        "Falling back to fixed draft verification.",
        max_ring_reqs,
    )
    return False


def _write_dummy_ring_tables(
    input_batch: AscendInputBatch,
    block_tables: tuple[torch.Tensor, ...],
    kv_cache_config: KVCacheConfig,
) -> None:
    calibrating = getattr(input_batch, "c2_calibration", False)
    pool_sizes = get_kv_cache_group_block_counts(kv_cache_config) if calibrating else None
    for group_idx, (group, table) in enumerate(zip(kv_cache_config.kv_cache_groups, block_tables)):
        if not is_circular_kv_cache_spec(get_group_layout(group)):
            continue
        table.zero_()
        if pool_sizes is None or input_batch.num_reqs == 0:
            continue
        if input_batch.num_reqs >= pool_sizes[group_idx]:
            raise ValueError("Insufficient distinct C2 ring pages for startup calibration")
        pages = torch.arange(1, input_batch.num_reqs + 1, dtype=table.dtype, device=table.device)
        table[: input_batch.num_reqs, 0].copy_(pages)


def prepare_dummy_c2_ring_tables(
    input_batch: AscendInputBatch,
    block_tables: tuple[torch.Tensor, ...],
    kv_cache_config: KVCacheConfig | None,
) -> None:
    """Isolate circular C2 ring tables on dummy runs and assign startup calibration scratch pages."""
    num_actual_reqs = input_batch.num_reqs
    calibrating = getattr(input_batch, "c2_calibration", False)
    computed = getattr(input_batch, "num_computed_tokens_np", None)
    if calibrating and computed is not None:
        input_batch.seq_lens_np[:num_actual_reqs] = (
            computed[:num_actual_reqs] + input_batch.num_scheduled_tokens[:num_actual_reqs]
        )
    if getattr(input_batch, "valid_dummy_state_slots", None) is not False or kv_cache_config is None:
        return
    # Ordinary idle DP steps (context_len=0) already got zeroed tables
    # from get_dummy_block_tables() without running set_dummy_context().
    # Only re-prepare circular ring tables when synthetic KV history was
    # staged or startup calibration explicitly claims scratch pages.
    staged_dummy_context = True if computed is None else bool(np.any(computed[:num_actual_reqs] > 0))
    if staged_dummy_context or calibrating:
        _write_dummy_ring_tables(input_batch, block_tables, kv_cache_config)
