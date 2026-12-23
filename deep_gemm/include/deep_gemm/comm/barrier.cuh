#pragma once

#include <cutlass/arch/barrier.h>

#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>

namespace deep_gemm::comm {

// 300s timeout, at 2 GHz
constexpr int64_t kNumTimeoutCycles = 300ll * 2000000000ll;

// Spin until `pred()` holds; on timeout, `print_timeout()` runs before the assertion
template <typename pred_t, typename print_timeout_t>
CUTLASS_DEVICE void wait_until(const pred_t& pred, const print_timeout_t& print_timeout) {
    const auto start_clock = clock64();
    while (not pred()) {
        if (clock64() - start_clock >= kNumTimeoutCycles) {
#ifndef DG_NO_DEVICE_PRINTF
            print_timeout();
#endif
            DG_DEVICE_ASSERT(false and "Timeout");
        }
    }
}

CUTLASS_DEVICE void cluster_sync_with_relaxed_arrive() {
    // Perform cluster_sync with `barrier.cluster.arrive.relaxed`
    // This is slightly faster than `cute::cluster_sync` but has weaker memory ordering guarantee
    cute::cluster_arrive_relaxed();
    cute::cluster_wait();
}

template <uint32_t kNumSMs, uint32_t kGridSyncIndex = 0, typename sync_scope_t>
CUTLASS_DEVICE void grid_sync(const layout::Workspace& workspace,
                              const uint32_t& sm_idx, const uint32_t& thread_idx,
                              const sync_scope_t& sync_scope) {
    // NOTES: the implementation idea is from `cooperative_groups::this_grid().sync()`
    static constexpr uint32_t kFinishSumTag = 0x80000000u;
    sync_scope();
    if (thread_idx == 0) {
        const auto count_ptr = workspace.get_grid_sync_count_ptr<kGridSyncIndex>();
        const auto old_value = ptx::atomic_add_rel(
            count_ptr, sm_idx == 0 ? (kFinishSumTag - (kNumSMs - 1)) : 1);
        uint32_t new_value;
        wait_until([&]() { return ((new_value = ptx::ld_acq(count_ptr)) ^ old_value) & kFinishSumTag; }, [&]() {
            printf("DeepGEMM grid sync timeout: sm=%u, thread=%u, grid_sync_idx=%u, old=%u, current=%u, expected_tag=%u\n",
                   sm_idx, thread_idx, kGridSyncIndex, old_value, new_value, old_value ^ kFinishSumTag);
        });
    }
    sync_scope();
}

// All CTAs are intact at entry, before any warp-specialized work starts.
// A fault is terminal for this workspace; the caller allocates a new one.
template <uint32_t kNumRanks, uint32_t kNumSMs, typename sync_scope_t>
CUTLASS_DEVICE bool recoverable_entry_barrier(
        const layout::Workspace& workspace, const layout::SymBuffer<kNumRanks>& sym_buffer,
        uint32_t sm_idx, uint32_t thread_idx, const sync_scope_t& sync_scope) {
    if constexpr (kNumRanks == 1 || kNumRanks > 8)
        return true;
    auto* signals = workspace.signals;
    const auto timeout = ptx::ld_acq_sys(&signals->ft_entry_timeout_cycles);
    if (timeout == 0)
        return true;
    grid_sync<kNumSMs, 3>(workspace, sm_idx, thread_idx, sync_scope);
    // Prior launches completed on the same stream, so a sticky fault is
    // visible to every CTA before this launch starts.
    if (ptx::ld_acq_sys(&signals->ft_entry_fault) != 0)
        return false;
    // No CTA may set a fault before every CTA has checked the prior state.
    grid_sync<kNumSMs, 3>(workspace, sm_idx, thread_idx, sync_scope);
    if (sm_idx == 0) {
        if (thread_idx == 0)
            ++signals->ft_entry_epoch;
        sync_scope();
        if (thread_idx < kNumRanks) {
            auto* remote = sym_buffer.map(&signals->ft_peer_epoch[sym_buffer.rank_idx], thread_idx);
            asm volatile("st.release.sys.global.u32 [%0], %1;"
                         :: "l"(remote), "r"(signals->ft_entry_epoch) : "memory");
        }
        sync_scope();
        if (thread_idx == 0) {
            const auto start = clock64();
            while (true) {
                uint64_t missing = 0;
                #pragma unroll
                for (uint32_t rank = 0; rank < kNumRanks; ++rank) {
                    if (ptx::ld_acq_sys(&signals->ft_peer_epoch[rank]) < signals->ft_entry_epoch)
                        missing |= 1ull << rank;
                }
                if (missing == 0)
                    break;
                if (clock64() - start >= timeout) {
                    ptx::st_rel_sys(&signals->ft_entry_fault, missing);
                    break;
                }
            }
        }
        sync_scope();
    }
    grid_sync<kNumSMs, 3>(workspace, sm_idx, thread_idx, sync_scope);
    return ptx::ld_acq_sys(&signals->ft_entry_fault) == 0;
}

template <uint32_t kNumRanks, uint32_t kNumSMs, uint32_t kNumThreads, uint32_t kGridSyncIndex, uint32_t kTag, typename sync_scope_t>
CUTLASS_DEVICE void nvlink_barrier(const layout::Workspace& workspace,
                                   const layout::SymBuffer<kNumRanks>& sym_buffer,
                                   const uint32_t& sm_idx, const uint32_t& thread_idx,
                                   const sync_scope_t& sync_scope,
                                   const bool& sync_prologue = true,
                                   const bool& sync_epilogue = true) {
    DG_STATIC_ASSERT(kNumRanks <= kNumThreads, "Insufficient threads");

    // Grid sync before NVLink signaling
    if (sync_prologue)
        grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);

    // NVLink cross-rank barrier, only SM 0 participates
    if (sm_idx == 0) {
        auto* counter_ptr = workspace.get_nvl_barrier_counter_ptr();
        const auto status = (*counter_ptr) & 3;
        const auto signal_phase = status & 1, signal_sign = status >> 1;
        auto* signal_ptr = workspace.get_nvl_barrier_signal_ptr(signal_phase);

        // Send signals to remote ranks
        if (thread_idx < kNumRanks)
            ptx::red_add_rel_sys(sym_buffer.map(signal_ptr, thread_idx), signal_sign ? -1 : 1);
        sync_scope();

        // Update status and wait arrival
        if (thread_idx == 0) {
            ptx::red_add(counter_ptr, 1);
            const int target = signal_sign ? 0 : static_cast<int>(kNumRanks);
            wait_until([&]() { return ptx::ld_acq_sys(signal_ptr) == target; }, [&]() {
                printf("DeepGEMM NVLink barrier timeout: rank=%d, counter=%d, signal=%d, target=%d, phase=%d, sign=%d, tag=%d\n",
                       sym_buffer.rank_idx, *counter_ptr, ptx::ld_acq_sys(signal_ptr), target, signal_phase, signal_sign, kTag);
            });
        }
    }

    // Grid sync after NVLink completion
    if (sync_epilogue)
        grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);
}


template <uint32_t kNumRanks, uint32_t kNumSMs, uint32_t kNumThreads,
          uint32_t kGridSyncIndex, uint32_t kTag, typename sync_scope_t>
CUTLASS_DEVICE void nvlink_barrier_all_ctas(const layout::Workspace& workspace,
                                           const layout::SymBuffer<kNumRanks>& sym_buffer,
                                           const uint32_t& sm_idx, const uint32_t& thread_idx,
                                           const sync_scope_t& sync_scope) {
    auto* counter_ptr = workspace.get_nvl_barrier_counter_ptr();
    // Every CTA must snapshot the phase before CTA 0 can advance it.
    const auto status = (*counter_ptr) & 3;
    const auto signal_phase = status & 1, signal_sign = status >> 1;
    auto* signal_ptr = workspace.get_nvl_barrier_signal_ptr(signal_phase);
    grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);

    if (sm_idx == 0) {
        if (thread_idx < kNumRanks)
            ptx::red_add_rel_sys(sym_buffer.map(signal_ptr, thread_idx), signal_sign ? -1 : 1);
        sync_scope();
        if (thread_idx == 0)
            ptx::red_add(counter_ptr, 1);
    }
    if (thread_idx == 0) {
        const int target = signal_sign ? 0 : static_cast<int>(kNumRanks);
        wait_until([&]() { return ptx::ld_acq_sys(signal_ptr) == target; }, [&]() {
            printf("DeepGEMM distributed wait timeout: rank=%d sm=%u tag=%u\n",
                   sym_buffer.rank_idx, sm_idx, kTag);
        });
    }
    sync_scope();
}

} // namespace deep_gemm::comm
