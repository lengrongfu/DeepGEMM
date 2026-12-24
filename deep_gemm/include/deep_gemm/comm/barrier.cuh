#pragma once

#include <cutlass/arch/barrier.h>

#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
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

template <uint32_t kNumRanks>
CUTLASS_DEVICE void check_entry(const layout::Workspace& workspace,
                                const layout::SymBuffer<kNumRanks>& sym_buffer, uint32_t thread_idx) {
    auto* signals = workspace.signals;
    const auto timeout = signals->ft_entry_timeout_cycles;
    const bool active = thread_idx < kNumRanks and thread_idx != sym_buffer.rank_idx and
                        signals->active<kNumRanks>(thread_idx);
    if (__all_sync(0xffffffff, timeout != 0 and signals->ft_entry_fault == 0)) {
        const auto epoch = __shfl_sync(0xffffffff, signals->ft_entry_epoch + 1, 0);
        if (thread_idx == 0)
            signals->ft_entry_epoch = epoch;
        if (active) {
            auto* remote = signals->map(sym_buffer, &signals->ft_peer_epoch[sym_buffer.rank_idx], thread_idx);
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(remote), "r"(epoch) : "memory");
        }
        // An individual notification is only a hint until the sender
        // has released all its entry stores for this replay.
        __syncwarp();
        if (thread_idx == 0)
            ptx::st_rel_sys(&signals->ft_entry_done, epoch);
        const auto start = clock64();
        bool pending = active;
        while (true) {
            if (pending and ptx::ld_acq_sys(&signals->ft_peer_epoch[thread_idx]) == epoch) {
                auto* done = signals->map(sym_buffer, &signals->ft_entry_done, thread_idx);
                if (ptx::ld_acq_sys(done) == epoch)
                    pending = false;
            }
            const auto missing = __ballot_sync(0xffffffff, pending);
            if (missing == 0)
                break;
            if (__any_sync(0xffffffff, clock64() - start >= timeout)) {
                if (thread_idx == 0)
                    ptx::st_rel_sys(&signals->ft_entry_fault, static_cast<uint64_t>(missing));
                break;
            }
        }
    }
}

// All CTAs are intact at entry, before any warp-specialized work starts.
// A fault remains sticky until the host quiesces and resets the workspace.
template <uint32_t kNumRanks, uint32_t kNumSMs, typename sync_scope_t>
CUTLASS_DEVICE bool recoverable_entry_barrier(
        const layout::Workspace& workspace, const layout::SymBuffer<kNumRanks>& sym_buffer,
        uint32_t sm_idx, uint32_t thread_idx, const sync_scope_t& sync_scope) {
    if constexpr (not layout::kMegaMoEFT)
        return true;
    cudaGridDependencySynchronize();
    if constexpr (kNumRanks == 1 or kNumRanks > 8)
        return true;
    if (sm_idx == 0 and thread_idx < 32)
        check_entry(workspace, sym_buffer, thread_idx);
    grid_sync<kNumSMs, 3>(workspace, sm_idx, thread_idx, sync_scope);
    return ptx::ld_acq_sys(&workspace.signals->ft_entry_fault) == 0;
}

// Publish once in the sender's mapped allocation. A partially delivered
// notification can never substitute for completion of the whole phase.
template <bool kClean, uint32_t kNumRanks>
CUTLASS_DEVICE void publish_and_wait(const layout::Workspace& workspace,
                                    const layout::SymBuffer<kNumRanks>& sym_buffer,
                                    uint32_t lane, uint64_t timeout) {
    auto* signals = workspace.signals;
    const auto epoch = signals->ft_entry_epoch;
    auto* done = kClean ? &signals->ft_clean_done : &signals->ft_dispatch_done;
    const bool active = lane < kNumRanks and signals->active<kNumRanks>(lane);
    if constexpr (kClean) {
        // Poll local notifications before reading the peer over NVLink.
        if (active) {
            auto* remote = signals->map(sym_buffer, &signals->ft_clean_epoch[sym_buffer.rank_idx], lane);
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(remote), "r"(epoch) : "memory");
        }
        __syncwarp();
    }
    if (lane == 0)
        ptx::st_rel_sys(done, epoch);
    const auto start = clock64();
    bool pending = active;
    while (true) {
        if (pending) {
            bool notified = true;
            if constexpr (kClean)
                notified = ptx::ld_acq_sys(&signals->ft_clean_epoch[lane]) == epoch and
                           ptx::ld_acq_sys(workspace.get_combine_ready_grid_idx_ptr(lane)) == ptx::get_grid_idx() + 1;
            if (notified and ptx::ld_acq_sys(signals->map(sym_buffer, done, lane)) == epoch)
                pending = false;
        }
        const auto missing = __ballot_sync(0xffffffff, pending);
        if (missing == 0)
            return;
        if (__any_sync(0xffffffff, clock64() - start >= timeout)) {
            if (lane == 0)
                ptx::st_rel_sys(&signals->ft_entry_fault, static_cast<uint64_t>(missing));
            return;
        }
    }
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
        if (thread_idx < kNumRanks and workspace.signals->active<kNumRanks>(thread_idx))
            ptx::red_add_rel_sys(workspace.signals->map(sym_buffer, signal_ptr, thread_idx), signal_sign ? -1 : 1);
        sync_scope();

        // Update status and wait arrival
        if (thread_idx == 0) {
            ptx::red_add(counter_ptr, 1);
            const int target = signal_sign ? 0 : static_cast<int>(workspace.signals->active_count<kNumRanks>());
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
CUTLASS_DEVICE void finish_dispatch(const layout::Workspace& workspace,
                                    const layout::SymBuffer<kNumRanks>& sym_buffer,
                                    uint32_t sm_idx, uint32_t thread_idx,
                                    const sync_scope_t& sync_scope) {
    const auto timeout = layout::kMegaMoEFT ? workspace.signals->ft_entry_timeout_cycles : 0;
    if (timeout == 0) {
        nvlink_barrier<kNumRanks, kNumSMs, kNumThreads, kGridSyncIndex, kTag>(
            workspace, sym_buffer, sm_idx, thread_idx, sync_scope, true, false);
        return;
    }
    grid_sync<kNumSMs, kGridSyncIndex>(workspace, sm_idx, thread_idx, sync_scope);
    if (sm_idx == 0 and thread_idx < 32) {
        publish_and_wait<true>(workspace, sym_buffer, thread_idx, timeout);
        // The epilogue may reduce ready inputs, but must not store before this decision.
        __syncwarp();
        if (thread_idx == 0)
            ptx::st_rel(&workspace.signals->ft_clean_checked, workspace.signals->ft_entry_epoch);
    }
}

CUTLASS_DEVICE bool wait_clean_decision(const layout::MegaMoESignals* signals) {
    const auto epoch = signals->ft_entry_epoch;
    while (ptx::ld_acq_gpu(&signals->ft_clean_checked) != epoch) {}
    return __all_sync(0xffffffff, ptx::ld_acq_gpu(&signals->ft_entry_fault) == 0);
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
