// src/models/qwen4exp/kernels/dm_tier_wait.cuh - the decode MoE tail's bounded waits for a tier's doorbell, on the
// shared abort word (wait_abort.hpp): a word that has not reached its ring within kDmTierWaitBoundNs sets that word
// and the wait falls through, as does a wait that has run kWaitPollNs once any bounded wait has set it.  The host
// reads the word after a window, discards that one and runs no further one, so a tier whose rows never land costs a
// window and a code instead of leaving the stream and every launch after it wedged.
#pragma once
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include <cstdint>

namespace basalt::kernels {
namespace {

// Which word a code names (its kind).
constexpr unsigned kDmBellPeer = 1, kDmBellCpuPool = 2, kDmBellMix = 3;

__device__ __forceinline__ unsigned long long dm_bell_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Spins until *word reaches want; false when the wait gave up, and then the rows the tier was owed may never arrive,
// so the caller continues with the ones that did.  `bell` names the word, `line` the layer and `ring` the window's
// ring, which is what the code carries; `sleep` is the poll's pace, since a word another card or a host thread writes
// costs a round trip per poll.  The acquire ordering is kept either way; entering the loop is already waiting for
// another card, so the clock and the shared word are read once a wait is long enough to matter and not before.
template <int sleep>
__device__ __forceinline__ bool dm_tier_wait(const volatile uint32_t* word, uint32_t want, unsigned long long* abort,
                                             unsigned bell, int line, uint32_t ring) {
    const unsigned long long t0 = dm_bell_now();
    uint32_t spins = 0;
    bool landed = true;
    while (*word < want) {
        __nanosleep(sleep);
        if ((++spins & 1023u) != 0u) continue;
        if (wait_give_up(abort, dm_bell_now() - t0, kDmTierWaitBoundNs,
                         wait_abort_code_of(kWaitDmTier, bell, (unsigned) line & 0xffffu, ring))) {
            landed = false;
            break;
        }
    }
    __threadfence_system();
    return landed;
}

}  // namespace
}  // namespace basalt::kernels
