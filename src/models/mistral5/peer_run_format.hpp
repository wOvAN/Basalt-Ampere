// src/models/mistral5/peer_run_format.hpp - which packs the host peer run (PromptPath::open_peer_run) can serve: its
// experts_peer -> expert_products reads every MoE layer's blobs as MXFP4, so a pack with any other MoE layer format
// (native/IQ or mixed) must leave the run off and have its experts copied in to the main card instead; reading such
// a blob as MXFP4 produces non-finite expert products.
#pragma once

#include <cstddef>

namespace basalt::models::mistral5 {

// The pack's MXFP4 expert blob type (the same value as prompt.cpp's kTypeMxfp4). The predicate is a template so it
// reads any layer list with gu_type/d_type fields (pack.hpp's ExpertLayer) without pulling the pack's CUDA includes
// into CPU tests; only the MoE layers (the first n_moe entries, the MTP block's last one excluded) take part.
template <typename Layers>
inline bool host_peer_run_supported(const Layers& layers, size_t n_moe) {
    constexpr int kTypeMxfp4 = 39;
    for (size_t l = 0; l < n_moe; ++l) {
        if (layers[l].gu_type != kTypeMxfp4 || layers[l].d_type != kTypeMxfp4) return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
