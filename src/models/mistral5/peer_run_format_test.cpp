// src/models/mistral5/peer_run_format_test.cpp - the host peer run is MXFP4-only: a pack with any non-MXFP4 MoE layer
// (native/IQ or mixed) must not enable it, while an all-MXFP4 pack (the published Mistral 5 pack) must; layers past
// the MoE ones (the MTP block's last entry) do not take part in the peer run and do not matter.
#include "models/mistral5/peer_run_format.hpp"

#include <cstdio>
#include <vector>

namespace {
using basalt::models::mistral5::host_peer_run_supported;

// The fields the predicate reads (pack.hpp's ExpertLayer); a stand-in keeps this test CUDA-free.
struct Layer {
    int gu_type = 0, d_type = 0;
};

int failures = 0;
void expect(bool got, bool want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: %d, expected %d\n", what, (int) got, (int) want);
        ++failures;
    } else {
        std::printf("PASS: %s\n", what);
    }
}

constexpr int kMxfp4 = 39, kNative = 2, kIq = 7;   // arbitrary non-MXFP4 type ids
}  // namespace

int main() {
    const std::vector<Layer> all_mx4(4, Layer{kMxfp4, kMxfp4});
    expect(host_peer_run_supported(all_mx4, 4), true, "all-MXFP4 pack enables the host peer run");

    std::vector<Layer> mixed = all_mx4;
    mixed[2] = Layer{kNative, kNative};
    expect(host_peer_run_supported(mixed, 4), false, "a native layer among MXFP4 layers refuses the run");

    mixed = all_mx4;
    mixed[0] = Layer{kMxfp4, kIq};   // only the down blobs are native
    expect(host_peer_run_supported(mixed, 4), false, "a native down type refuses the run");

    mixed = all_mx4;
    mixed[3] = Layer{kIq, kIq};
    expect(host_peer_run_supported(mixed, 4), false, "a native last MoE layer refuses the run");

    const std::vector<Layer> all_native(4, Layer{kIq, kIq});
    expect(host_peer_run_supported(all_native, 4), false, "an all-native pack refuses the run");

    std::vector<Layer> with_mtp = all_mx4;
    with_mtp.push_back(Layer{kIq, kIq});   // the MTP block's last entry, past the MoE layers
    expect(host_peer_run_supported(with_mtp, 4), true, "a non-MXFP4 entry past the MoE layers does not matter");

    expect(host_peer_run_supported(all_mx4, 0), true, "no MoE layers enables the run vacuously");

    if (failures) std::printf("mistral5_peer_run_format_test: %d failed\n", failures);
    else std::printf("mistral5_peer_run_format_test: all passed\n");
    return failures ? 1 : 0;
}
