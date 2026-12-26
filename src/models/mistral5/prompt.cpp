// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/dense_f16.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_iq.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace d16 = basalt::prefill::dense16;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
// Below sm_89 the FP8 tensor cores are missing: each dense MXFP8 matrix is expanded to scaled FP16 rows in a working
// buffer and multiplied on the FP16 tensor cores (prefill/dense_f16.hpp).  The MXFP4 experts run on the int8 tensor cores
// (prefill/moe_mxfp4_i8.hpp, launched through mmq::Context); when one second card computes the prompt's pairs
// (prompt_peer.cpp), both cards use the FP16 fallback GEMM instead (prefill/moe_mxfp8.cu).  kInt8Rows rows of
// the dense MLP's FP32 H are held between the two products.
constexpr bool kPreSm89 = BASALT_CUDA_CC < 89;
constexpr int64_t kInt8Rows = 8192;
constexpr int64_t kGdpRows = 4096;   // bounded FP32/q8_1 rows for the below-sm_89 GDP gate
constexpr int64_t kDenseBytes = 128ll << 20;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kStageRoom = 32 * kMiB;   // beside the staging's own bytes: its zeroed page and the allocation's granule
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

// The prompt products run on one stream. A router's BF16 rows, the experts' latent planes and a
// dense product's input planes are never live together. Keep disjoint sizes for the tier budget.
size_t input_bytes(const Geometry& g, int64_t rows, bool share) {
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    const size_t dense = mx::act_bytes(rows, wide), latent = mx::act_bytes(rows, g.n_latent);
    const size_t bf = (size_t) rows * g.n_embd * sizeof(uint16_t);
    const size_t copy = (size_t) rows * g.n_latent * sizeof(float);   // experts(): the latents as they are
    return share ? std::max({dense, latent, bf, copy}) : dense + latent + bf;
}

int64_t gdp_row_cap(int rows) { return std::min<int64_t>(rows, kGdpRows); }
size_t gdp_norm_bytes(int rows, int64_t cols) { return (size_t) rows * cols * sizeof(float); }
size_t gdp_codes_bytes(int rows, int64_t cols) { return (size_t) rows * (cols / 32) * 36; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    free_all();
    close_peer_run();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (ids_h_) cudaFreeHost(ids_h_);
    cpu_wait();
    if (lat_h_) cudaFreeHost(lat_h_);
    if (cpu_out_) cudaFreeHost(cpu_out_);
    if (ids_d_) cudaFree(ids_d_);
    if (acts_) platform::free_aligned(acts_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches with verified peer access, and the other way: its experts are
    // copied card to card in one hop in place of two through the bounce.
    direct_.assign(peers.size(), 0);
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = core::enable_peer_access_pair(m_.device(), peers[c]->device()) &&
                     core::enable_peer_access_pair(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    // Routed-only reads: every MoE layer on the int8 products, no second card. A layer's choices and latent rows come back
    // to the host, which picks the experts to copy in and those the CPU pool computes.
    const auto& layers = m_.pack().experts;
    const auto mxfp4 = [](const ExpertLayer& e) { return e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4; };
    if (kPreSm89 && m_.tier()->peers().empty() && std::all_of(layers.begin(), layers.begin() + m_.geo().n_moe, mxfp4)) {
        const Geometry& g = m_.geo();
        const size_t R = kRoutedOnlyRows;
        if (cudaHostAlloc((void**) &ids_h_, R * g.n_used * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &lat_h_, R * g.n_latent * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &ids_d_, R * g.n_used * 4) != cudaSuccess ||
            !(acts_ = (uint8_t*) platform::alloc_aligned(R * bk::cpu::kNativeActBytes, 64))) {
            cudaGetLastError();
            err = "cannot allocate the short reads' buffers";
            return false;
        }
        cnt_.assign((size_t) g.n_expert, 0);
        job_of_.assign((size_t) g.n_expert, -1);
        cpu_dst_.assign(R * g.n_used, 0);
        quant_.assign(R, 0);
        jobs_.reserve((size_t) g.n_expert);
        routed_from_ = kRoutedFrom;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    // The MTP layer runs on the window path. Its MXFP4 weights do not require full-layer prompt staging.
    selective_ = !m_.tier()->peer() && std::none_of(layers.begin(), layers.begin() + m_.geo().n_moe, mxfp4);
    return open_bounce(err) && open_peer_run();
}

// The bytes of the buffers alloc_all takes (the staging apart), with or without the below-sm_89 int8 expert buffers.
// The first part is the upstream disjoint budget; the fork's fallback workspaces are additional below sm_89.
uint64_t buffer_bytes_for(const Geometry& g, int64_t context, int rows, bool int8) {
    const int64_t R = rows, P = R * g.n_used;
    uint64_t sum = prompt_work_bytes(g, rows, context, false);
    sum += input_bytes(g, R, false);
    // Keep placement stable by budgeting the optional expert IDs even when the prompt omits them.
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    if (kPreSm89 && int8) {
        const int64_t Q = std::min(R, kInt8Rows) * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
        sum += mmq::q8_bytes(Q, LT) + mmq::q8_bytes(Q, F);
    }
    if (kPreSm89) {
        sum += (uint64_t) (std::min<int64_t>(R, kInt8Rows) * std::max(g.n_ff, g.n_ff_exp)) * 4;   // mlp's H
        sum += 2 * (uint64_t) kDenseBytes;
        const int gdp_rows = (int) gdp_row_cap((int) R);
        sum += gdp_norm_bytes(gdp_rows, g.gdp.out_cols()) + gdp_codes_bytes(gdp_rows, g.gdp.out_cols());
    }
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    return buffer_bytes_for(g, context, rows, true);
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

// With a second card computing (prompt_peer.cpp), the choices' split and its parts beside.
uint64_t PromptPath::work_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const uint64_t peer = pr_.enabled ? 2 * ((uint64_t) rows * g.n_latent * 4 + 2 * (uint64_t) rows * g.n_used * 4) : 0;
    return buffer_bytes_for(g, m_.context(), rows, !pr_.enabled) + peer;
}

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    // When both fit in the loan, put work at the deep end. The first layers have many
    // copies there and we can read them before work starts. On a smaller loan take staging first.
    const size_t bytes = staging_bytes();   // includes a zeroed page past the last blob
    const bool deep = stage_n_ > 0 && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), true);
    bool ok = true;
    if (stage_n_ > 0 && !deep) staging_ = (uint8_t*) bufs_.take(bytes, ok);
    if (ok) ok = work_layout(*w_, g, rows_, m_.context(), bufs_);
    if (ok && deep) staging_ = (uint8_t*) bufs_.take(bytes, ok);
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    // Keep the tier budget. Products run in order, so the router can borrow the routed
    // output. Once the experts have been combined, the latent, indexer and key products
    // can use the update if the normalized latent lives separately in xr. The products
    // writing the update use xa beyond the scan output (attention has finished reading xa).
    const int64_t width = std::max<int64_t>(g.n_embd, (int64_t) g.n_head * g.head_dim);
    const size_t half = (size_t) R * g.n_embd * sizeof(uint16_t);
    // Below sm_89 the FP32 fallback converts through act_ while cuBLAS may write its output into an aliased work
    // buffer.  Keep the conversion planes private; the disjoint budget and savings() already describe this allocation.
    if (!kPreSm89 && ok && w_->latn == w_->xr && 2 * g.gdp.out_cols() <= g.n_embd && mx::act_bytes(R, width) <= half &&
        input_bytes(g, R, true) <= 2 * half) {
        route_act_ = reinterpret_cast<uint16_t*>(w_->routed);
        act_ = reinterpret_cast<uint16_t*>(w_->upd);
        out_act_ = reinterpret_cast<uint16_t*>(w_->xa) + R * g.n_embd;
    } else {
        route_act_ = act_ = out_act_ = (uint16_t*) a(input_bytes(g, R, true));
    }
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    // MXFP8 latent planes share route_act_ with the other prompt products.  The int8 and dense-FP16 workspaces are
    // additional below sm_89; the dense workspaces are also needed when a peer computes the routed pairs.
    if (kPreSm89) {
        if (!pr_.enabled) {
            const int64_t Q = std::min(R, kInt8Rows) * g.n_used, F = g.n_ff_exp;
            xq_int8_ = a(mmq::q8_bytes(Q, LT)), xq_h_ = a(mmq::q8_bytes(Q, F));
            if (!mmq_) mmq_ = std::make_unique<mmq::Context>();
            if (ok) mmq::load(kTypeMxfp4, F, true), mmq::load(kTypeMxfp4, LT, true);
        }
        h_ = (float*) a((size_t) (std::min<int64_t>(R, kInt8Rows) * std::max(g.n_ff, g.n_ff_exp)) * 4);
        dense_x_ = (uint16_t*) a((size_t) kDenseBytes), dense_w_ = (uint16_t*) a((size_t) kDenseBytes);
        gdp_norm_cap_ = (int) gdp_row_cap((int) R);
        const int64_t gdp_cols = g.gdp.out_cols();
        gdp_norm_ = (float*) a(gdp_norm_bytes(gdp_norm_cap_, gdp_cols));
        gdp_codes_ = a(gdp_codes_bytes(gdp_norm_cap_, gdp_cols));
    }
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    blas_ws_ = a(kBlasWorkspace);
    if (pr_.enabled) {
        pr_.mine = (int32_t*) a((size_t) 2 * P * 4);
        pr_.theirs = (int32_t*) a((size_t) 2 * P * 4);
        pr_.part_main = (float*) a((size_t) 2 * R * LT * 4);
    }
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return staging_ ? cudaMemsetAsync(staging_, 0, bytes, copy_) : cudaSuccess;
}

void PromptPath::free_all() {
    // No transfer may outlive the scratch it uses, including the initial clear on an error path.
    if (copy_) cudaStreamSynchronize(copy_);
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    bufs_.base = nullptr;
    bufs_.left = 0;
    if (file_buf_) cudaFreeHost(file_buf_);
    file_buf_ = nullptr;
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    xq_int8_ = xq_h_ = nullptr;
    h_ = nullptr;
    dense_x_ = dense_w_ = nullptr;
    gdp_norm_ = nullptr, gdp_codes_ = nullptr, gdp_norm_cap_ = 0;
    pass_streams_.clear();
    pass_io_.clear();
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    hold_ = false;
}

int PromptPath::pass_limit() const { return selective_ ? 1 : kPassChunks; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : pass_streams_[(size_t) s];
    w_->io = tail ? tail_io_ : pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    if (aged_ && !end(st, err)) return false;   // the open tables may point at slots that hold other experts by now
    const bool routed = routed_from_ > 0 && rows <= kRoutedOnlyRows;   // copies only the experts its rows route to
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    // a fresh read, or one too long for the routed-only read before it, tries the widest buffers and its staging again
    if (!began_ || (routed_only_ && rows > kRoutedOnlyRows)) {
        fit_ = kMaxChunk;
        // a routed-only read copies a layer's experts in just before their products
        stage_layers_ = routed ? 1 : 2;
    }
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    pr_.active = pr_.enabled;
    pr_.calls = 0;
    pr_.pending.clear();
    if (pr_.active) open_peer_staging(slot);
    // a layer's page-locked RAM experts the second card takes: every other one, at most what its staging holds
    const auto x_of = [&](int pinned) { return std::min(pinned / 2, pr_.xcap); };
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0, pin = 0;
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                const bool off = src.dev == nullptr && !(pr_.active && src.peer);
                n += off;
                pin += off && !src.peer && pr_.xcap > 0 && tier->pinned_blob(l, e) != nullptr;
            }
            n -= x_of(pin);
            most = std::max(most, n);
        }
        return selective_ ? std::min(most, iq::kGroup) : most;
    };
    // the room: the buffers, and the staging rings of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    const auto savings = [&] {
        const uint64_t budget = prompt_work_bytes(g, rows_, m_.context(), false) + input_bytes(g, rows_, false);
        const uint64_t used = prompt_work_bytes(g, rows_, m_.context(), true) + input_bytes(g, rows_, true);
        return budget > used ? budget - used : 0;
    };
    int staged_layers = routed ? 0 : (tier->peers().empty() ? 4 : 2);
    int most = most_off();
    bool shrunk = false;
    // The full-width chunks beside the first one of a pass share one expert sweep.  A riding tail has its own stream but is
    // not one of the pass limit's full chunks; routed-only reads run one chunk a pass and need no extra streams.
    int tail_rows = most > 0 && !routed && ride_ > 0 ? (ride_ + kMinChunk - 1) / kMinChunk * kMinChunk : 0;
    const auto whole = [&] {   // the chunks of the read that are not its riding piece, at the buffers' present width
        const int rem = rows % rows_;
        return std::max(1, (rows + rows_ - 1) / rows_ - (tail_rows > 0 && rem > 0 && rem <= ride_ ? 1 : 0));
    };
    uint64_t extra = 0;
    const auto recompute_extra = [&] {
        if (most <= 0 || routed) {
            extra = 0;
            return;
        }
        const int chunks = std::min(pass_limit(), whole());
        extra = ((uint64_t) (chunks - 1) * rows_ + (uint64_t) tail_rows) * pass_row_bytes(g);
    };
    recompute_extra();
    for (int round = 0;; ++round) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        free_b += tier->lent_bytes();
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        // above the tier's floor, with one block (the loan or the free memory beside it) as large as the staging
        const uint64_t staging = (uint64_t) stage_layers_ * (uint64_t) most * slot;
        const uint64_t need = staging_need(own + extra + staging, avail, tier->lent_bytes(), tier->free_floor(),
                                           most > 0 ? staging + kStageRoom : 0);
        if (avail >= need) break;
        // without partial_lend (homes on the card, or non-VMM copies), drop grown ext slots before narrowing the chunk
        if (!shrunk && !tier->partial_lend() && !tier->frozen()) {
            shrunk = true;
            tier->shrink();
            tier->settle();
            most = most_off();
            recompute_extra();
            round = -1;
            continue;
        }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        // Partial lending keeps whatever staging fits; the launch margin and displaced copies stay outside the buffers.
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need, true, savings() + kMargin, staged_layers);
        if (tier->tier_failed()) {
            err = "could not move the expert copies for the prompt";
            return false;
        }
        if (!lent && tail_rows > 0) {   // the riding piece's stream goes first, and the chunks' streams are asked for as a read without
            tail_rows = 0;              // a rider asks: its first pass is the first of the passes the chunks spread over evenly
            const int total = (rows + rows_ - 1) / rows_, passes = (total + pass_limit() - 1) / pass_limit();
            extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (total + passes - 1) / passes) - 1) * rows_ * pass_row_bytes(g) : 0;
            round = -1;
            continue;
        }
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            recompute_extra();
            round = -1;
            continue;
        }
        if (!lent && most > 0 && !selective_ && !routed && stage_layers_ > 1) {   // one staging ring instead of two: half the expert copies
            stage_layers_ = 1;
            staged_layers = 1;
            rows_ = fit_ = want;
            own = work_bytes(rows_) + kMargin;
            recompute_extra();
            basalt::log::info("basalt mistral5", "prompt path: one staging layer (the card is %llu MiB short for two)",
                              (unsigned long long) (short_b >> 20));
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
        recompute_extra();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (!selective_ && !routed && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        // The buffers take their products' shared layout, savings() less than own (the full budget the start's placement keeps):
        // the other chunks' streams fit beside what the buffers take.
        const uint64_t held = tier->free_floor() + own - savings() + (uint64_t) stage_layers_ * (uint64_t) most * slot +
                              (uint64_t) tail_rows * pass_row_bytes(g);
        free_b += tier->lent_bytes();
        pass = room_chunks(free_b, held, (uint64_t) rows_ * pass_row_bytes(g), whole(), kMaxPass);
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    bufs_.base = tier->lent_data();
    // If sharing saves the entire loan, the allocations fit outside it. Protect even its last slot.
    const uint64_t loan = tier->lent_bytes();
    const bool protect = loan && loan <= savings();
    bufs_.left = protect ? 0 : loan;
    stage_n_ = most;
    cudaError_t status = alloc_all();
    // a sort that leaves pairs out (the CPU's) leaves the tail of tok as it was: the quantize pass reads it all
    if (status == cudaSuccess && routed_from_ > 0) status = cudaMemsetAsync(eb_.tok, 0, (size_t) rows_ * g.n_used * 4, st);

    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    if (selective_) {
        if (most && tier->reads_open() &&
            cudaHostAlloc((void**) &file_buf_, 2 * (size_t) most * slot, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            file_buf_ = nullptr;   // mapped file fallback
        }
        began_ = true;
        return true;
    }
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (tail_rows > 0) {   // the short last chunk's streams, sized to it; none when the card has no room for them
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) tail_rows * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else if (cudaGetLastError() != cudaErrorMemoryAllocation) {
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
    }
    if (pass_slots() > 1) {
        const std::string tail = tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    const uint64_t untouched = protect ? loan : bufs_.left;
    int reused = 0, ready = 0;
    ram_.assign((size_t) NL, {});
    off_k_.assign((size_t) NL, std::vector<int32_t>((size_t) NE, -1));
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    std::vector<const void*> pup, pdn;
    std::vector<uint8_t> pmap;
    if (pr_.active) pup.assign((size_t) NL * NE, nullptr), pdn.assign((size_t) NL * NE, nullptr), pmap.assign((size_t) NL * NE, 0);
    pr_.pram.assign((size_t) NL, {});
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0, tail = stage_n_;
        int pin = 0;
        if (pr_.xcap > 0)
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                pin += !src.dev && !src.peer && tier->pinned_blob(l, e) != nullptr;
            }
        const int xl = x_of(pin);
        int seen = 0, taken = 0;
        const bool two_rings = stage_layers_ > 1 && !routed;
        const int occupied = two_rings && l >= 2 ? (int) ram_[(size_t) l - 2].size() : 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            const size_t at = (size_t) l * NE + e;
            if (!dev && !src.peer && taken < xl && tier->pinned_blob(l, e) != nullptr && (seen++ & 1) == 0) {
                // a RAM expert the second card stages over its own link and computes
                const uint8_t* p = pr_.pstaging + ((size_t) (l & 1) * pr_.xcap + taken) * slot;
                pr_.pram[(size_t) l].push_back({taken++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes});
                pmap[at] = 1, pup[at] = p, pdn[at] = p + m_.pack().experts[(size_t) l].layout.down_off;
                continue;
            }
            if (!dev && pr_.active && src.peer) {   // the second card computes it where it lives
                pmap[at] = 1, pup[at] = src.peer, pdn[at] = src.peer + m_.pack().experts[(size_t) l].layout.down_off;
                continue;
            }
            if (!dev && !routed) {
                // Reuse a copy in the untouched loan when it is safe; routed-only reads instead keep their host slots so
                // the CPU can compute the few pairs that stay in RAM.
                dev = tier->lent_copy(l, e, untouched);
                if (dev) ++reused;
            }
            if (!dev) {
                Staged x{0, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->home_card(l, e), x.bk = nb++;
                }
                if (two_rings) {
                    // Layers 0 and 1 start at the front of each staging half. Store displaced copies for layers 2 and 3
                    // at the back, clear of the first layer in that half.
                    const uint8_t* save = nullptr;
                    if (l < staged_layers && x.host && tail > occupied) {
                        const uint8_t* src_ptr = tier->lent_copy(l, e, loan);
                        const uintptr_t src_addr = (uintptr_t) src_ptr, begin = (uintptr_t) staging_;
                        // The initial clear has already consumed any slot overlapping staging.
                        if (src_ptr && (src_addr + x.bytes <= begin || src_addr >= begin + staging_bytes())) save = src_ptr;
                    }
                    x.k = save && l >= 2 ? --tail : k++;
                    uint8_t* to = staging_ + ((size_t) (l & 1) * stage_n_ + x.k) * slot;
                    dev = to;
                    if (save) {
                        if (cudaMemcpyAsync(to, save, x.bytes, cudaMemcpyDeviceToDevice, copy_) != cudaSuccess) {
                            free_all();
                            err = "cannot stage a displaced expert";
                            return false;
                        }
                        x.ready = true;
                        ++ready;
                    }
                } else {
                    // One ring (including routed-only reads) keeps the fork's simple slot map for the CPU and short reads.
                    off_k_[(size_t) l][(size_t) e] = k;
                    x.k = k++;
                    dev = staging_ + ((size_t) (l % stage_layers_) * stage_n_ + x.k) * slot;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + m_.pack().experts[(size_t) l].layout.down_off;
        }
    }
    if (ready) {
        basalt::log::info("basalt mistral5", "prompt path: %d first-pass experts staged on the card", ready);
        if (cudaStreamSynchronize(copy_) != cudaSuccess) {
            free_all();
            err = "cannot finish staging displaced experts";
            return false;
        }
    }
    if (reused)
        basalt::log::info("basalt mistral5", "prompt path: reading %d experts from the unused %llu MiB of the loan", reused,
                          (unsigned long long) (untouched >> 20));
    if (pr_.active && !write_peer_tables(up, dn, pup, pdn, pmap, st)) {
        free_all();
        err = "cannot write the second card's prompt tables";
        return false;
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    routed_only_ = most > 0 && routed;
    if (routed_only_) {
        // its copies go on the session stream, so the staging's clear on copy_ has to be over
        if (staging_ && cudaStreamSynchronize(copy_) != cudaSuccess) {
            routed_only_ = false;
            free_all();
            err = "cannot clear the prompt's staging";
            return false;
        }
        seen_.assign((size_t) stage_n_, 0);
        ++ro_reads_;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = aged_ = false;
    // what routed-only reads copied in and what the CPU computed, for the first reads and every hundredth
    cpu_wait();
    if (routed_only_ && (ro_reads_ <= 5 || ro_reads_ % 100 == 0))
        basalt::log::info("basalt mistral5",
                          "routed-only staging: read %llu, %.1f experts a layer copied in, %.1f computed by the CPU "
                          "(%.1f pairs) on average",
                          (unsigned long long) ro_reads_, ro_layers_ ? (double) ro_copies_ / (double) ro_layers_ : 0.0,
                          ro_layers_ ? (double) ro_cpu_experts_ / (double) ro_layers_ : 0.0,
                          ro_layers_ ? (double) ro_cpu_pairs_ / (double) ro_layers_ : 0.0);
    routed_only_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    end_peer();
    free_all();
    if (used_) {
        basalt::log::info("basalt mistral5", "prompt experts: %lld used, %lld copied, %lld from file",
                          (long long) used_, (long long) transfers_, (long long) file_count_);
        used_ = transfers_ = file_count_ = 0;
    }
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? staging_bytes() : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l, int rows) {
    const int b = l % stage_layers_;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        cudaSetDevice(m_.tier()->peers()[card]->device());
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
        cudaSetDevice(m_.device());
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    for (Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (l == 0 && rows >= kHomeChunk && stage_layers_ > 1 && ram_.size() > 1 && m_.tier()->peers().empty()) {
        cudaStreamWaitEvent(copy_, done_[1], 0);
        for (Staged& x : ram_[1]) {
            if (batch_dst_.size() >= (size_t) stage_n_) break;
            if (x.ready || !x.batch) continue;
            queue(1, x);
            x.ready = true;
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card]) continue;
        if (direct_of(card)) {   // one hop: the second card's memory into the staging, on the main card's copy stream
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    start_peer();
    first_pending_ = staging_ && !selective_ && m_.geo().n_moe > 0 && !routed_only_;
    if (!first_pending_) return;   // routed-only reads copy each layer's experts in experts()
    for (int b = 0; b < stage_layers_; ++b)
        cudaEventRecord(done_[b], st);   // the previous pass has finished reading this staging ring
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

// y [rows][m.rows] = x [rows][m.K] . m^T: the weights and the rows in slices that fit the two working buffers, each with its
// rows' scales behind it.
void PromptPath::dense_f16(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    const int64_t K = m.K, fit = kDenseBytes / (2 * K + 4) / 256 * 256;   // whole tiles
    float *sw = (float*) (dense_w_ + fit * K), *sx = (float*) (dense_x_ + fit * K);
    for (int64_t n0 = 0; n0 < m.rows; n0 += fit) {
        const int64_t n = std::min(fit, m.rows - n0);
        d16::scale_weights(m.w + (size_t) n0 * (K / 128) * 132, n, K, dense_w_, sw, st);
        for (int r = 0; r < rows; r += (int) fit) {
            const int part = (int) std::min<int64_t>(fit, rows - r);
            d16::scale_rows(x + (size_t) r * K, part, K, dense_x_, sx, st);
            d16::product(dense_w_, sw, n, K, dense_x_, sx, part, y + (size_t) r * m.rows + n0, m.rows, st);
        }
    }
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (kPreSm89) {
        if (!x) throw std::runtime_error("mistral5 prompt: FP32 rows are required below sm_89");
        return dense_f16(m, x, rows, y, st);
    }
    void* planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    if (kPreSm89) {   // H in FP32, with both dense products on the FP16 fallback
        if (!x) throw std::runtime_error("mistral5 prompt: FP32 MLP input is required below sm_89");
        for (int r = 0; r < rows; r += (int) kInt8Rows) {
            const int part = (int) std::min<int64_t>(kInt8Rows, rows - r);
            dense_f16(up, x + (size_t) r * up.K, part, h_, st);
            relu2(h_, h_, (int64_t) part * up.rows, m_.geo().clamp, st);
            dense_f16(down, h_, part, y + (size_t) r * down.rows, st);
        }
        return;
    }
    if (x) mx::quantize_tokens(x, rows, up.K, up.K, out_act_, st);
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        issue(0, rows);
        first_pending_ = false;
    }
    bk::f32_to_bf16_bulk(x, route_act_, n, st);
    gemm_xb(lat_down, g.n_latent, E, route_act_, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, route_act_, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, route_act_, n, st);
    gemm_xb(router, g.n_expert, E, route_act_, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
    pr_.lat_src = lat;
    pr_.rw_src = rw;
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::int8_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    for (int r = 0; r < rows; r += (int) kInt8Rows) {
        const int n = (int) std::min<int64_t>(kInt8Rows, rows - r), P = n * k;
        bk::moe_sort(ids + (size_t) r * k, n, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, eb_.exp, st);
        mmq::quantize(lat + (size_t) r * LT, eb_.tok, xq_int8_, kTypeMxfp4, LT, LT, P, st);
        mmq::Product up;
        up.type = kTypeMxfp4;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = NE;
        up.w_ptrs = up_ptrs_ + (size_t) l * NE;
        up.xq = xq_int8_;
        up.bounds = eb_.bounds;
        up.total_rows = P;
        up.max_rows = n;
        up.relu2_q8 = xq_h_;   // H goes from the product to the next one's activations and never lands in FP32
        up.relu2_cap = g.clamp;
        mmq_->run(up, st);
        mmq::Product dn = up;
        dn.relu2_q8 = nullptr;
        dn.colmajor_w4 = m_.tier() && m_.tier()->sparse_down();
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.w_ptrs = dn_ptrs_ + (size_t) l * NE;
        dn.xq = xq_h_;
        dn.ids = eb_.dst;
        dn.dst = out + (size_t) r * k * LT;
        dn.ld_dst = LT;
        mmq_->run(dn, st);
    }
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (selective_) return iq_experts(l, lat, ids, rows, out, st);
    pr_.lat_src = lat;
    if (pr_.active) ids = experts_peer(l, ids, rows, st);   // the second card's pairs go out first and run beside
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const int NE = g.n_expert, LT = g.n_latent;
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    const bool mx4 = layer.gu_type == kTypeMxfp4 && layer.d_type == kTypeMxfp4;
    const bool int8 = kPreSm89 && !pr_.active;
    if (mx4 && !int8) mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    // The products' rows can cover the latents (lay_work): a loop that writes some rows before it has read them all
    // reads a copy, in the router's input buffer (these loops quantize into buffers of their own).
    if (!mx4 || (int8 && rows > kInt8Rows)) {
        cudaMemcpyAsync(route_act_, lat, (size_t) rows * LT * sizeof(float), cudaMemcpyDeviceToDevice, st);
        lat = reinterpret_cast<const float*>(route_act_);
    }
    // Nor may the products write before the second card's copy of the latents has left (experts_peer).
    if (pr_.active) cudaStreamWaitEvent(st, pr_.sent[(pr_.calls - 1) & 1], 0);
    if (routed_only_) return routed_experts(l, lat, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % stage_layers_], 0);
    if (mx4 && int8) {
        int8_experts(l, lat, ids, rows, out, st);
    } else if (mx4) {
        const bool colmajor_dn = m_.tier() && m_.tier()->sparse_down();
        expert_products(g, eb_, up, reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_,
                        rows, ids, rows, (int64_t) rows * g.n_used, out, st, colmajor_dn,
                        m_.tier() && m_.tier()->fmt(l).down_sectors);
    } else {
        // The native products use one window of scratch, even for a much longer staged prompt.
        for (int r = 0; r < rows; r += kRows)
            grouped_experts(*w_, g, layer, up, lat + (size_t) r * LT, ids + (size_t) r * g.n_used,
                            std::min(kRows, rows - r), out + (size_t) r * g.n_used * LT, st);
    }
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l % stage_layers_], st);
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) issue(l + 1, rows);
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
