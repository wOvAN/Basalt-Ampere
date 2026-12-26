// Routed-only reads of the prompt path (prompt.hpp, kRoutedOnlyRows): a short read copies in only the experts off the card
// its rows route to, and the CPU pool computes those few pairs route to.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <future>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

// Routed-only staging: the layer's choices back to the host, then only the experts off the card they name copied into
// their slots on the session stream, ahead of the products that read them. The layer's slots of the other experts keep
// what they had: no pair reads them.
void PromptPath::routed_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    const int n = rows * g.n_used;
    const uint64_t slot = m_.stage_slot();
    // the CPU's share: the experts off the card few pairs route to stay in RAM, and the pool computes them
    core::ExpertTier* tier = m_.tier();
    const int cpu_max = tier->pool() ? kCpuRows : 0;
    const int LT = g.n_latent;
    cpu_wait();
    if (cudaMemcpyAsync(ids_h_, ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        (cpu_max > 0 && cudaMemcpyAsync(lat_h_, lat, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("cannot read the prompt's expert choices back");
    std::fill(seen_.begin(), seen_.end(), 0);
    const std::vector<int32_t>& offk = off_k_[(size_t) l];
    int copies = 0;
    cpu_n_ = 0;
    if (cpu_max > 0) {
        std::fill(cnt_.begin(), cnt_.end(), 0);
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e >= 0 && e < NE && offk[(size_t) e] >= 0) ++cnt_[(size_t) e];
        }
        int want = 0;
        for (int e = 0; e < NE; ++e)
            if (cnt_[(size_t) e] > 0 && cnt_[(size_t) e] <= cpu_max) want += cnt_[(size_t) e];
        if ((size_t) want > cpu_out_n_) {   // the stream is idle: the last layer's copies out of it have landed
            if (cpu_out_) cudaFreeHost(cpu_out_);
            cpu_out_ = nullptr;
            cpu_out_n_ = 0;
            const size_t cap = std::max((size_t) want * 2, (size_t) 1024);
            if (cudaHostAlloc((void**) &cpu_out_, cap * LT * 4, cudaHostAllocDefault) == cudaSuccess) cpu_out_n_ = cap;
            else cudaGetLastError();
        }
        if ((size_t) want > cpu_out_n_) std::fill(cnt_.begin(), cnt_.end(), 0);   // no room: copy them all in
        jobs_.clear();
        std::fill(job_of_.begin(), job_of_.end(), -1);
        std::fill(quant_.begin(), quant_.begin() + rows, 0);
    }
    for (int i = 0; i < n; ++i) {
        const int e = ids_h_[i];
        if (e < 0 || e >= NE) continue;
        const int k = offk[(size_t) e];
        if (k < 0) continue;
        if (cpu_max > 0 && cnt_[(size_t) e] > 0 && cnt_[(size_t) e] <= cpu_max) {
            int& j = job_of_[(size_t) e];
            if (j < 0) {
                j = (int) jobs_.size();
                jobs_.emplace_back();
                jobs_.back().blob = ram_[(size_t) l][(size_t) k].host;
            }
            bk::cpu::ExpertJobMulti& job = jobs_[(size_t) j];
            const int r = i / g.n_used;
            job.nact[job.nt] = acts_ + (size_t) r * bk::cpu::kNativeActBytes;
            job.out[job.nt++] = cpu_out_ + (size_t) cpu_n_ * LT;
            cpu_dst_[(size_t) cpu_n_++] = i;
            quant_[(size_t) r] = 1;
            ids_h_[i] = -1;   // the card leaves the pair out
            continue;
        }
        if (seen_[(size_t) k]) continue;
        seen_[(size_t) k] = 1;
        const Staged& x = ram_[(size_t) l][(size_t) k];
        uint8_t* to = staging_ + (size_t) x.k * slot;   // the one ring
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, st);
        }
        ++copies;
    }
    flush_copies(cudaMemcpyHostToDevice, st);
    ro_copies_ += (uint64_t) copies;
    ++ro_layers_;
    const int32_t* card_ids = ids;
    if (cpu_n_ > 0) {
        // the card's share first (it runs while the pool works), then the pool from the rows as they came back
        cudaMemcpyAsync(ids_d_, ids_h_, (size_t) n * 4, cudaMemcpyHostToDevice, st);
        card_ids = ids_d_;
        ro_cpu_pairs_ += (uint64_t) cpu_n_;
        ro_cpu_experts_ += (uint64_t) jobs_.size();
    }
    int8_experts(l, lat, card_ids, rows, out, st);
    if (cpu_n_ > 0) {
        const bk::cpu::NativeFmt* f = &tier->fmt(l);
        bk::cpu::ExpertPool* pool = tier->pool();
        cpu_fut_ = std::async(std::launch::async, [this, f, pool, rows, LT] {
            for (int r = 0; r < rows; ++r)
                if (quant_[(size_t) r])
                    bk::cpu::native_quant_act(*f, lat_h_ + (size_t) r * LT, acts_ + (size_t) r * bk::cpu::kNativeActBytes);
            pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
        });
        cpu_pending_ = true;
    }
}

PromptPath::ReadWorkers::ReadWorkers(PromptPath& p, int rows) : p_(p) {
    if (!p.routed_only_ || rows < kReadWorkersFrom) return;
    bk::cpu::ExpertPool* pool = p.m_.tier()->pool();
    if (!pool || pool->active_workers() <= kReadWorkers) return;
    p.cpu_wait();   // a shorter read that failed may have left a batch
    before_ = pool->active_workers();
    pool->set_active_workers(kReadWorkers);
}

PromptPath::ReadWorkers::~ReadWorkers() {
    if (!before_) return;
    p_.cpu_wait();   // a read that failed may leave a batch
    p_.m_.tier()->pool()->set_active_workers(before_);
}

void PromptPath::cpu_wait() {
    if (!cpu_pending_) return;
    cpu_fut_.wait();
    cpu_pending_ = false;
}

void PromptPath::cpu_merge(float* out, cudaStream_t st) {
    if (!cpu_pending_) return;
    cpu_wait();
    const int LT = m_.geo().n_latent;
    for (int j = 0; j < cpu_n_; ++j) {
        batch_dst_.push_back(out + (size_t) cpu_dst_[(size_t) j] * LT);
        batch_src_.push_back(cpu_out_ + (size_t) j * LT);
        batch_len_.push_back((size_t) LT * 4);
    }
    flush_copies(cudaMemcpyHostToDevice, st);
    cpu_n_ = 0;
}

}  // namespace basalt::models::mistral5
