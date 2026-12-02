#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Per-request costs in ns/image. Only the I/O thread publishes reader samples.
// The computing thread owns the model cost, local read cost and policy decisions.
class ReadBalance {
    using Clock=std::chrono::steady_clock;
    enum class Policy { Off, Observe, Fixed, Sized };
    Policy policy_=Policy::Off;
    alignas(64) std::atomic<uint64_t> reader_{0};
    Clock::time_point compute_start_{},local_start_{};
    double compute_ns_=0,local_ns_=0;
    unsigned measured_rows_=0,decisions_=0;
    static void observe(double& mean,double ns,unsigned rows) {
        const double sample=ns/rows;
        mean=mean?0.75*mean+0.25*sample:sample;
    }
    static double elapsed(Clock::time_point begin) {
        return std::chrono::duration<double,std::nano>(Clock::now()-begin).count();
    }
public:
    void configure(const char* name) {
        if(!name) return;
        if(std::strcmp(name,"observe")==0) policy_=Policy::Observe;
        else if(std::strcmp(name,"fixed")==0) policy_=Policy::Fixed;
        else if(std::strcmp(name,"sized")==0) policy_=Policy::Sized;
        else throw std::runtime_error("unknown read balance policy");
    }
    bool enabled() const { return policy_!=Policy::Off; }
    unsigned decisions() const { return decisions_; }
    void published(unsigned total,double total_ms) {
        if(!enabled()) return;
        const auto rate=uint32_t(std::min(4294967295.0,total_ms*1e6*256/total));
        reader_.store((uint64_t(rate)<<32)|total,std::memory_order_relaxed);
    }
    void before_read() { if(enabled()) local_start_=Clock::now(); }
    void after_read(unsigned n) { if(enabled()) observe(local_ns_,elapsed(local_start_),n); }
    void computing(unsigned n) {
        if(enabled()) { compute_start_=Clock::now(); measured_rows_=n; }
    }
    unsigned choose(unsigned chunk,bool low_queue,unsigned total,unsigned local_read,unsigned front_done) {
        const unsigned fallback=low_queue?chunk:0;
        if(!enabled()) return fallback;
        if(measured_rows_) {
            observe(compute_ns_,elapsed(compute_start_),measured_rows_);
            measured_rows_=0;
        }
        const auto sample=reader_.load(std::memory_order_relaxed);
        const double remote_ns=double(sample>>32)/256;
        if(!remote_ns || !compute_ns_ || !local_ns_) return fallback;
        ++decisions_;
        if(policy_==Policy::Observe) return fallback;
        const auto unread=total-local_read-uint32_t(sample);
        const auto uncomputed=total-local_read-front_done;
        const double rows=(remote_ns*unread-compute_ns_*uncomputed)/(remote_ns+local_ns_);
        if(policy_==Policy::Fixed) return rows>=0.5*chunk?chunk:0;
        if(rows<32) return 0;
        return std::min(chunk,16*unsigned(rows/16));
    }
};
