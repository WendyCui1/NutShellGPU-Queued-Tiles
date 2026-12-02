#pragma once
#include "idx_row_read.hpp"
#include "read_balance.hpp"
#include "shared_slot_file.hpp"
#include "pipe_slot.hpp"
#include <array>
#include <vector>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <string_view>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <pthread.h>
#if defined(__x86_64__)
#include <immintrin.h>
#include <cpuid.h>
#endif
#include <exception>
#include <stdexcept>
#include <system_error>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sched.h>
#endif

// Single producer of raw file bytes. All simulator calls and CNN arithmetic
// stay on the caller's CPU. Empty slots are prepared before opening the IDX.
class IdxPrefetch {
public:
    struct alignas(64) Slot {
        uint8_t* ptr=nullptr;
        unsigned guest=0,delta=0,published_rows=0;
        std::atomic<bool> occupied{false};
        // Absolute image endpoints keep a wrapped slot distinguishable from its previous owner.
        std::atomic<unsigned> ready_until{0};
    };
private:
    std::array<Slot,16> slots_;
    SharedSlotFile slot_file_;
    std::array<PipeSlot,16> pipes_;
    enum class PipeMode { Off, Batch, Tile, Reuse };
    PipeMode pipe_=PipeMode::Off;
    size_t pipe_main_=0,pipe_producer_=0;
    unsigned count_,batch_,page_,rows_,file_stride_;
    int cpu_,observed_=-1,fd_=-1;
    enum class Copy { Direct, Cached, Streaming, DirectStore, Mapped, MappedStreaming };
    Copy copy_=Copy::Direct;
    bool timed_;
    bool sequential_read_=false;
    int advice_=POSIX_FADV_NORMAL;
    bool owns_header_,pretouch_;
    pthread_t thread_{};
    bool joinable_=false,demote_=false;
    double read_ms_=0,slot_ms_=0;
    unsigned read_group_=0,read_groups_=0,published_slots_=0,reader_calls_=0;
    bool serial_group_=false,require_backlog_=false;
    unsigned release_step_=0,release_slots_=0;
    size_t release_hints_=0;
    static double ms(std::chrono::steady_clock::time_point a,std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double,std::milli>(b-a).count();
    }
#if defined(__linux__) && defined(__x86_64__)
    __attribute__((target("cldemote"))) static size_t hint_used_lines(const uint8_t* addr,size_t bytes,unsigned step) {
        size_t n=0;
        for(size_t i=0;i<bytes;i+=step) {
            _cldemote(const_cast<uint8_t*>(addr+i));
            ++n;
        }
        return n;
    }
    __attribute__((target("cldemote"))) static void demote_lines(uint8_t* addr,size_t len) {
        for(size_t i=0;i<len;i+=64) _cldemote(addr+i);
        _cldemote(addr+len-1);
    }
#endif
#if defined(__linux__) && defined(__x86_64__)
    template<bool DirectStore>
    __attribute__((target("avx512f,movdir64b")))
    static void stream_copy(uint8_t* dest,const uint8_t* src,size_t size) {
        const size_t prefix=std::min(size_t((-uintptr_t(dest))&63),size);
        std::memcpy(dest,src,prefix);
        size_t i=prefix;
        for(;i+64<=size;i+=64) {
            if constexpr(DirectStore) _movdir64b(dest+i,src+i);
            else _mm512_stream_si512(reinterpret_cast<__m512i*>(dest+i),_mm512_loadu_si512(src+i));
        }
        std::memcpy(dest+i,src+i,size-i);
        _mm_sfence();
    }
#endif
    void join() {if(joinable_) {pthread_join(thread_,nullptr);joinable_=false;}}
    std::atomic<bool> ready_{false},started_{false},cancelled_{false},failed_{false};
    std::exception_ptr error_;
    const char* source_path_=nullptr;
    const bool repeated_=std::getenv("NUT_FORMAL_REFERENCE")!=nullptr;
    bool stat_at_end_=false,front_stream_=false;
    std::atomic<bool> source_open_{false};
    void check_source_size() const {
        struct stat st{};
        if(fstat(fd_,&st) || st.st_size!=off_t(16)+off_t(10000)*file_stride_)
            throw std::runtime_error("invalid official IDX size");
    }
    size_t bytes_=0,main_bytes_=0;
    unsigned main_images_=0;
    unsigned page_shift_=0,slot_span_=0,slot_mask_=0;
    bool fixed_slot_=false;
    unsigned local_fetch_=0,local_start_=0,local_end_=0,local_windows_=0;
    unsigned publish_rows_=0,split_reads_=0,head_publications_=0,early_pool_rows_=0;
    bool hold_head_=false;
    unsigned ahead_rows_=0,ahead_stride_=64,ahead_last_=10000,ahead_batches_=0;
    bool ahead_l2_=false;
    static unsigned setting(const char* key,unsigned fallback,unsigned limit) {
        const char* value=std::getenv(key);
        if(!value) return fallback;
        size_t used=0;
        const long n=std::stol(value,&used);
        if(used!=std::strlen(value) || n<1 || n>static_cast<long>(limit)) throw std::runtime_error(key);
        return unsigned(n);
    }
    unsigned local_period_=0, remote_end_=10000;
    // One atomic snapshot prevents opposite ends from claiming the last batch twice.
    std::atomic<uint32_t> unclaimed_{0}; // [low 16: front batch, high 16: exclusive back]
    unsigned borrow_limit_=0,borrow_reserve_=0,private_shift_=0,borrowed_=0,front_done_=0,active_batch_=0;
    unsigned front_offset_=0,back_offset_=0,back_id_=0,active_first_=0,active_rows_=0;
    bool back_pending_=false,drain_local_=false,active_local_=false,active_=false;
    bool claim_batch(bool back,unsigned& batch_id) {
        auto range=unclaimed_.load(std::memory_order_relaxed);
        for(;;) {
            unsigned first=range&0xffffu,end=range>>16;
            if(first>=end || (back && end<=1)) return false;
            batch_id=back?end-1:first;
            const auto next=back?range-(1u<<16):range+1;
            if(unclaimed_.compare_exchange_weak(range,next,std::memory_order_relaxed)) return true;
        }
    }
    ReadBalance balance_;
    unsigned local_chunk_=0,front_images_=0,first_rows_=0,first_published_=0,first_local_rows_=0,consume_rows_=0;
    unsigned reserved_local_=0,local_cursor_=10000,local_budget_=0,drain_rows_=0,drain_threshold_=0;
    bool quota_pacing_=false,reverse_slices_=false,mix_slices_=false;
    std::vector<uint8_t,ntisa::DmaBackingAllocator<uint8_t>> aligned_local_;
    uint8_t* private_base() {return aligned_local_.empty()?local_batch_.data():aligned_local_.data();}
    unsigned project_prefetch_=0,prefetch_step_=128,prefetch_level_=2;
    void prefetch_front() const {
        if(!project_prefetch_) return;
        const auto& slot=slots_[front_done_%count_];
        if(!slot.occupied.load(std::memory_order_acquire)) return;
        const unsigned count=std::min(project_prefetch_,slot.published_rows-front_offset_);
        const auto* next=slot.ptr+slot.delta+size_t(front_offset_)*file_stride_;
        for(size_t i=0;i<size_t(count)*file_stride_;i+=prefetch_step_) {
            if(prefetch_level_==1) __builtin_prefetch(next+i,0,3);
            else if(prefetch_level_==2) __builtin_prefetch(next+i,0,2);
            else __builtin_prefetch(next+i,0,1);
        }
    }
    bool local_open_=false;
    int local_fd_=-1;
    // In asymmetric mode the cursor endpoints count images, so the two claim sizes are independent.
    bool claim_range(bool back,unsigned width,unsigned& start,unsigned& rows) {
        auto old=unclaimed_.load(std::memory_order_relaxed);
        for(;;) {
            const unsigned lo=old&0xffffu,hi=old>>16;
            // The mandatory combined file header belongs to the reader's first claim.
            const unsigned floor=back && lo==0?std::min(first_rows_,10000u):lo;
            if(hi<=floor) return false;
            const unsigned left=hi-floor;
            const unsigned limit=(!back && lo && drain_rows_ && left<=drain_threshold_)?drain_rows_:width;
            rows=std::min(limit,left);
            start=back?hi-rows:lo;
            const uint32_t next=back?old-(rows<<16):old+rows;
            if(unclaimed_.compare_exchange_weak(old,next,std::memory_order_relaxed)) return true;
        }
    }
    unsigned extent_start_=0,extent_rows_=0,extent_step_=0;
    void set_extents(std::string_view spec,unsigned local_tail) {
        unsigned fields[3]{};
        for(unsigned i=0;i<3;++i) {
            const auto* end=spec.data()+spec.size();
            const auto parsed=std::from_chars(spec.data(),end,fields[i]);
            if(parsed.ec!=std::errc{} || fields[i]>10000 ||
               (i==2?parsed.ptr!=end:(parsed.ptr==end || *parsed.ptr!=',')))
                throw std::runtime_error("extent order expects start-batches,local-images,spacing-batches");
            if(i<2) spec.remove_prefix(size_t(parsed.ptr-spec.data())+1);
        }
        if(!local_tail || !fields[1] || !fields[2]) throw std::runtime_error("empty ownership extent");
        extent_start_=fields[0]*batch_;
        extent_rows_=fields[1];
        extent_step_=fields[2]*batch_;
        const unsigned count=(local_tail+extent_rows_-1)/extent_rows_;
        if(uint64_t(extent_start_)+uint64_t(count-1)*extent_step_>remote_end_)
            throw std::runtime_error("ownership extents exceed file");
    }
    std::vector<uint8_t> local_batch_;
    bool local(unsigned batch_id) const {
        return local_period_ && batch_id%local_period_==0;
    }
    unsigned slot_index(unsigned batch_id) const {
        const unsigned local_before=local_period_?(batch_id+local_period_-1)/local_period_:0;
        return (batch_id-local_before)%count_;
    }
    unsigned slot_offset(off_t pos,const uint8_t* ptr) const {
        const uintptr_t offset=fixed_slot_?16:uintptr_t(pos);
        return unsigned((offset+page_shift_-uintptr_t(ptr)) & slot_mask_);
    }
    static void read_exact(int fd,uint8_t* to,size_t size,off_t offset) {
        while(size) {
            const ssize_t got=pread(fd,to,size,offset);
            if(got<0 && errno==EINTR) continue;
            if(got<=0) throw std::runtime_error("incomplete split IDX read");
            offset+=got; to+=got; size-=size_t(got);
        }
    }
    static void pause() {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    void produce_groups() {
        std::array<iovec,16> parts{};
        unsigned first=0;
        while(first<remote_end_) {
            const unsigned id=first/batch_;
            auto& initial=slots_[id%count_];
            const auto start=std::chrono::steady_clock::now();
            while(initial.occupied.load(std::memory_order_acquire)) {
                if(cancelled_.load(std::memory_order_relaxed)) return;
                pause();
            }
            if(cancelled_.load(std::memory_order_relaxed)) return;
            const auto available=std::chrono::steady_clock::now();
            slot_ms_+=ms(start,available);
            unsigned limit=read_group_;
            if(!id || (require_backlog_ && !slots_[(id-1)%count_].occupied.load(std::memory_order_acquire))) limit=1;
            unsigned used=0,next=first;
            off_t offset=16+off_t(first)*file_stride_;
            while(used<limit && next<remote_end_) {
                auto& slot=slots_[(id+used)%count_];
                if(used && slot.occupied.load(std::memory_order_acquire)) break;
                const auto n=std::min(batch_,remote_end_-next);
                slot.delta=slot_offset(16+off_t(next)*file_stride_,slot.ptr);
                parts[used++]={slot.ptr+slot.delta,size_t(n)*file_stride_};
                next+=n;
            }
            unsigned consumed=0;
            while(consumed<used) {
                auto& p=parts[consumed];
                const ssize_t n=serial_group_ || consumed+1==used ? pread(fd_,p.iov_base,p.iov_len,offset)
                                      : preadv(fd_,parts.data()+consumed,int(used-consumed),offset);
                ++reader_calls_;
                if(n<0 && errno==EINTR) continue;
                if(n<=0) throw std::runtime_error("incomplete grouped IDX read");
                size_t filled=size_t(n);
                while(consumed<used && filled>=parts[consumed].iov_len) filled-=parts[consumed++].iov_len;
                if(filled) {
                    if(consumed==used) throw std::runtime_error("oversized grouped IDX read");
                    auto& rest=parts[consumed];
                    rest.iov_base=static_cast<uint8_t*>(rest.iov_base)+filled;
                    rest.iov_len-=filled;
                }
                bytes_+=size_t(n);
                offset+=n;
            }
            read_ms_+=ms(available,std::chrono::steady_clock::now());
            for(unsigned i=0;i<used;++i)
                slots_[(id+i)%count_].occupied.store(true,std::memory_order_release);
            published_slots_+=used;
            ++read_groups_;
            first=next;
        }
    }
    void produce() {
        try {
#ifdef __linux__

            observed_=sched_getcpu();
            if(observed_!=cpu_) throw std::runtime_error("reader affinity mismatch");
#endif
            if(pretouch_) {
                for(unsigned i=0;i<count_;++i) std::memset(slots_[i].ptr,0,batch_*file_stride_);
            }
            std::vector<IdxRowRead> lists;
            IdxRowRead tail;
            std::vector<uint8_t> discarded;
            const long iov_max=sysconf(_SC_IOV_MAX);
            if(rows_!=28) {
                if(iov_max<1) throw std::runtime_error("missing iov limit");
                discarded.resize(batch_*(28-rows_)*28);
                lists.resize(count_);
                for(unsigned i=0;i<count_;++i) lists[i].layout(batch_,rows_,slots_[i].ptr,discarded.data());
                if(10000%batch_) tail.layout(10000%batch_,rows_,slots_[(10000/batch_)%count_].ptr,discarded.data());
            }
            std::vector<uint8_t> private_window;
            const bool mapped=copy_==Copy::Mapped || copy_==Copy::MappedStreaming;
            if(!mapped && copy_!=Copy::Direct) private_window.resize(batch_*file_stride_+page_+16);
            do {
            ready_.store(true,std::memory_order_release);
            while(!started_.load(std::memory_order_acquire)) {
                if(cancelled_.load(std::memory_order_relaxed)) return;
                pause();
            }
            if(source_path_) {
                fd_=open(source_path_,O_RDONLY|O_CLOEXEC);
                if(fd_<0) throw std::system_error(errno,std::generic_category(),"open original IDX");
                if(!stat_at_end_) check_source_size();
                source_open_.store(true,std::memory_order_release);
            }
            struct FileView {
                void* data=MAP_FAILED;
                const size_t size;
                ~FileView() { if(data!=MAP_FAILED) munmap(data,size); }
            } file{MAP_FAILED,16+size_t(10000)*file_stride_};
            if(mapped) {
                file.data=mmap(nullptr,file.size,PROT_READ,MAP_PRIVATE,fd_,0);
                if(file.data==MAP_FAILED) throw std::system_error(errno,std::generic_category(),"map original IDX");
            }
            if(advice_!=POSIX_FADV_NORMAL) {
                int error=posix_fadvise(fd_,0,0,advice_);
                if(error) throw std::system_error(error,std::generic_category(),"advise IDX");
            }
            if(sequential_read_ && lseek(fd_,16,SEEK_SET)!=16)
                throw std::system_error(errno,std::generic_category(),"seek to IDX pixels");
            if(read_group_) {
                produce_groups();
                return;
            }
            unsigned next_first=0;
            for(unsigned id=0;next_first<remote_end_;++id) {
                const unsigned first=next_first;
                const unsigned width=id==0?first_rows_:batch_;
                unsigned valid_rows=std::min(width,remote_end_-first);
                if(local_chunk_) {
                    unsigned claimed;
                    if(!claim_range(false,width,claimed,valid_rows)) break;
                    if(claimed!=first) throw std::logic_error("nonsequential range");
                } else if(borrow_limit_) {
                    unsigned claimed;
                    if(!claim_batch(false,claimed)) break;
                    if(claimed!=id) throw std::logic_error("nonsequential file reader claim");
                }
                next_first+=valid_rows;
                if(local(id)) continue;
                Slot& s=slots_[slot_index(id)];
                const auto before=std::chrono::steady_clock::now();
                while(s.occupied.load(std::memory_order_acquire)) {
                    if(cancelled_.load(std::memory_order_relaxed)) return;
                    pause();
                }
                if(cancelled_.load(std::memory_order_relaxed)) return;
                s.published_rows=valid_rows;
                if(id==0) first_published_=valid_rows;
                const auto free=std::chrono::steady_clock::now();
                slot_ms_+=ms(before,free);
                const unsigned header=(owns_header_ && first==0)?16:0;
                off_t pos=16+off_t(file_row(first))*file_stride_-header;
                if(pipe_!=PipeMode::Off) {
                    const size_t size=size_t(std::min(batch_,remote_end_-first))*file_stride_;
                    s.delta=slot_offset(pos,s.ptr);
                    pipes_[id%count_].fill(fd_,pos,size);
                    bytes_+=size; pipe_producer_+=size;
                    read_ms_+=ms(free,std::chrono::steady_clock::now());
                    s.occupied.store(true,std::memory_order_release);
                    continue;
                }
                if(publish_rows_) {
                    const unsigned rows=std::min(batch_,remote_end_-first);
                    const unsigned head=std::min(publish_rows_,rows);
                    s.delta=slot_offset(pos,s.ptr);
                    auto* dst=s.ptr+s.delta;
                    const size_t head_bytes=size_t(head)*file_stride_;
                    read_exact(fd_,dst,head_bytes,pos);
                    if(head<rows) {
                        ++split_reads_;
                        if(!hold_head_) {
                            s.ready_until.store(first+head,std::memory_order_release);
                            ++head_publications_;
                        }
                        read_exact(fd_,dst+head_bytes,size_t(rows-head)*file_stride_,pos+head_bytes);
                    }
                    bytes_+=size_t(rows)*file_stride_;
                    read_ms_+=ms(free,std::chrono::steady_clock::now());
                    // Reserve the slot before the consumer can observe the final endpoint and release it.
                    s.occupied.store(true,std::memory_order_relaxed);
                    s.ready_until.store(first+rows,std::memory_order_release);
                    continue;
                }
                if(rows_!=28) {
                    const auto& list=(10000-first<batch_)?tail:lists[(first/batch_)%count_];
                    s.delta=0;
                    const auto fetched=list.read_all(fd_,pos,unsigned(iov_max));
                    if(fetched!=size_t(std::min(batch_,remote_end_-first))*784)
                        throw std::runtime_error("invalid scatter length");
                    bytes_+=fetched;
                } else {
                    s.delta=slot_offset(pos,s.ptr);
                    const auto prefix=std::min(main_images_,10000-first)*file_stride_;
                    pos+=prefix;
                    uint8_t* dest=s.ptr+s.delta+prefix;
                    uint8_t* shared=dest;
                    if(!mapped && copy_!=Copy::Direct) {
                        const auto delta=(uintptr_t(pos)-reinterpret_cast<uintptr_t>(private_window.data())) & (page_-1);
                        dest=private_window.data()+delta;
                    }
                    const uint8_t* begin=dest;
                    const size_t valid_bytes=valid_rows*file_stride_+header-prefix;
                    size_t left=valid_bytes;
                    if(mapped) {
                        begin=static_cast<const uint8_t*>(file.data)+pos;
                        if(copy_==Copy::Mapped) std::memcpy(shared,begin,valid_bytes);
#if defined(__linux__) && defined(__x86_64__)
                        else stream_copy<false>(shared,begin,valid_bytes);
#endif
                        bytes_+=valid_bytes;
                        left=0;
                    }
                    if(slot_file_.use_sendfile()) {
                        slot_file_.receive(fd_,pos,dest,left);
                        bytes_+=left;
                        left=0;
                    }
                    while(left) {
                        const auto got=(sequential_read_ || front_stream_)?read(fd_,dest,left):pread(fd_,dest,left,pos);
                        if(got<0 && errno==EINTR) continue;
                        if(got<=0) throw std::runtime_error("incomplete prefetched IDX read");
                        left-=size_t(got); dest+=got; pos+=got; bytes_+=size_t(got);
                    }
                    if(copy_==Copy::Cached) std::memcpy(shared,begin,valid_bytes);
#if defined(__linux__) && defined(__x86_64__)
                    if(copy_==Copy::Streaming) stream_copy<false>(shared,begin,valid_bytes);
                    if(copy_==Copy::DirectStore) stream_copy<true>(shared,begin,valid_bytes);
#endif
                    if(header) {
                        constexpr uint8_t expected[]={0,0,8,3,0,0,39,16,0,0,0,28,0,0,0,28};
                        if(std::memcmp(begin,expected,sizeof(expected))) throw std::runtime_error("invalid IDX header");
                        s.delta+=header; bytes_-=header;
                    }
#if defined(__linux__) && defined(__x86_64__)
                    if(demote_) demote_lines(s.ptr+s.delta,std::min(batch_,remote_end_-first)*file_stride_);
#endif
                }
                read_ms_+=ms(free,std::chrono::steady_clock::now());
                if(local_chunk_) balance_.published(first+valid_rows,read_ms_);
                s.occupied.store(true,std::memory_order_release);
            }
            if(source_path_ && stat_at_end_) check_source_size();
            if(repeated_) started_.store(false,std::memory_order_release);
            } while(repeated_);
        } catch(...) {
            error_=std::current_exception();
            failed_.store(true,std::memory_order_release);
        }
    }
    void check() const {
        if(failed_.load(std::memory_order_acquire)) std::rethrow_exception(error_);
    }
    void launch_thread() {
#ifdef __linux__
        cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(cpu_,&mask);
        pthread_attr_t attr;
        int error=pthread_attr_init(&attr);
        if(error) throw std::system_error(error,std::generic_category(),"init reader attributes");
        error=pthread_attr_setaffinity_np(&attr,sizeof(mask),&mask);
        if(!error) error=pthread_create(&thread_,&attr,[](void* ctx)->void* {
            static_cast<IdxPrefetch*>(ctx)->produce(); return nullptr;
        },this);
        pthread_attr_destroy(&attr);
        if(error) throw std::system_error(error,std::generic_category(),"create pinned reader");
        joinable_=true;
#endif
        while(!ready_.load(std::memory_order_acquire)) {check();pause();}
    }
    static bool flag(const char* key) {
        const char* s=std::getenv(key);
        if(!s || std::strcmp(s,"0")==0) return false;
        if(std::strcmp(s,"1")==0) return true;
        throw std::runtime_error(std::string(key)+" requires 0 or 1");
    }
public:
    static unsigned allocation_span(unsigned page) {
        const unsigned span=setting("NUT_SLOT_SPAN",page,2u<<20);
        if(span<page || (span & (span-1))) throw std::runtime_error("slot span must be a power of two at least one page");
        return span;
    }
    IdxPrefetch(unsigned count,unsigned batch,unsigned page,bool timed,unsigned rows,unsigned file_stride,unsigned local_tail,unsigned slot_span)
        : count_(count),batch_(batch),page_(page),rows_(rows),file_stride_(file_stride),cpu_(-1),timed_(timed),
          owns_header_(flag("NUT_READER_HEADER")),pretouch_(flag("NUT_IO_PRETOUCH")) {
#ifdef __linux__
        if(const char* name=std::getenv("NUT_IO_COPY")) {
            if(std::strcmp(name,"mmap")==0) copy_=Copy::Mapped;
            else if(std::strcmp(name,"mmap-stream")==0) copy_=Copy::MappedStreaming;
            else if(std::strcmp(name,"cached")==0) copy_=Copy::Cached;
            else if(std::strcmp(name,"stream")==0) copy_=Copy::Streaming;
            else if(std::strcmp(name,"movdir")==0) copy_=Copy::DirectStore;
            else if(std::strcmp(name,"direct")!=0) throw std::runtime_error("unsupported NUT_IO_COPY");
            if(copy_==Copy::Streaming || copy_==Copy::MappedStreaming || copy_==Copy::DirectStore) {
#if defined(__x86_64__)
                unsigned a,b,c,d;
                if(!__builtin_cpu_supports("avx512f") || !__get_cpuid_count(7,0,&a,&b,&c,&d) ||
                   (copy_==Copy::DirectStore && !(c&(1u<<28))))
                    throw std::runtime_error("requested copy instruction unavailable");
#else
                throw std::runtime_error("requested copy instruction unavailable");
#endif
            }
        }
        const char* hint=std::getenv("NUT_IO_DEMOTE");
        if(hint && std::string(hint)!="0") {
            if(std::string(hint)!="1") throw std::runtime_error("NUT_IO_DEMOTE must be 0 or 1");
#if defined(__x86_64__)
            unsigned a,b,c,d;
            if(!__get_cpuid_count(7,0,&a,&b,&c,&d) || !(c&(1u<<25)))
                throw std::runtime_error("cache-line demotion unavailable");
            demote_=true;
#else
            throw std::runtime_error("cache-line demotion unavailable");
#endif
        }
        const char* raw=std::getenv("NUT_IO_CPU");
        if(!raw || !*raw) throw std::runtime_error("NUT_IO_CPU required");
        size_t end=0;
        cpu_=std::stoi(raw,&end);
        cpu_set_t mask;
        if(end!=std::strlen(raw) || cpu_<0 || cpu_>=CPU_SETSIZE ||
           sched_getaffinity(0,sizeof(mask),&mask) || CPU_COUNT(&mask)!=1 || CPU_ISSET(cpu_,&mask))
            throw std::runtime_error("pin inference and specify a distinct NUT_IO_CPU");
#else
        throw std::runtime_error("pinned reader experiment requires Linux");
#endif
        if(const char* value=std::getenv("NUT_MAIN_READ_IMAGES")) {
            size_t used=0;
            const int n=std::stoi(value,&used);
            if(used!=std::strlen(value) || n<0 || n>=static_cast<long>(batch_) || rows_!=28 ||
               owns_header_ || demote_ || copy_!=Copy::Direct)
                throw std::runtime_error("invalid main-core read split");
            main_images_=unsigned(n);
        }
        if(const char* value=std::getenv("NUT_LOCAL_PERIOD")) {
            size_t used=0;
            const int period=std::stoi(value,&used);
            if(used!=std::strlen(value) || period<2 || period>10000 || main_images_ ||
               rows_!=28 || demote_ || owns_header_ || copy_!=Copy::Direct)
                throw std::runtime_error("invalid local-batch schedule");
            local_period_=unsigned(period);
            local_batch_.resize(batch_*file_stride_+page_);
        }
        if(local_tail) {
            if(local_period_ || main_images_ || rows_!=28 || copy_!=Copy::Direct ||
               local_tail>=10000) throw std::runtime_error("incompatible suffix schedule");
            remote_end_=10000-local_tail;
            local_fetch_=setting("NUT_TAIL_FETCH",local_tail,local_tail);
            local_end_=remote_end_;
            local_batch_.resize(size_t(local_fetch_)*file_stride_+page_);
        }
        if(const char* mode=std::getenv("NUT_READ_CALL")) {
            if(std::strcmp(mode,"read")==0) sequential_read_=true;
            else if(std::strcmp(mode,"pread")!=0) throw std::runtime_error("unknown read syscall");
            if(sequential_read_ && (main_images_ || local_period_ || owns_header_ || rows_!=28 || copy_!=Copy::Direct))
                throw std::runtime_error("sequential reader requires contiguous raw batches");
        }
        if(const char* hint=std::getenv("NUT_FILE_ADVICE")) {
            if(std::strcmp(hint,"sequential")==0) advice_=POSIX_FADV_SEQUENTIAL;
            else if(std::strcmp(hint,"random")==0) advice_=POSIX_FADV_RANDOM;
            else if(std::strcmp(hint,"normal")!=0) throw std::runtime_error("unknown read advice");
        }
        slot_span_=slot_span;
        slot_mask_=slot_span_-1;
        if(const char* policy=std::getenv("NUT_SLOT_PLACEMENT")) {
            if(std::strcmp(policy,"padded")==0) slot_mask_=page_-1;
            else if(std::strcmp(policy,"fixed")==0) fixed_slot_=true;
            else if(std::strcmp(policy,"matched")!=0) throw std::runtime_error("unknown input placement");
        }
        release_step_=setting("NUT_RELEASE_STEP",0,16384);
        if(release_step_) {
            if(release_step_%64 || local_period_ || rows_!=28 || copy_!=Copy::Direct)
                throw std::runtime_error("unsupported consumer release hint or stride");
#if defined(__linux__) && defined(__x86_64__)
            unsigned a,b,c,d;
            if(!__get_cpuid_count(7,0,&a,&b,&c,&d) || !(c&(1u<<25)))
                throw std::runtime_error("CLDEMOTE unavailable");
#else
            throw std::runtime_error("CLDEMOTE unavailable");
#endif
        }
        page_shift_=setting("NUT_SLOT_SHIFT",0,slot_mask_);
        if((page_shift_ || slot_span_!=page_ || fixed_slot_) && (rows_!=28 || copy_!=Copy::Direct))
            throw std::runtime_error("slot offset requires raw pread");
        publish_rows_=setting("NUT_PUBLISH_ROWS",0,batch_-1);
        hold_head_=flag("NUT_HOLD_HEAD");
        if(hold_head_ && !publish_rows_) throw std::runtime_error("hold requires split reads");
        if(publish_rows_ && (!local_tail || main_images_ || local_period_ || rows_!=28 ||
            owns_header_ || copy_!=Copy::Direct || sequential_read_ || demote_ || std::getenv("NUT_AHEAD_ROWS")))
            throw std::runtime_error("unsupported split publication configuration");
        read_group_=setting("NUT_READ_GROUP",0,count_);
        if(read_group_ && (rows_!=28 || owns_header_ || demote_ || copy_!=Copy::Direct || sequential_read_ ||
                           main_images_ || local_period_ || publish_rows_)) throw std::runtime_error("incompatible grouped IDX read");
        if(const char* style=std::getenv("NUT_GROUP_STYLE")) {
            if(!read_group_) throw std::runtime_error("group style requires grouped IDX reads");
            if(std::strcmp(style,"serial")==0) serial_group_=true;
            else if(std::strcmp(style,"backlog")==0) require_backlog_=true;
            else if(std::strcmp(style,"vector")!=0) throw std::runtime_error("unknown group style");
        }
        ahead_rows_=setting("NUT_AHEAD_ROWS",0,batch_);
        ahead_stride_=setting("NUT_AHEAD_STRIDE",64,1024);
        ahead_l2_=flag("NUT_AHEAD_L2");
        if(ahead_rows_ && (main_images_ || local_period_))
            throw std::runtime_error("queue lookahead needs complete raw slots");
        if(file_stride_==392 && owns_header_) throw std::runtime_error("packed input requires separate header");
        if(rows_!=28 && (owns_header_ || demote_ || copy_!=Copy::Direct))
            throw std::runtime_error("scatter reads require a separate IDX header and direct delivery");
        if(count_<2 || count_>slots_.size() || count_>(10000+batch_-1)/batch_)
            throw std::runtime_error("reader needs 2 to 16 useful slots");
        if(const char* method=std::getenv("NUT_SLOT_FILE")) {
            if(rows_!=28 || owns_header_ || copy_!=Copy::Direct || sequential_read_ || main_images_ ||
               local_period_ || read_group_ || publish_rows_) throw std::runtime_error("incompatible file slot configuration");
            slot_file_.prepare(method,count_,size_t(batch_)*file_stride_+slot_span_+16,page_,!flag("NUT_COLD_SLOT_FILE"));
        }
        if(const char* mode=std::getenv("NUT_PIPE_SLOTS")) {
            if(rows_!=28 || owns_header_ || copy_!=Copy::Direct || sequential_read_ || main_images_ || local_period_ ||
               read_group_ || publish_rows_ || demote_ || ahead_rows_ || release_step_ || std::getenv("NUT_SLOT_FILE"))
                throw std::runtime_error("incompatible pipe slot transfer");
            if(std::strcmp(mode,"batch")==0) pipe_=PipeMode::Batch;
            else if(std::strcmp(mode,"tile")==0) pipe_=PipeMode::Tile;
            else if(std::strcmp(mode,"reuse")==0) pipe_=PipeMode::Reuse;
            else throw std::runtime_error("unknown pipe slot policy");
            for(unsigned i=0;i<count_;++i) pipes_[i].create(size_t(batch_)*file_stride_,page_);
        }
        if(const char* spec=std::getenv("NUT_EXTENT_ORDER")) {
            set_extents(spec,local_tail);
            if(read_group_ || pipe_!=PipeMode::Off || sequential_read_ ||
               (owns_header_ && !extent_start_))
                throw std::runtime_error("extent order needs independent positional reads with valid first header");
        }
        borrow_limit_=setting("NUT_BORROW_BATCHES",0,10000);
        local_chunk_=setting("NUT_LOCAL_CHUNK",0,1280);
        reverse_slices_=flag("NUT_REVERSE_SLICES");
        mix_slices_=flag("NUT_MIX_SLICES");
        reserved_local_=setting("NUT_FORWARD_TAIL",0,9999);
        quota_pacing_=flag("NUT_QUOTA_PACE");
        if((reserved_local_ && !local_chunk_) || (quota_pacing_ && !reserved_local_))
            throw std::runtime_error("forward tail requires an asymmetric queue");
        local_cursor_=10000-reserved_local_;
        local_budget_=setting("NUT_LOCAL_BUDGET",0,9999);
        drain_rows_=setting("NUT_DRAIN_ROWS",0,batch_);
        drain_threshold_=setting("NUT_DRAIN_THRESHOLD",batch_,10000);
        if((drain_rows_ || local_budget_) && !local_chunk_) throw std::runtime_error("drain policy needs asymmetric input");
        project_prefetch_=setting("NUT_PROJ_PREFETCH",0,batch_);
        if(project_prefetch_ && !local_chunk_) throw std::runtime_error("projection prefetch requires asymmetric input");
        prefetch_step_=setting("NUT_PROJ_STEP",128,1024);
        prefetch_level_=setting("NUT_PROJ_LEVEL",2,3);
        first_rows_=setting("NUT_FIRST_ROWS",batch_,batch_);
        first_local_rows_=setting("NUT_FIRST_LOCAL",0,local_chunk_);

        local_open_=flag("NUT_LOCAL_OPEN");
        if((local_open_ || first_rows_!=batch_) && !local_chunk_)
            throw std::runtime_error("variable first batch and local open require an asymmetric queue");
        front_stream_=flag("NUT_FRONT_STREAM");
        if(front_stream_ && (!local_chunk_ || !owns_header_ || extent_rows_ || sequential_read_ || copy_!=Copy::Direct || read_group_ || rows_!=28 || main_images_ || local_period_))
            throw std::runtime_error("front stream requires contiguous reader claims starting at the IDX header");
        balance_.configure(std::getenv("NUT_READ_BALANCE"));
        if(balance_.enabled() && !local_chunk_) throw std::runtime_error("feedback needs variable read ranges");
        if(local_chunk_ && (!borrow_limit_ || demote_ || release_step_))
            throw std::runtime_error("variable claims need a borrowing queue without whole-slot hints");
        borrow_reserve_=setting("NUT_BORROW_RESERVE",0,count_-1);
        private_shift_=setting("NUT_PRIVATE_SHIFT",0,page_-1);
        if(private_shift_ && !borrow_limit_) throw std::runtime_error("private shift needs a borrowing queue");
        if(borrow_reserve_ && !borrow_limit_) throw std::runtime_error("reserve requires dynamic ownership");
        if(const char* policy=std::getenv("NUT_BORROW_POLICY")) {
            if(!borrow_limit_) throw std::runtime_error("borrow policy requires dynamic ownership");
            if(std::strcmp(policy,"drain")==0) drain_local_=true;
            else if(std::strcmp(policy,"ready")) throw std::runtime_error("unknown borrowed batch policy");
        }
        if(repeated_ && (!local_chunk_ || !owns_header_ || !borrow_limit_ ||
                         balance_.enabled() || timed_ || extent_rows_ || file_stride_!=784))
            throw std::runtime_error("formal runner requires the fixed asymmetric raw IDX queue");
        if(borrow_limit_) {
            if(local_tail || main_images_ || local_period_ || rows_!=28 || copy_!=Copy::Direct ||
               read_group_ || publish_rows_ || pipe_!=PipeMode::Off || sequential_read_ ||
               ahead_rows_ || slot_file_.slot(0))
                throw std::runtime_error("dynamic ownership needs an independent raw queue");
            const unsigned capacity=local_chunk_?10000u-reserved_local_:(10000u+batch_-1)/batch_;
            unclaimed_.store(capacity<<16,std::memory_order_relaxed);
            const size_t private_bytes=size_t(std::max(batch_,local_chunk_))*file_stride_+page_;
            if(flag("NUT_LOCAL_THP")) aligned_local_.resize(private_bytes);
            else local_batch_.resize(private_bytes);
        }
    }
    ~IdxPrefetch() {
        cancelled_.store(true,std::memory_order_release);
        join();
        if(fd_>=0) close(fd_);
        if(local_fd_>=0) close(local_fd_);
    }
    void bind(unsigned i,uint8_t* ptr,unsigned guest) {slots_.at(i).ptr=slot_file_.slot(i)?slot_file_.slot(i):ptr;slots_[i].guest=guest;}
    void prepare() {if(!timed_) launch_thread();}
    void start(int fd) {
        if(local_open_) throw std::runtime_error("local open requires the original IDX path");
        fd_=dup(fd);
        if(fd_<0) throw std::system_error(errno,std::generic_category(),"dup input");
        if(timed_) launch_thread();
        started_.store(true,std::memory_order_release);
    }
    void start_path(const char* path,bool stat_at_end) {
        if(!owns_header_ || !path) throw std::runtime_error("reader open requires a combined IDX header");
        if(repeated_) {
            if(started_.load(std::memory_order_acquire) || fd_>=0)
                throw std::logic_error("unfinished previous IDX request");
            front_done_=front_images_=first_published_=borrowed_=0;
            main_bytes_=bytes_=0;
            slot_ms_=read_ms_=0;
            local_cursor_=10000-reserved_local_;
            unclaimed_.store(local_cursor_<<16,std::memory_order_relaxed);
            source_open_.store(false,std::memory_order_relaxed);
        }
        source_path_=path;
        stat_at_end_=stat_at_end;
        if(timed_) launch_thread();
        started_.store(true,std::memory_order_release);
    }
    unsigned acquire(unsigned first,unsigned count,unsigned padded) {
        auto& s=slots_[(first/batch_)%count_];
        while(!s.occupied.load(std::memory_order_acquire)) {check();pause();}
        if(padded>count) std::memset(s.ptr+s.delta+count*784,0,(padded-count)*784);
        return s.guest+s.delta;
    }
    bool available(unsigned first) const {
        const auto& slot=slots_[slot_index(first/batch_)];
        return publish_rows_?slot.ready_until.load(std::memory_order_acquire)>first:
               slot.occupied.load(std::memory_order_acquire);
    }
    unsigned ahead_batches() const {return ahead_batches_;}
    void prefetch_published(unsigned first) {
        if(!ahead_rows_ || first>=remote_end_ || first==ahead_last_) return;
        const unsigned base=first/batch_*batch_;
        const auto& slot=slots_[slot_index(first/batch_)];
        if(!slot.occupied.load(std::memory_order_acquire)) return;
        const unsigned n=std::min({ahead_rows_,batch_-(first-base),remote_end_-first});
        const auto* data=slot.ptr+slot.delta+size_t(first-base)*image_stride();
        const size_t bytes=size_t(n)*image_stride();
        for(size_t off=0;off<bytes;off+=ahead_stride_) {
            if(ahead_l2_) __builtin_prefetch(data+off,0,2);
            else __builtin_prefetch(data+off,0,3);
        }
        ahead_last_=first;
        ++ahead_batches_;
    }
    unsigned remote_end() const {return remote_end_;}
    unsigned borrow_limit() const {return borrow_limit_;}
    unsigned private_shift() const {return private_shift_;}
    unsigned borrow_reserve() const {return borrow_reserve_;}
    unsigned borrowed() const {return borrowed_;}
    unsigned front_done() const {return front_done_;}
    unsigned balance_decisions() const {return balance_.decisions();}
    bool active_local() const {return active_local_;}
    unsigned first_reader_rows() const {return first_published_;}
    bool local_reopened() const {return local_fd_>=0;}
    void set_consume_rows(unsigned limit) {consume_rows_=limit;}
    bool front_ready() const {return slots_[front_done_%count_].occupied.load(std::memory_order_acquire);}
    unsigned local_chunk() const {return local_chunk_;}
    unsigned front_images() const {return front_images_;}
    bool ranges_retired() const {
        const auto ends=unclaimed_.load(std::memory_order_relaxed);
        return !active_ && (!reserved_local_ || local_cursor_==10000) && (ends>>16)==(ends&0xffffu) && front_images_==(ends&0xffffu) &&
               front_images_*file_stride_+main_bytes_==size_t(10000)*file_stride_;
    }
    std::pair<unsigned,unsigned> choose_range() {
        if(active_) throw std::logic_error("outstanding range");
        const unsigned future=front_done_+borrow_reserve_;
        const unsigned ahead=future==0?0:first_rows_+(future-1)*batch_;
        const bool need_local=(!drain_rows_ && ahead>=10000) || !slots_[future%count_].occupied.load(std::memory_order_acquire);
        unsigned width=balance_.choose(local_chunk_,need_local,10000,main_bytes_/file_stride_,front_images_);
        if(local_budget_) {
            const unsigned delivered=main_bytes_/file_stride_;
            width=std::min(width,delivered<local_budget_?local_budget_-delivered:0u);
        }
        if(front_offset_ && !mix_slices_) width=0;
        if(width && !borrowed_ && first_local_rows_) width=std::min(width,first_local_rows_);
        if(reserved_local_) {
            const unsigned local_done=local_cursor_-(10000-reserved_local_);
            const bool due=quota_pacing_ && local_done*10000<(local_done+front_images_)*reserved_local_;
            active_local_=local_cursor_<10000 && !front_offset_ &&
                (need_local || due || front_images_==10000-reserved_local_);
            if(active_local_) {
                active_first_=local_cursor_;
                const unsigned cap=!local_done && first_local_rows_?first_local_rows_:local_chunk_;
                active_rows_=std::min(cap,10000-local_cursor_);
                local_cursor_+=active_rows_;
            }
        } else active_local_=width && borrowed_<borrow_limit_ && claim_range(true,width,active_first_,active_rows_);
        if(!active_local_) {
            auto& slot=slots_[front_done_%count_];
            while(!slot.occupied.load(std::memory_order_acquire)) {check();pause();}
            active_first_=front_images_;
            if(front_offset_>=slot.published_rows) throw std::logic_error("invalid input span");
            active_rows_=std::min(consume_rows_?consume_rows_:batch_,slot.published_rows-front_offset_);
            if(reverse_slices_) active_first_=front_images_-front_offset_+slot.published_rows-front_offset_-active_rows_;
        }
        active_=true;
        return {active_first_,active_rows_};
    }
    std::pair<unsigned,unsigned> choose_batch(unsigned group) {
        if(active_) throw std::logic_error("previous batch still active");
        const bool ready=available(front_done_*batch_);
        const unsigned lookahead=(front_done_+borrow_reserve_)*batch_;
        const bool need_local=!ready || (borrow_reserve_ && (lookahead>=10000 || !available(lookahead)));
        if(need_local && !back_pending_ && borrowed_<borrow_limit_)
            back_pending_=claim_batch(true,back_id_);
        active_local_=back_pending_ && (need_local || drain_local_);
        active_batch_=active_local_?back_id_:front_done_;
        const unsigned offset=active_local_?back_offset_:front_offset_;
        active_first_=active_batch_*batch_+offset;
        if(active_first_>=10000) throw std::logic_error("batch beyond input");
        active_rows_=std::min({group,batch_-offset,10000-active_first_});
        active_=true;
        return {active_first_,active_rows_};
    }
    const uint8_t* batch_view(unsigned first,unsigned rows) {
        if(!active_ || first!=active_first_ || rows!=active_rows_)
            throw std::runtime_error("invalid dynamic batch view");
        if(!active_local_) {
            const auto& slot=slots_[front_done_%count_];
            const auto offset=reverse_slices_?slot.published_rows-front_offset_-rows:front_offset_;
            const auto* data=local_chunk_?slot.ptr+slot.delta+size_t(offset)*file_stride_:view(first,rows);
            balance_.computing(rows);
            return data;
        }
        const unsigned base=local_chunk_?active_first_:back_id_*batch_;
        const off_t pos=16+off_t(base)*file_stride_;
        const unsigned delta=(uintptr_t(pos)+private_shift_-uintptr_t(private_base()))&(page_-1);
        if(!back_offset_) {
            int input_fd;
            if(local_open_) {
                if(local_fd_<0) {
                    local_fd_=open(source_path_,O_RDONLY|O_CLOEXEC);
                    if(local_fd_<0) throw std::system_error(errno,std::generic_category(),"open compute-side IDX");
                }
                input_fd=local_fd_;
            } else {
                if(source_path_) while(!source_open_.load(std::memory_order_acquire)) {check();pause();}
                input_fd=fd_;
            }
            const size_t size=size_t(local_chunk_?rows:std::min(batch_,10000-base))*file_stride_;
            balance_.before_read();
            read_exact(input_fd,private_base()+delta,size,pos);
            balance_.after_read(size/file_stride_);
            main_bytes_+=size;
        }
        balance_.computing(rows);
        return private_base()+delta+back_offset_*file_stride_;
    }
    void retire_batch(unsigned first) {
        if(!active_ || first!=active_first_) throw std::runtime_error("invalid batch retirement");
        if(local_chunk_) {
            if(active_local_) ++borrowed_;
            else {
                auto& slot=slots_[front_done_%count_];
                front_images_+=active_rows_;
                front_offset_+=active_rows_;
                if(front_offset_==slot.published_rows) {
                    front_offset_=0;
                    slot.occupied.store(false,std::memory_order_release);
                    ++front_done_;
                }
            }
            prefetch_front();
            active_=false;
            return;
        }
        unsigned& offset=active_local_?back_offset_:front_offset_;
        offset+=active_rows_;
        if(offset==batch_ || first+active_rows_==10000) {
            offset=0;
            if(active_local_) { ++borrowed_; back_pending_=false; }
            else { release(first); ++front_done_; }
        }
        active_=false;
    }
    bool reordered() const {return extent_rows_!=0;}
    unsigned extent_rows() const {return extent_rows_;}
    // Logical queue rows are consecutive within each owner. Translate only at file I/O and result writeback.
    unsigned file_row(unsigned logical) const {
        if(!extent_rows_) return logical;
        if(logical>=remote_end_) {
            const unsigned offset=logical-remote_end_;
            return extent_start_+offset+(offset/extent_rows_)*extent_step_;
        }
        if(logical<extent_start_) return logical;
        const unsigned before=1+(logical-extent_start_)/extent_step_;
        return logical+std::min(uint64_t(10000-remote_end_),uint64_t(before)*extent_rows_);
    }
    const uint8_t* view(unsigned first,unsigned rows) {
        if(first>=remote_end_ && first<10000) {
            if(!rows || rows>10000-first) throw std::runtime_error("invalid suffix slice");
            if(first==local_end_) {
                if(source_path_) while(!source_open_.load(std::memory_order_acquire)) {check();pause();}
                local_start_=first;
                unsigned fetch=std::min(local_fetch_,10000-first);
                if(extent_rows_) fetch=std::min(fetch,extent_rows_-(first-remote_end_)%extent_rows_);
                local_end_=first+fetch;
                const size_t bytes=size_t(local_end_-first)*file_stride_;
                const off_t pos=16+off_t(file_row(first))*file_stride_;
                auto* dst=local_batch_.data()+((uintptr_t(pos)-uintptr_t(local_batch_.data()))&(page_-1));
                read_exact(fd_,dst,bytes,pos);
                main_bytes_+=bytes;
                ++local_windows_;
            }
            if(first<local_start_ || first+rows>local_end_) throw std::runtime_error("suffix slice outside local window");
            const off_t pos=16+off_t(file_row(local_start_))*file_stride_;
            const size_t delta=(uintptr_t(pos)-uintptr_t(local_batch_.data()))&(page_-1);
            return local_batch_.data()+delta+size_t(first-local_start_)*file_stride_;
        }
        const unsigned base=first/batch_*batch_;
        if(first>=remote_end_ || !rows || rows>std::min(remote_end_-base,batch_)-(first-base))
            throw std::runtime_error("input slice crosses a reader batch");
        const unsigned batch_id=base/batch_;
        if(local(batch_id)) {
            const off_t offset=16+off_t(base)*file_stride_;
            const auto delta=(uintptr_t(offset)-uintptr_t(local_batch_.data()))&(page_-1);
            auto* dst=local_batch_.data()+delta;
            if(first==base) {
                const size_t size=std::min(batch_,10000-base)*file_stride_;
                read_exact(fd_,dst,size,offset);
                main_bytes_+=size;
            }
            return dst+(first-base)*file_stride_;
        }
        auto& slot=slots_[slot_index(batch_id)];
        if(publish_rows_) {
            unsigned end;
            while((end=slot.ready_until.load(std::memory_order_acquire))<first+rows) {check();pause();}
            if(end<std::min(base+batch_,remote_end_)) early_pool_rows_+=rows;
        } else while(!slot.occupied.load(std::memory_order_acquire)) {check();pause();}
        if(pipe_!=PipeMode::Off) {
            auto* dst=slot.ptr+slot.delta+size_t(first-base)*file_stride_;
            if(pipe_==PipeMode::Reuse) {
                auto* scratch=slots_[0].ptr;
                dst=scratch+slot_offset(16+off_t(first)*file_stride_,scratch);
            }
            if(pipe_!=PipeMode::Batch || first==base) {
                const unsigned n=pipe_==PipeMode::Batch?std::min(batch_,remote_end_-base):rows;
                const size_t bytes=size_t(n)*file_stride_;
                pipes_[batch_id%count_].drain(dst,bytes);
                pipe_main_+=bytes;
            }
            return dst;
        }
        if(main_images_ && first==base) {
            const size_t bytes=std::min(main_images_,10000-first)*file_stride_;
            read_exact(fd_,slot.ptr+slot.delta,bytes,16+off_t(first)*file_stride_);
            main_bytes_+=bytes;
        }
        return slot.ptr+slot.delta+(first-base)*image_stride();
    }
    void release(unsigned first) {
        const unsigned batch_id=first/batch_;
        if(local(batch_id)) return;
        auto& slot=slots_[slot_index(batch_id)];
#if defined(__linux__) && defined(__x86_64__)
        const unsigned base=batch_id*batch_;
        if(release_step_ && base+count_*batch_<remote_end_) {
            const size_t bytes=size_t(std::min(batch_,remote_end_-base))*file_stride_;
            release_hints_+=hint_used_lines(slot.ptr+slot.delta,bytes,release_step_);
            ++release_slots_;
        }
#endif
        slot.occupied.store(false,std::memory_order_release);
    }
    size_t pipe_main_bytes() const {return pipe_main_;}
    size_t pipe_reader_bytes() const {return pipe_producer_;}
    const char* slot_file_name() const {return slot_file_.name();}
    size_t file_transfer_bytes() const {return slot_file_.slot(0)?bytes_:0;}
    unsigned slot_span() const {return slot_span_;}
    unsigned read_groups() const {return read_groups_;}
    unsigned published_slots() const {return published_slots_;}
    unsigned reader_calls() const {return reader_calls_;}
    unsigned release_slots() const {return release_slots_;}
    size_t release_hints() const {return release_hints_;}
    size_t finish() {
        if(repeated_) {
            while(started_.load(std::memory_order_acquire)) {check();pause();}
        } else join();
        check();
        if(local_fd_>=0) {
            struct stat front{},back{};
            if(fstat(fd_,&front) || fstat(local_fd_,&back) ||
               front.st_dev!=back.st_dev || front.st_ino!=back.st_ino || front.st_size!=back.st_size)
                throw std::runtime_error("compute and reader opened different inputs");
        }
        if(repeated_) {
            if(local_fd_>=0) {
                const int back_fd=local_fd_;
                local_fd_=-1;
                if(close(back_fd)) throw std::runtime_error("failed closing compute input");
            }
            const int front_fd=fd_;
            fd_=-1;
            if(front_fd<0 || close(front_fd)) throw std::runtime_error("failed closing request input");
        }
        return bytes_+main_bytes_;
    }
    unsigned local_windows() const {return local_windows_;}
    unsigned split_reads() const {return split_reads_;}
    unsigned head_publications() const {return head_publications_;}
    unsigned early_pool_rows() const {return early_pool_rows_;}
    size_t main_bytes() const {return main_bytes_;}
    double read_ms() const {return read_ms_;}
    double slot_ms() const {return slot_ms_;}
    bool owns_header() const {return owns_header_;}
    bool pretouch() const {return pretouch_;}
    bool demote() const {return demote_;}
    unsigned image_stride() const {return file_stride_==392?392:rows_*28;}
    int cpu() const {return observed_;}
};
