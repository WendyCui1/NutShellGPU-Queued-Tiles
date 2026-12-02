#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#ifdef __linux__
#include <linux/io_uring.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

// One queued file read, no SQ polling. Both inference and the kernel I/O
// worker are restricted to the same logical CPU in this experiment.
class IdxRing {
#ifdef __linux__
    struct File {
        int fd=-1;
        ~File() { if(fd>=0) close(fd); }
    } file;
    struct Mapping {
        void* ptr=MAP_FAILED;
        size_t len=0;
        void create(int fd,off_t off,size_t bytes) {
            len=bytes;
            ptr=mmap(nullptr,len,PROT_READ|PROT_WRITE,MAP_SHARED,fd,off);
            if(ptr==MAP_FAILED) throw std::system_error(errno,std::generic_category(),"ring mmap");
        }
        template<class T> T* at(size_t i) {
            return reinterpret_cast<T*>(static_cast<char*>(ptr)+i);
        }
        ~Mapping() { if(ptr!=MAP_FAILED) munmap(ptr,len); }
    } queues,entries;
    io_uring_params p{};
    static void check(long value,const char* what) {
        if(value<0) throw std::system_error(errno,std::generic_category(),what);
    }
public:
    IdxRing() {
        cpu_set_t mask;
        check(sched_getaffinity(0,sizeof(mask),&mask),"get CPU affinity");
        if(CPU_COUNT(&mask)!=1) throw std::runtime_error("pin piped4 to one CPU first");
        file.fd=syscall(SYS_io_uring_setup,2,&p);
        check(file.fd,"io_uring_setup");
        check(syscall(SYS_io_uring_register,file.fd,IORING_REGISTER_IOWQ_AFF,&mask,sizeof(mask)),"pin I/O workers");
        unsigned limits[2]={1,1};
        check(syscall(SYS_io_uring_register,file.fd,IORING_REGISTER_IOWQ_MAX_WORKERS,limits,2),"limit I/O workers");
        if(!(p.features&IORING_FEAT_SINGLE_MMAP)) throw std::runtime_error("unified ring mapping required");
        queues.create(file.fd,IORING_OFF_SQ_RING,std::max(p.sq_off.array+p.sq_entries*sizeof(unsigned),
                                                  p.cq_off.cqes+p.cq_entries*sizeof(io_uring_cqe)));
        entries.create(file.fd,IORING_OFF_SQES,p.sq_entries*sizeof(io_uring_sqe));
    }
    void submit(int fd,void* dest,unsigned bytes,off_t offset) {
        auto tail=queues.at<unsigned>(p.sq_off.tail);
        unsigned next=__atomic_load_n(tail,__ATOMIC_RELAXED);
        unsigned index=next & *queues.at<unsigned>(p.sq_off.ring_mask);
        auto& sqe=entries.at<io_uring_sqe>(0)[index];
        sqe={};
        sqe.opcode=IORING_OP_READ; sqe.flags=IOSQE_ASYNC;
        sqe.fd=fd; sqe.off=offset; sqe.addr=reinterpret_cast<uintptr_t>(dest); sqe.len=bytes;
        queues.at<unsigned>(p.sq_off.array)[index]=index;
        __atomic_store_n(tail,next+1,__ATOMIC_RELEASE);
        long n;
        do { n=syscall(SYS_io_uring_enter,file.fd,1,0,0,nullptr,0); } while(n<0 && errno==EINTR);
        check(n,"submit read");
        if(n!=1) throw std::runtime_error("incomplete ring submission");
    }
    unsigned finish() {
        auto head=queues.at<unsigned>(p.cq_off.head);
        unsigned index=__atomic_load_n(head,__ATOMIC_RELAXED);
        while(index==__atomic_load_n(queues.at<unsigned>(p.cq_off.tail),__ATOMIC_ACQUIRE)) {
            long got=syscall(SYS_io_uring_enter,file.fd,0,1,IORING_ENTER_GETEVENTS,nullptr,0);
            if(got<0 && errno==EINTR) continue;
            check(got,"await read");
        }
        auto& entry=queues.at<io_uring_cqe>(p.cq_off.cqes)[index & *queues.at<unsigned>(p.cq_off.ring_mask)];
        int result=entry.res;
        __atomic_store_n(head,index+1,__ATOMIC_RELEASE);
        if(result<0) throw std::system_error(-result,std::generic_category(),"asynchronous IDX read");
        if(!result) throw std::runtime_error("early EOF");
        return unsigned(result);
    }
#else
public:
    IdxRing() { throw std::runtime_error("piped4 requires Linux"); }
    void submit(int,void*,unsigned,long) {}
    unsigned finish() { throw std::runtime_error("piped4 requires Linux"); }
#endif
};
