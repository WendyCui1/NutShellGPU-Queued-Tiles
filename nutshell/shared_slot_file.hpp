#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/memfd.h>
#include <sys/sendfile.h>
#include <sys/syscall.h>
#endif

// Optional empty MAP_SHARED receive arena. Only the I/O worker writes it.
// The mappings outlive the published slots, including error paths.
class SharedSlotFile {
    int fd_=-1;
    uint8_t* base_=nullptr;
    size_t stride_=0,bytes_=0;
    bool send_=false;
public:
    SharedSlotFile()=default;
    SharedSlotFile(const SharedSlotFile&)=delete;
    SharedSlotFile& operator=(const SharedSlotFile&)=delete;
    ~SharedSlotFile() {
        if(base_) munmap(base_,bytes_);
        if(fd_>=0) close(fd_);
    }
    void prepare(const char* method,unsigned slots,size_t capacity,unsigned page,bool touch) {
#ifdef __linux__
        if(std::strcmp(method,"pread")==0) send_=false;
        else if(std::strcmp(method,"sendfile")==0) send_=true;
        else throw std::runtime_error("unknown shared-slot transport");
        fd_=int(syscall(SYS_memfd_create,"funcsim-empty-slots",MFD_CLOEXEC));
        if(fd_<0) throw std::system_error(errno,std::generic_category(),"memfd_create slots");
        stride_=(capacity+page-1)&~size_t(page-1);
        bytes_=slots*stride_;
        if(ftruncate(fd_,off_t(bytes_))!=0) throw std::system_error(errno,std::generic_category(),"size empty slots");
        auto raw=mmap(nullptr,bytes_,PROT_READ|PROT_WRITE,MAP_SHARED,fd_,0);
        if(raw==MAP_FAILED) throw std::system_error(errno,std::generic_category(),"map empty slots");
        base_=static_cast<uint8_t*>(raw);
        if(touch) std::memset(base_,0,bytes_);
#else
        throw std::runtime_error("shared-slot transfer requires Linux");
#endif
    }
    uint8_t* slot(unsigned i) const {return base_?base_+i*stride_:nullptr;}
    bool use_sendfile() const {return send_;}
    const char* name() const {return base_?(send_?"sendfile":"pread"):"anonymous";}
    void receive(int source,off_t offset,uint8_t* dst,size_t size) {
#ifdef __linux__
        const auto out=dst-base_;
        if(out<0 || size_t(out)>bytes_ || size>bytes_-size_t(out)) throw std::runtime_error("shared slot outside arena");
        if(lseek(fd_,out,SEEK_SET)!=out) throw std::system_error(errno,std::generic_category(),"seek slot");
        while(size) {
            const auto got=sendfile(fd_,source,&offset,size);
            if(got<0 && errno==EINTR) continue;
            if(got<0) throw std::system_error(errno,std::generic_category(),"sendfile IDX");
            if(!got) throw std::runtime_error("truncated sendfile IDX");
            size-=size_t(got);
        }
#else
        throw std::runtime_error("sendfile requires Linux");
#endif
    }
};
