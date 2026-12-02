#pragma once
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

// One bounded pipe per queue slot. Both endpoints are nonblocking so an
// unexpected short splice cannot strand the other thread during unwinding.
class PipeSlot {
    int fd_[2]={-1,-1};
public:
    PipeSlot()=default;
    PipeSlot(const PipeSlot&)=delete;
    PipeSlot& operator=(const PipeSlot&)=delete;
    ~PipeSlot() {for(int fd:fd_) if(fd>=0) close(fd);}
    void create(size_t maximum,unsigned page) {
#ifdef __linux__
        if(pipe2(fd_,O_CLOEXEC|O_NONBLOCK)<0) throw std::system_error(errno,std::generic_category(),"create input pipe");
        // An unaligned first file page can occupy one additional pipe buffer.
        const int need=int(((maximum+page-1)/page+1)*page);
        const int capacity=fcntl(fd_[1],F_SETPIPE_SZ,need);
        if(capacity<need) throw std::runtime_error("insufficient input pipe capacity");
#else
        throw std::runtime_error("pipe slots require Linux");
#endif
    }
    void fill(int source,off_t offset,size_t size) {
#ifdef __linux__
        while(size) {
            const auto n=splice(source,&offset,fd_[1],nullptr,size,SPLICE_F_MOVE|SPLICE_F_NONBLOCK);
            if(n<0 && errno==EINTR) continue;
            if(n<0) throw std::system_error(errno,std::generic_category(),"splice source into input slot");
            if(!n) throw std::runtime_error("truncated input pipe source");
            size-=size_t(n);
        }
#else
        throw std::runtime_error("pipe slots require Linux");
#endif
    }
    void drain(uint8_t* dest,size_t size) {
        while(size) {
            const auto n=read(fd_[0],dest,size);
            if(n<0 && errno==EINTR) continue;
            if(n<0) throw std::system_error(errno,std::generic_category(),"drain published input pipe");
            if(!n) throw std::runtime_error("short published input pipe");
            dest+=n; size-=size_t(n);
        }
    }
};
