#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

enum class WindowIO { None, Plain, Matched, Pipe };

class IdxWindow {
    int pipe_fd[2]={-1,-1};
    WindowIO io;
    unsigned page_size;
public:
    IdxWindow(WindowIO method,unsigned max_bytes):io(method),page_size(0) {
        if(io==WindowIO::None) return;
        const long page=sysconf(_SC_PAGESIZE);
        if(page<=0 || page>65536 || (page & (page-1))) throw std::runtime_error("unsupported page size");
        page_size=static_cast<unsigned>(page);
        if(io!=WindowIO::Pipe) return;
#ifdef __linux__
        if(pipe2(pipe_fd,O_CLOEXEC)<0) throw std::runtime_error("cannot create input pipe");
        // A smaller granted pipe is valid; splice may return a partial chunk.
        (void)fcntl(pipe_fd[1],F_SETPIPE_SZ,std::min(max_bytes,1048576u));
#else
        throw std::runtime_error("splice transport requires Linux");
#endif
    }
    ~IdxWindow() {
        if(pipe_fd[0]>=0) close(pipe_fd[0]);
        if(pipe_fd[1]>=0) close(pipe_fd[1]);
    }
    IdxWindow(const IdxWindow&)=delete;
    IdxWindow& operator=(const IdxWindow&)=delete;
    bool enabled() const { return io!=WindowIO::None; }
    unsigned slack() const { return enabled()?page_size-1:0; }
    unsigned shift(uint8_t* base,off_t pos) const {
        if(io==WindowIO::Plain) return 0;
        return unsigned((uintptr_t(pos)-reinterpret_cast<uintptr_t>(base)) & (page_size-1));
    }
    void receive(int fd,off_t pos,uint8_t* dest,size_t size,size_t& transferred) {
        while(size) {
            ssize_t n;
#ifdef __linux__
            if(io==WindowIO::Pipe) {
                n=splice(fd,&pos,pipe_fd[1],nullptr,size,0);
                if(n<0 && errno==EINTR) continue;
                if(n<=0) throw std::runtime_error("incomplete IDX splice");
                size_t drained=0;
                while(drained<size_t(n)) {
                    const auto got=read(pipe_fd[0],dest+drained,size_t(n)-drained);
                    if(got<0 && errno==EINTR) continue;
                    if(got<=0) throw std::runtime_error("incomplete pipe read");
                    drained+=size_t(got);
                }
            } else
#endif
            {
                n=pread(fd,dest,size,pos);
                if(n<0 && errno==EINTR) continue;
                if(n<=0) throw std::runtime_error("incomplete IDX pread");
                pos+=n;
            }
            transferred+=size_t(n); dest+=n; size-=size_t(n);
        }
    }
};
