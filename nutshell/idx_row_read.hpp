#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

// Static file-order scatter list. Adjacent ranges with distinct content
// are coalesced only if they have consecutive addresses in the same plane.
class IdxRowRead {
    std::vector<iovec> segments_;
public:
    void layout(unsigned images,unsigned kept_rows,uint8_t* shared,uint8_t* private_rows) {
        bool previous=false;
        for(unsigned i=0;i<images;++i) for(unsigned row=0;row<28;++row) {
            const bool keep=row>=2 && row<=25 && (kept_rows==24 || (row-2)%3!=1);
            auto*& dest=keep?shared:private_rows;
            if(!segments_.empty() && keep==previous) segments_.back().iov_len+=28;
            else segments_.push_back({dest,28});
            previous=keep; dest+=28;
        }
    }
    size_t read_all(int fd,off_t pos,unsigned max_iov) const {
        size_t bytes=0,index=0,partial=0;
        while(index<segments_.size()) {
            const iovec& part=segments_[index];
            ssize_t n;
            if(partial)
                n=pread(fd,static_cast<uint8_t*>(part.iov_base)+partial,part.iov_len-partial,pos);
            else
                n=preadv(fd,segments_.data()+index,std::min<size_t>(max_iov,segments_.size()-index),pos);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) throw std::runtime_error("incomplete scatter IDX read");
            pos+=n; bytes+=size_t(n); partial+=size_t(n);
            while(index<segments_.size() && partial>=segments_[index].iov_len)
                partial-=segments_[index++].iov_len;
        }
        return bytes;
    }
};
