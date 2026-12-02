#include "mnist/io.hpp"
#include "runtime.hpp"
#include "tile_programs.hpp"
#include "idx_ring.hpp"
#include "idx_window.hpp"
#include "idx_prefetch.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <sys/uio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
namespace {
using namespace nut;
using Clock=std::chrono::steady_clock;
struct Layer {unsigned h,k,stride,ci,co;};
constexpr Layer network[]={{3,1,1,16,16},{1,1,1,144,32},{1,1,1,32,10}};
unsigned weight_words(Layer l){return l.k*l.k*(l.ci/4)*((l.co+15)/16*16)+2*l.co;}
// Compose adjacent affine convolutions, preserving position-dependent kernels
// and the contribution of the first bias at all nine valid spatial sites.
std::vector<float> fold_convolutions(const std::vector<float>& raw,unsigned positions=9,unsigned channels=32) {
    unsigned depth=positions*16;
    const float* w1=raw.data(), *b1=w1+256, *w2=b1+16, *b2=w2+depth*channels;
    std::vector<float> folded(depth*channels+channels+channels*10+10);
    float* bias=folded.data()+depth*channels;
    std::copy_n(b2,channels,bias);
    for(unsigned out=0;out<channels;++out) for(unsigned pos=0;pos<positions;++pos) {
        float* row=folded.data()+(out*positions+pos)*16;
        for(unsigned ch=0;ch<16;++ch) {
            float coeff=w2[(out*positions+pos)*16+ch];
            for(unsigned j=0;j<16;++j) row[j]+=coeff*w1[ch*16+j];
            bias[out]+=coeff*b1[ch];
        }
    }
    std::copy_n(b2+channels,10*channels+10,bias+channels);
    return folded;
}
std::vector<uint32_t> quantize(const std::vector<float>& raw,const std::vector<float>& scales,bool binary,bool linear,bool compact=false,unsigned hidden=64,float pixel_step=1.f/255) {
    std::vector<uint32_t> result;
    unsigned offset=0;float prev=pixel_step;
    if(binary) {
        // The table covers every possible 8-bit receptive field. Compute it
        // from convolution weights at request time, without image data.
        result.resize(512);
        auto* table=reinterpret_cast<uint8_t*>(result.data());
        for(unsigned c=0;c<8;++c) {
            const float* row=raw.data()+8*c;
            float peak=0;
            for(unsigned i=0;i<8;++i) peak=std::max(peak,std::abs(row[i]));
            const float ws=peak==0?1:peak/127;
            int q[8];
            for(unsigned i=0;i<8;++i) q[i]=int(std::nearbyint(row[i]/ws));
            for(unsigned pattern=0;pattern<256;++pattern) {
                int sum=0;
                for(unsigned i=0;i<8;++i) if(pattern&(1u<<i)) sum+=q[i];
                float v=float(sum)*(ws/scales[0])+raw[64+c]/scales[0];
                table[pattern*8+c]=uint8_t(std::nearbyint(std::clamp(v,0.f,255.f)));
            }
        }
        offset=72;prev=scales[0];
    }
    for(unsigned j=(binary || linear)?1:0;j<3;++j) {
        auto l=network[j];
        if(compact){l.ci=j==1?64:hidden;l.co=j==1?hidden:10;}
        const unsigned depth=l.k*l.k*l.ci, pad=(l.co+15)/16*16;
        const unsigned base=result.size(), end=base+weight_words(l);
        result.resize(end,0);
        auto* w=reinterpret_cast<uint8_t*>(result.data()+base);
        const float step=j==2?1:scales.at(linear?0:j);
        for(unsigned c=0;c<l.co;++c) {
            const float* row=raw.data()+offset+c*depth;
            float peak=0;
            for(unsigned i=0;i<depth;++i) peak=std::max(peak,std::abs(row[i]));
            const float ws=peak==0?1:peak/127;
            for(unsigned i=0;i<depth;++i) {
                unsigned logical=i;
                if(j==1 && !binary && !linear) logical=(i%16)*9+i/16;
                if(compact && j==1) {
                    const unsigned y=i/8,x=i%8;
                    logical=((y/4)*2+x/4)*16+(y%4)*4+x%4;
                }
                w[(i/4*pad+c)*4+i%4]=uint8_t(int8_t(std::nearbyint(row[logical]/ws)));
            }
            result[end-2*l.co+c]=bits(prev*ws/step);
            result[end-l.co+c]=bits(raw[offset+depth*l.co+c]/step);
        }
        offset+=(depth+1)*l.co;prev=step;
    }
    return result;
}
#include "compact32_pack.inc"
Program compile(unsigned group,unsigned& weights,bool mapped,bool binary,bool linear) {
    weights=binary?512:(linear?0:weight_words(network[0]));
    weights+=weight_words(network[1])+weight_words(network[2]);
    // With the first projection folded or tabulated, the other live array
    // holds only 32 output bytes per image. Logits can reuse the pooled input.
    const unsigned input=weights,pool=input+group*((linear || binary)?8:36),scratch=pool;
    // The raw input is dead once PoolPack4 has finished. Reuse it for conv1/FC1.
    const unsigned capacity=pool+group*36;
    TileProgram t("patch_lenet");
    t.emit(TileOp::Begin,0,capacity);
    t.dma(TileOp::ReadGlobal,1,0,weights,false);

    t.config(TileConfig::Groups,group);
    t.config(TileConfig::InputSide,28);
    if(binary) {
        t.config(TileConfig::ARowStride,0);
        t.config(TileConfig::IndexBase,384);
    }
    TileOp load=binary?TileOp::ReadBinaryPoolLut:(mapped?TileOp::HostReadPoolPatch:TileOp::ReadPoolPatch);
    t.dma(load,0,pool,196*group,true);
    unsigned src=pool, w=binary?512:0;
    for(unsigned i=(binary || linear)?1:0;i<3;++i) {
        const auto l=network[i]; unsigned dst=src==pool?input:scratch;
        t.config(TileConfig::GemmDepth,l.ci);t.config(TileConfig::Columns,l.co);
        t.config(TileConfig::InputSide,l.h);t.config(TileConfig::WindowSide,l.k);
        t.config(TileConfig::BKStride,l.stride);t.config(TileConfig::GemmDest,dst);
        t.emit(TileOp::StridedDot,i==2,src|(w<<16));src=dst;w+=weight_words(l);
    }
    t.dma(TileOp::WriteGlobal,2,src,group*10,true);
    return t.finish(3);
}
Program compile_compact(unsigned group,unsigned& weights,unsigned channels,TileOp loader,TileOp writeback) {
    const Layer hidden{1,1,1,64,channels},head{1,1,1,channels,10};
    weights=weight_words(hidden)+weight_words(head);
    const unsigned pooled=weights,activation=pooled+16*group;
    TileProgram t("pooled_linear_pair");
    t.emit(TileOp::Begin,0,writeback==TileOp::TwoLayerScores10?activation:activation+channels/4*group);
    t.dma(TileOp::ReadGlobal,1,0,weights,false);
    t.config(TileConfig::Groups,group);
    t.config(TileConfig::InputSide,28);
    t.dma(loader,0,pooled,(loader==TileOp::ReadPackedPool?98:196)*group,true);
    if(writeback==TileOp::TwoLayerScores10) {
        if(channels!=32) throw std::runtime_error("two-layer tile requires 32 hidden channels");
        t.emit(writeback,0,pooled);
        return t.finish(3);
    }
    t.config(TileConfig::InputSide,1);
    t.config(TileConfig::WindowSide,1);
    t.config(TileConfig::BKStride,1);
    t.config(TileConfig::GemmDepth,64);
    t.config(TileConfig::Columns,channels);
    t.config(TileConfig::GemmDest,activation);
    t.emit(TileOp::StridedDot,0,pooled);
    t.config(TileConfig::GemmDepth,channels);
    t.config(TileConfig::Columns,10);
    t.config(TileConfig::GemmDest,pooled);
    if(writeback==TileOp::ProjectScores10) {
        t.emit(writeback,0,activation|(weight_words(hidden)<<16));
    } else {
        t.emit(TileOp::StridedDot,1,activation|(weight_words(hidden)<<16));
        if(writeback==TileOp::ReturnScores10) t.emit(writeback,0,pooled);
        else t.dma(TileOp::WriteGlobal,2,pooled,10*group,true);
    }
    return t.finish(3);
}
// A single guest warp streams the request. QueuePool releases raw pixels after
// pooling; TwoLayerScores10 consumes the warp-local pool and writes its own rows.
unsigned positive(const char* value) {
    size_t end=0;const std::string s(value);
    auto v=std::stoul(s,&end);
    if(end!=s.size() || !v || v>4096) throw std::runtime_error("invalid launch shape");
    return unsigned(v);
}
Program compile_request(unsigned group,unsigned& weights,TileOp loader,unsigned rows_kept,bool row_dot,unsigned local_tail,unsigned local_tile,unsigned sum_bits,unsigned pool_banks,bool ready_banks) {
    weights=weight_words({1,1,1,64,32})+weight_words({1,1,1,32,10});
    const unsigned input_format=loader==TileOp::ReadPackedPool?5:rows_kept==24?3:rows_kept==16?4:loader==TileOp::ReadDilatedPool?0:(loader==TileOp::ReadQuantPool?1:2);
    unsigned format=row_dot?6+input_format:input_format;
    if(sum_bits) format=7+sum_bits;
    if(const char* policy=std::getenv("NUT_EDGE_POOL")) {
        if(format) throw std::runtime_error("edge approximation requires raw UINT8 input");
        if(std::string(policy)=="trim-outer") format=12;
        else if(std::string(policy)=="mid-edges") format=13;
        else throw std::runtime_error("unknown edge approximation");
    }
    if(const char* flag=std::getenv("NUT_BLANK_ROWS")) {
        const std::string policy=flag;
        if(!row_dot || (policy!="edge" && policy!="all")) throw std::runtime_error("unsupported blank-row policy");
        format|=policy=="edge"?32:64;
    }
    if(const char* flag=std::getenv("NUT_WIDE_POOL")) {
        const std::string tile=flag;
        if((tile!="1" && tile!="4" && tile!="8" && tile!="16") || (format>2 && format<6) || format>11)
            throw std::runtime_error("unsupported wide pool");
        format|=128;
        if(tile=="4") format|=32;
        if(tile=="8") format|=64;
        if(tile=="16") format|=96;
    }
    if(const char* center=std::getenv("NUT_CENTER_LOAD")) {
        if(std::strcmp(center,"1") || (format!=0 && format!=10)) throw std::runtime_error("center load requires raw UINT8 or 3-bit sum");
        format=128|(format==0?12:13);
    }
    if(const char* mode=std::getenv("NUT_MEAN_PAIR")) {
        if(format!=0 && format!=2) throw std::runtime_error("mean pair requires raw or pooled four-bit input");
        format=format==0?14:15;
        if(std::strcmp(mode,"exact")==0) format|=32;
        else if(std::strcmp(mode,"rounded")!=0) throw std::runtime_error("unknown mean pair rounding mode");
    }
    if(const char* width=std::getenv("NUT_MATRIX_POOL")) {
        if((format!=0 && format!=2) || (std::strcmp(width,"1") && std::strcmp(width,"2")))
            throw std::runtime_error("matrix pooling requires raw UINT8 or pooled UINT4");
        format=128|(format==0?14:15)|(width[0]=='2'?32:0);
    }
    TileProgram program("queued_mnist_request");
    const char* local_width=std::getenv("NUT_LOCAL_CHUNK");
    const unsigned scratch_rows=local_width?std::max(group,positive(local_width)):group;
    const unsigned bank_stride=scratch_rows*16+16;
    if(pool_banks && pool_banks>(TileMaxWords-weights)/bank_stride)
        throw std::runtime_error("feature banks exceed warp scratch capacity");

    if(local_width && (!std::getenv("NUT_BORROW_BATCHES") || scratch_rows>1280))
        throw std::runtime_error("invalid maximum for variable input ranges");
    program.emit(TileOp::Begin,0,weights+(pool_banks?pool_banks*bank_stride:scratch_rows*16));
    program.dma(TileOp::ReadGlobal,1,0,weights,false);
    if(local_width) {
        if(pool_banks) program.emit(TileOp::DrainPoolBanks,16|format,(weights+16)|(bank_stride<<16));
        else program.emit(TileOp::ProjectQueuedRanges,16|format,weights);
        return program.finish(3);
    }
    if(std::getenv("NUT_BORROW_BATCHES")) {
        for(unsigned first=0;first<10000;first+=group) {
            program.emit(TileOp::QueuePool,16|format,weights);
            program.emit(TileOp::TwoLayerScores10,0,weights);
        }
        return program.finish(3);
    }
    if(local_tile) {
        const unsigned prefix=10000-local_tail;
        const unsigned commands=(prefix+group-1)/group+(local_tail+local_tile-1)/local_tile;
        if(ready_banks) {
            for(unsigned i=0;i<2*commands;++i)
                program.emit(TileOp::ServePoolBank,16|format,(weights+16)|(bank_stride<<16));
            return program.finish(3);
        }
        if(pool_banks) {
            for(unsigned first=0;first<commands;first+=pool_banks) {
                const auto count=std::min(pool_banks,commands-first);
                for(unsigned bank=0;bank<count;++bank)
                    program.emit(TileOp::QueuePoolRecord,16|format,(weights+16+bank*bank_stride)|(group<<16));
                for(unsigned bank=0;bank<count;++bank)
                    program.emit(TileOp::ProjectPoolRecord,0,weights+16+bank*bank_stride);
            }
            return program.finish(3);
        }
        for(unsigned i=0;i<commands;++i) {
            program.emit(TileOp::QueuePool,16|format,weights);
            program.emit(TileOp::TwoLayerScores10,0,weights);
        }
        return program.finish(3);
    }
    unsigned configured_rows=0;
    auto emit_range=[&](unsigned begin,unsigned end) {
        for(unsigned first=begin;first<end;first+=group) {
            const unsigned rows=std::min(group,end-first);
            if(rows!=configured_rows) {
                program.config(TileConfig::Groups,rows);
                configured_rows=rows;
            }
            program.config(TileConfig::OutputRow,first);
            program.emit(TileOp::QueuePool,format,weights);
            program.emit(TileOp::TwoLayerScores10,0,weights);
        }
    };
    const unsigned prefix=10000-local_tail;
    emit_range(prefix,10000);
    emit_range(0,prefix);
    return program.finish(3);
}

// Process eight independent predictions together. Equal scores retain the
// first class, as in std::max_element on the finite logits produced here.
static void classify(const float* scores,uint8_t* classes,unsigned count) {
    unsigned n=0;
#if defined(__AVX512F__)
    for(;n<count;++n) {
        // Load exactly ten contiguous logits. The lowest matching bit preserves
        // the first class in a tie; calibrated integer inference yields finite logits.
        const auto row=_mm512_mask_loadu_ps(_mm512_set1_ps(-INFINITY),0x3ff,scores+n*10);
        const auto best=_mm512_set1_ps(_mm512_reduce_max_ps(row));
        const unsigned mask=_mm512_mask_cmp_ps_mask(0x3ff,row,best,_CMP_EQ_OQ);
        classes[n]=mask?uint8_t(__builtin_ctz(mask)):uint8_t(std::max_element(scores+n*10,scores+n*10+10)-(scores+n*10));
    }
#elif defined(__AVX2__)
    const auto offsets=_mm256_setr_epi32(0,10,20,30,40,50,60,70);
    for(;n+8<=count;n+=8) {
        const float* p=scores+n*10;
        auto best=_mm256_i32gather_ps(p,offsets,4);
        auto winner=_mm256_setzero_si256();
        for(int k=1;k<10;++k) {
            const auto val=_mm256_i32gather_ps(p+k,offsets,4);
            const auto gt=_mm256_cmp_ps(val,best,_CMP_GT_OQ);
            winner=_mm256_blendv_epi8(winner,_mm256_set1_epi32(k),_mm256_castps_si256(gt));
            best=_mm256_blendv_ps(best,val,gt);
        }
        const auto shorts=_mm_packs_epi32(_mm256_castsi256_si128(winner),_mm256_extracti128_si256(winner,1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(classes+n),_mm_packus_epi16(shorts,shorts));
    }
#endif
    for(;n<count;++n) classes[n]=std::max_element(scores+10*n,scores+10*n+10)-(scores+10*n);
}
struct Partition {
    Runtime rt;
    unsigned wn, kernel, input, weights, output;
    unsigned tail_group=0,tail_kernel=0;
    std::vector<iovec> pages;
    std::array<unsigned,2> slots{};
    std::array<uint8_t*,2> destinations{};
    std::unique_ptr<IdxRing> ring;
    bool stream_tile_enabled=false;
    bool direct_result=false;
    bool persistent_request=false;
    unsigned local_tile_size=0;
    bool prefer_remote_head=false;
    double read_ms=0, sim_ms=0, output_ms=0;
    unsigned launches=0;
    size_t read_bytes=0;
    unsigned image_bytes;
    unsigned window_batches;
    IdxWindow window;
    std::unique_ptr<IdxPrefetch> reader;
    uint8_t* window_base=nullptr;
    Partition(unsigned group,unsigned batch,bool mapped,bool binary,bool linear,bool compact,unsigned channels,TileOp loader,bool piped,unsigned stripe,TileOp writeback,WindowIO window_io,unsigned read_batches,unsigned reader_slots,bool timed_thread,bool persistent,unsigned rows_kept,bool row_dot,unsigned local_tail,unsigned local_tile,unsigned sum_bits,unsigned pool_banks,bool ready_banks) : rt([]{RuntimeOptions o; o.tile=true; return o;}()), image_bytes(loader==TileOp::ReadPackedPool?392:784),window_batches(read_batches),window(window_io,batch*image_bytes*read_batches) {
        direct_result=writeback!=TileOp::WriteGlobal;
        persistent_request=persistent;
        local_tile_size=local_tile;
        if(const char* policy=std::getenv("NUT_REMOTE_FIRST")) {
            if(!local_tile || std::string(policy)!="1") throw std::runtime_error("invalid first tile policy");
            prefer_remote_head=true;
        }
        if(persistent) kernel=rt.add(compile_request(group,wn,loader,rows_kept,row_dot,local_tail,local_tile,sum_bits,pool_banks,ready_banks));
        else kernel=rt.add(compact?compile_compact(group,wn,channels,loader,writeback):compile(group,wn,mapped,binary,linear));
        const unsigned tail=10000%batch;
        if(!persistent && compact && tail && tail<group && tail%16==0) {
            unsigned tail_weights=0;
            tail_kernel=rt.add(compile_compact(tail,tail_weights,channels,loader,writeback));
            if(tail_weights!=wn) throw std::runtime_error("tail weight layout");
            tail_group=tail;
        }
        const unsigned slot_span=reader_slots?IdxPrefetch::allocation_span(window.slack()+1):0;
        const unsigned slack=reader_slots?slot_span-1:window.slack();
        const unsigned window_size=batch*image_bytes*window_batches+slack+(reader_slots?16:0);
        const unsigned extra=reader_slots?(reader_slots-1)*(window_size+256):0;
        rt.reserve_linear(batch*(image_bytes*(piped?2:window_batches)+40)+wn*4+4096+slack+extra+(reader_slots?16:0));
        input=rt.buffer(window_size); weights=rt.buffer(wn*4); output=rt.buffer(batch*40);
        stream_tile_enabled=loader==TileOp::StreamPool8 || loader==TileOp::StreamPool4;
        if(stream_tile_enabled) rt.reserve_stream(stripe);
        if(window.enabled()) {
            auto spans=rt.mapped_pages(input,window_size);
            if(spans.size()!=1) throw std::runtime_error("window requires contiguous guest storage");
            window_base=spans[0].first;
        }
        if(reader_slots) {
            reader=std::make_unique<IdxPrefetch>(reader_slots,batch,window.slack()+1,timed_thread,rows_kept,image_bytes,local_tail,slot_span);
            reader->set_consume_rows(group);
            reader->bind(0,window_base,input);
            for(unsigned i=1;i<reader_slots;++i) {
                unsigned addr=rt.buffer(window_size);
                auto spans=rt.mapped_pages(addr,window_size);
                if(spans.size()!=1) throw std::runtime_error("reader needs contiguous simulated input");
                reader->bind(i,spans[0].first,addr);
            }
            reader->prepare();
        }
        if(piped) {
            slots={input,rt.buffer(batch*image_bytes)};
            for(unsigned i=0;i<slots.size();++i) {
                auto spans=rt.mapped_pages(slots[i],batch*image_bytes);
                if(spans.size()!=1) throw std::runtime_error("async input needs a contiguous guest span");
                destinations[i]=spans.front().first;
            }
            ring=std::make_unique<IdxRing>();
        }
        for(auto span:rt.mapped_pages(input,batch*image_bytes)) pages.push_back({span.first,span.second});
    }
    void read_batch(int fd,unsigned first,unsigned count,unsigned padded,bool sequential) {
        size_t remain=size_t(count)*image_bytes;
        off_t offset=16+off_t(first)*image_bytes;
        if(sequential && pages.size()==1) {
            if(remain>pages.front().iov_len) throw std::runtime_error("invalid guest input span");
            auto* dest=static_cast<uint8_t*>(pages.front().iov_base);
            while(remain) {
                const ssize_t n=read(fd,dest,remain);
                if(n<0 && errno==EINTR) continue;
                if(n<=0) throw std::runtime_error("incomplete sequential IDX read");
                remain-=size_t(n);
                dest+=n;
                read_bytes+=size_t(n);
            }
        } else {
            auto iov=pages;
            size_t used=0;
            while(remain) {
                iov[used].iov_len=std::min(iov[used].iov_len,remain);
                remain-=iov[used++].iov_len;
            }
            size_t index=0;
            while(index<used) {
                ssize_t n=preadv(fd,iov.data()+index,int(used-index),offset);
                if(n<0 && errno==EINTR) continue;
                if(n<=0) throw std::runtime_error("incomplete IDX read");
                offset+=n;read_bytes+=size_t(n);
                size_t filled=size_t(n);
                while(index<used && filled>=iov[index].iov_len) filled-=iov[index++].iov_len;
                if(filled) {
                    iov[index].iov_base=static_cast<uint8_t*>(iov[index].iov_base)+filled;
                    iov[index].iov_len-=filled;
                }
            }
        }
        if(padded>count) {
            size_t skipped=size_t(count)*image_bytes,left=size_t(padded-count)*image_bytes;
            for(auto page:pages) {
                if(skipped>=page.iov_len) { skipped-=page.iov_len; continue; }
                const auto n=std::min(left,page.iov_len-skipped);
                std::memset(static_cast<uint8_t*>(page.iov_base)+skipped,0,n);
                left-=n; skipped=0;
                if(!left) break;
            }
        }
    }
    void await_batch(int fd,unsigned slot,unsigned first,unsigned count,unsigned padded) {
        const unsigned bytes=count*image_bytes;
        unsigned done=0;
        while(done<bytes) {
            const unsigned received=ring->finish();
            if(received>bytes-done) throw std::runtime_error("oversized IDX read");
            done+=received;
            if(done<bytes)
                ring->submit(fd,destinations[slot]+done,bytes-done,16+off_t(first)*image_bytes+done);
        }
        read_bytes+=done;
        std::memset(destinations[slot]+done,0,(padded-count)*image_bytes);
    }
    void execute(int fd,const uint8_t* view,unsigned begin,unsigned end,unsigned batch,unsigned group,
                 const std::vector<uint32_t>& w,std::vector<float>& logits,std::vector<uint8_t>& classes,bool sequential,bool weights_resident=false) {
        if(!weights_resident) rt.upload(weights,w);
        auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
        if(persistent_request) {
            const unsigned prefix=reader->remote_end();
            unsigned next=prefix==end?begin:prefix;
            unsigned completed=0, remote_cursor=0, local_cursor=prefix;
            std::function<std::pair<unsigned,unsigned>()> choose;
            if(local_tile_size) choose=[&]() -> std::pair<unsigned,unsigned> {
                if(local_cursor<end && ((!prefer_remote_head && local_cursor==prefix) || remote_cursor==prefix || !reader->available(remote_cursor)))
                    return {local_cursor,std::min(local_tile_size,end-local_cursor)};
                if(remote_cursor<prefix) return {remote_cursor,std::min(group,prefix-remote_cursor)};
                throw std::runtime_error("empty request queue");
            };
            const bool borrowing=reader->borrow_limit()!=0;
            if(reader->local_chunk()) choose=[&] {return reader->choose_range();};
            else if(borrowing) choose=[&] {return reader->choose_batch(group);};
            std::function<unsigned(unsigned)> output_row;
            if(reader->reordered()) {
                if(!local_tile_size || reader->extent_rows()%local_tile_size)
                    throw std::runtime_error("ownership extent must contain whole local tiles");
                output_row=[&](unsigned logical) {return reader->file_row(logical);};
            }
            if(begin!=0 || end!=10000) throw std::runtime_error("compiled request range mismatch");
            rt.bind_input_queue([&](unsigned first,unsigned rows) {
                if(borrowing) {
                    rt.set_input_owner(reader->active_local());
                    return reader->batch_view(first,rows);
                }
                if(local_tile_size) {
                    const unsigned cursor=first<prefix?remote_cursor:local_cursor;
                    if(first!=cursor) throw std::runtime_error("reordered queue cursor mismatch");
                } else if(first!=next) throw std::runtime_error("non-sequential input queue access");
                return reader->view(first,rows);
            },[&](unsigned first,unsigned rows) {
                completed+=rows;
                if(borrowing) {reader->retire_batch(first);return;}
                next=first+rows;
                if(local_tile_size) {
                    if(first>=prefix) local_cursor=next;
                    else {
                        remote_cursor=next;
                        if(next==prefix || next%batch==0) reader->release(first);
                    }
                } else if(first>=prefix) {
                    if(next==end) next=begin;
                } else if(next==prefix || next%batch==0) reader->release(first);
                reader->prefetch_published(local_tile_size?remote_cursor:next);
            },reader->image_stride(),std::move(choose),[&] {
                return reader->local_chunk()?reader->front_ready():(remote_cursor<prefix && reader->available(remote_cursor));
            },std::move(output_row));
            rt.bind_result(logits.data(),classes.data(),end,end);
            const auto start=Clock::now();
            try {
                rt.run(kernel,{input,weights,output},{1,1,1},{32,1,1});
            } catch(...) {
                rt.bind_input_queue({},{});
                throw;
            }
            sim_ms=ms(start,Clock::now());
            rt.bind_input_queue({},{});
            const bool retired=reader->local_chunk()?reader->ranges_retired():borrowing?(reader->borrowed()+reader->front_done()==(end+batch-1)/batch):local_tile_size?(remote_cursor==prefix && local_cursor==end):(next==prefix);
            if(!retired || completed!=end-begin) throw std::runtime_error("incomplete input queue retirement");
            ++launches;
            return;
        }
        unsigned slot=0;
        unsigned window_begin=begin,window_end=begin,window_delta=0;
        if(ring) ring->submit(fd,destinations[slot],std::min(batch,end-begin)*image_bytes,16+off_t(begin)*image_bytes);
        for(unsigned first=begin;first<end;first+=batch) {
            const unsigned count=std::min(batch,end-first);
            const bool tail=tail_group && count==tail_group;
            const unsigned active_group=tail?tail_group:group;
            const unsigned padded=(count+active_group-1)/active_group*active_group;
            const auto start=Clock::now();
            unsigned input_base=ring?slots[slot]:input;
            if(reader) {
                input_base=reader->acquire(first,count,padded);
            } else if(window.enabled()) {
                if(first==window_end) {
                    window_begin=first;
                    window_end=first+std::min(end-first,window_batches*batch);
                    const off_t pos=16+off_t(first)*image_bytes;
                    window_delta=window.shift(window_base,pos);
                    window.receive(fd,pos,window_base+window_delta,(window_end-first)*image_bytes,read_bytes);
                }
                const unsigned delta=window_delta+(first-window_begin)*image_bytes;
                if(padded>count) std::memset(window_base+delta+count*image_bytes,0,(padded-count)*image_bytes);
                input_base+=delta;
            } else if(ring) {
                await_batch(fd,slot,first,count,padded);
                const unsigned next=first+count;
                if(next<end) ring->submit(fd,destinations[slot^1],std::min(batch,end-next)*image_bytes,16+off_t(next)*image_bytes);
            } else if(stream_tile_enabled) {
                rt.bind_stream(count*784,padded*784,[fd,first](uint64_t offset,uint8_t* target,size_t bytes) {
                    off_t pos=16+off_t(first)*784+offset;
                    while(bytes) {
                        ssize_t n=pread(fd,target,bytes,pos);
                        if(n<0 && errno==EINTR) continue;
                        if(n<=0) return false;
                        target+=n; pos+=n; bytes-=size_t(n);
                    }
                    return true;
                });
            } else if(view) rt.bind_host_dma(view+first*784,count*784,padded*784);
            else read_batch(fd,first,count,padded,sequential);
            if(direct_result) rt.bind_result(logits.data()+10*first,classes.data()+first,count,padded);
            const auto loaded=Clock::now();
            rt.run(tail?tail_kernel:kernel,{input_base,weights,output},{padded/active_group,1,1},{32,1,1});
            if(reader) reader->release(first);
            const auto ran=Clock::now();
            if(!direct_result) {
                rt.download_into(output,logits.data()+first*10,count*10);
                classify(logits.data()+first*10,classes.data()+first,count);
            }
            read_ms+=ms(start,loaded);sim_ms+=ms(loaded,ran);output_ms+=ms(ran,Clock::now());++launches;slot^=1;
        }
    }
};

}
#include "tools/formal_cpu.inc"

int main(int argc,char** argv) try {
    if(argc<5 || argc>9) throw std::runtime_error("usage: strided weights.raw calibration.json images.idx output_prefix [group] [batch] [read|map|binary|linear|compact|compact32|compact48|online4|map4|offline4|stream4|piped4|dma4|dma8|return4|return8|emit4|emit8|pool4|poolret4|coded4|avg4|plain8|plain4|window8|window4|pipe8|pipe4|tile8|tile4|reader8|reader4|cold8|cold4|readcode4|coldcode4|persist8|persist4|persistcode4|create8|createcode4|scatter24|scatter16|queuepacked4|dot8|dot4|dotcode4|sum2|sum3|sum4] [stripe_images_or_read_batches]");
    const unsigned group=argc>5?positive(argv[5]):64,batch=argc>6?positive(argv[6]):256;
    const std::string io=argc>=8?argv[7]:"read";
    const unsigned rows_kept=io=="scatter24"?24:(io=="scatter16"?16:28);
    const bool packed_file=io=="offline4" || io=="queuepacked4";
    const bool row_dot=io=="dot8" || io=="dot4" || io=="dotcode4";
    const unsigned sum_bits=(io=="sum2" || io=="sum3" || io=="sum4")?unsigned(io.back()-'0'):0;
    const bool persistent=sum_bits || row_dot || io=="queuepacked4" || rows_kept!=28 || io=="persist8" || io=="persist4" || io=="persistcode4" ||
                          io=="create8" || io=="createcode4";
    if((std::getenv("NUT_MAIN_READ_IMAGES") || std::getenv("NUT_LOCAL_PERIOD")) && !persistent) throw std::runtime_error("split requires a persistent queue");
    const bool reader_code=io=="dotcode4" || io=="persistcode4" || io=="createcode4" || io=="readcode4" || io=="coldcode4";
    const bool timed_reader=io=="create8" || io=="createcode4" || io=="cold8" || io=="cold4" || io=="coldcode4";
    const bool use_reader=persistent || timed_reader || reader_code || io=="reader8" || io=="reader4";
    const bool two_layer=use_reader || io=="tile8" || io=="tile4";
    WindowIO window_io=WindowIO::None;
    if(io=="plain8" || io=="plain4") window_io=WindowIO::Plain;
    if(two_layer || io=="window8" || io=="window4") window_io=WindowIO::Matched;
    if(io=="pipe8" || io=="pipe4") window_io=WindowIO::Pipe;
    const bool windowed=window_io!=WindowIO::None;
    const bool codes_only=reader_code || io=="coded4" || io=="avg4";
    const bool pooled_quant=codes_only || io=="pool4" || io=="poolret4";
    const bool project=windowed || codes_only || io=="poolret4" || io=="return8" || io=="return4";
    const bool emit=io=="emit8" || io=="emit4";
    const bool quantized_result=(rows_kept==28 && windowed && io.back()=='4') || io=="return4" || io=="emit4";
    const bool sequential=pooled_quant || io=="stream4" || quantized_result;
    if(!pooled_quant && !project && !emit && io!="read" && io!="map" && io!="binary" && io!="linear" && io!="compact" && io!="compact32" && io!="compact48" && io!="online4" && io!="map4" && io!="offline4" && io!="stream4" && io!="piped4" && io!="dma4" && io!="dma8") throw std::runtime_error("invalid input mode");
    const bool storage_dma=io=="dma4" || io=="dma8";
    const unsigned stripe=storage_dma && argc==9?positive(argv[8]):128;
    const unsigned reader_slots=use_reader?(argc==9?positive(argv[8]):2):0;
    const unsigned read_batches=windowed && !use_reader && argc==9?positive(argv[8]):1;
    if(read_batches>(10000u+batch-1)/batch) throw std::runtime_error("input window exceeds request");
    if(argc==9 && !storage_dma && !windowed) throw std::runtime_error("stripe requires a stream DMA mode");
    const bool q4=pooled_quant || quantized_result || io=="dma4" || io=="piped4" || io=="stream4" || io=="online4" || io=="map4" || io=="offline4";
    const bool mapped=io=="map" || io=="map4",binary=io=="binary",compact=io=="compact" || io=="compact32" || io=="compact48" || project || emit || storage_dma || q4,linear=io=="linear" || compact;
    const unsigned hidden=(io=="compact32" || project || emit || storage_dma || q4)?32:(io=="compact48"?48:64);
    if(group>(compact?(hidden==32?1280u:(hidden==48?1104u:896u)):256u) || (batch%group && !std::getenv("NUT_LOCAL_CHUNK"))) throw std::runtime_error("group exceeds scratch limit or does not divide batch");
    const auto blob=mnist::read_bytes(argv[1]);const size_t params=compact?(282+75*hidden):(binary?5042:5242);
    if(blob.size()!=params*4) throw std::runtime_error("model size");
    std::vector<float> weights(params);std::memcpy(weights.data(),blob.data(),blob.size());
    std::ifstream config(argv[2]);const auto meta=nlohmann::json::parse(config);
    if(mnist::sha256_bytes(blob)!=meta.at("model_sha256").get<std::string>()) throw std::runtime_error("model hash");
    const auto scales=meta.at("activation_steps").get<std::vector<float>>();
    if(scales.size()!=(linear?1u:2u) || !std::all_of(scales.begin(),scales.end(),[](float v){return v>0 && std::isfinite(v);}))
        throw std::runtime_error("calibration range");
    if(binary && meta.at("sum_threshold").get<int>()!=384) throw std::runtime_error("threshold mismatch");
    if(linear && meta.at("architecture")!=(compact?"stride_three_pair":"linear_conv_pair")) throw std::runtime_error("architecture mismatch");
    if(compact && meta.value("hidden_channels",64u)!=hidden) throw std::runtime_error("hidden width mismatch");
    const auto loader=io=="avg4"?TileOp::ReadAvgCode4:codes_only?TileOp::ReadPooledCode4:pooled_quant?TileOp::ReadPooledQuant4:io=="dma4"?TileOp::StreamPool4:io=="dma8"?TileOp::StreamPool8:packed_file?TileOp::ReadPackedPool:(io=="map4"?TileOp::HostQuantPool:(q4?TileOp::ReadQuantPool:TileOp::ReadDilatedPool));
    unsigned local_tail=0;
    if(const char* var=std::getenv("NUT_LOCAL_TAIL")) {
        local_tail=positive(var);
        if(!persistent || rows_kept!=28 || local_tail>4096) throw std::runtime_error("invalid suffix size");
    }
    unsigned local_tile=0;
    if(const char* var=std::getenv("NUT_LOCAL_TILE")) {
        local_tile=positive(var);
        if(!local_tail || local_tile>group) throw std::runtime_error("invalid local scheduling tile");
    }
    if(const char* var=std::getenv("NUT_TAIL_FETCH")) {
        const auto width=positive(var);
        if(!local_tile || width>local_tail || width%local_tile) throw std::runtime_error("tail read must cover complete local tiles");
    }
    if(const char* var=std::getenv("NUT_PUBLISH_ROWS")) {
        const auto head=positive(var);
        if(!local_tile || head>=batch || head%group) throw std::runtime_error("split head must cover complete guest groups");
    }
    if(std::getenv("NUT_EDGE_POOL") && !persistent) throw std::runtime_error("edge approximation requires queued input");
    if(std::getenv("NUT_MEAN_PAIR") && !persistent) throw std::runtime_error("mean pair requires a queue");
    if(std::getenv("NUT_LOCAL_CHUNK") && (!persistent || group>batch || !std::getenv("NUT_BORROW_BATCHES")))
        throw std::runtime_error("asymmetric ranges require whole producer batches");
    if(std::getenv("NUT_BORROW_BATCHES") && (!persistent || local_tail || (std::getenv("NUT_POOL_BANKS") && !std::getenv("NUT_LOCAL_CHUNK"))))
        throw std::runtime_error("dynamic batch ownership needs a dedicated scheduled queue");
    if(std::getenv("NUT_MATRIX_POOL") && !persistent) throw std::runtime_error("matrix pool needs queued input");
    if(std::getenv("NUT_CENTER_LOAD") && !persistent) throw std::runtime_error("center load requires queued input");
    unsigned pool_banks=0;
    if(const char* value=std::getenv("NUT_POOL_BANKS")) {
        pool_banks=positive(value);
        if(!persistent || (!local_tile && !std::getenv("NUT_LOCAL_CHUNK"))) throw std::runtime_error("pooled banks require a scheduled input queue");
    }
    const char* ready_value=std::getenv("NUT_BANK_READY");
    const bool ready_banks=ready_value!=nullptr;
    if(ready_banks && (!pool_banks || std::string(ready_value)!="1")) throw std::runtime_error("ready scheduling requires feature banks");
    const char* pack_policy=std::getenv("NUT_VECTOR_PACK");
    const bool vector_pack=pack_policy!=nullptr;
    if(vector_pack && (std::string(pack_policy)!="1" || !compact || hidden!=32 || !linear))
        throw std::runtime_error("vector pack requires the compact 32-channel model");
    if((std::getenv("NUT_SLOT_FILE") || std::getenv("NUT_PIPE_SLOTS")) && !persistent) throw std::runtime_error("shared slot backing requires persistent guest input views");
    Partition engine(group,batch,mapped,binary,linear,compact,hidden,loader,io=="piped4",stripe,
        two_layer?TileOp::TwoLayerScores10:project?TileOp::ProjectScores10:(emit?TileOp::ReturnScores10:TileOp::WriteGlobal),window_io,read_batches,reader_slots,timed_reader,persistent,rows_kept,row_dot,local_tail,local_tile,sum_bits,pool_banks,ready_banks);
    unsigned prefetch=0;
    if(const char* pf=std::getenv("NUT_POOL_PREFETCH")) {
        if(std::string(pf)!="0") prefetch=positive(pf);
        if(prefetch>128) throw std::runtime_error("pool prefetch exceeds 128 images");
    }
    if(const char* opt=std::getenv("NUT_SHORT_MATRIX")) {
        if(std::strcmp(opt,"1") || !two_layer) throw std::runtime_error("short matrix requires two-layer projection");
        engine.rt.enable_short_matrix();
    }
    const char* score_layout=std::getenv("NUT_SCORE_LAYOUT");
    if(score_layout) {
        if(!two_layer) throw std::runtime_error("compact scores require two-layer projections");
        if(std::strcmp(score_layout,"wave32")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Wave32);
        else if(std::strcmp(score_layout,"wave64")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Wave64);
        else if(std::strcmp(score_layout,"wave128")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Wave128);
        else if(std::strcmp(score_layout,"quad")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Quad);
        else if(std::strcmp(score_layout,"saturate")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Saturate);
        else if(std::strcmp(score_layout,"pipeline")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Pipeline);
        else if(std::strcmp(score_layout,"row")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Row);
        else if(std::strcmp(score_layout,"dense")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Dense);
        else if(std::strcmp(score_layout,"direct")==0) engine.rt.set_score_layout(ntisa::ScoreLayout::Direct);
        else throw std::runtime_error("unknown score layout");
    }
    const char* streams_opt=std::getenv("NUT_POOL_STREAMS");
    const char* lead_opt=std::getenv("NUT_POOL_LEAD");
    const char* step_opt=std::getenv("NUT_POOL_LINE_STEP");
    const unsigned streams=streams_opt?positive(streams_opt):1;
    const unsigned lead=lead_opt?positive(lead_opt):0;
    const unsigned step=step_opt?positive(step_opt):128;
    if((streams_opt || lead_opt || step_opt) && (!std::getenv("NUT_CENTER_LOAD") ||
       streams>16 || lead>128 || (step_opt && !lead) || step%64 || step>1024))
        throw std::runtime_error("unsupported access schedule for centered pooling");
    const char* owner=std::getenv("NUT_POOL_OWNER");
    if(owner) {
        if(!std::getenv("NUT_BORROW_BATCHES") || !std::getenv("NUT_CENTER_LOAD") ||
           (std::strcmp(owner,"compute") && std::strcmp(owner,"reader")))
            throw std::runtime_error("choose reader or compute for the borrowing pool");
        engine.rt.select_pool_owner(std::strcmp(owner,"compute")==0);
    }
    if(std::getenv("NUT_POOL_STORE")) engine.rt.pack_pool_output(unsigned(std::stoul(std::getenv("NUT_POOL_STORE"))));
    engine.rt.set_pool_streams(streams,lead,step);
    if(const char* tile=std::getenv("NUT_POOL_PROJECT")) {
        const unsigned size=positive(tile);
        if(!std::getenv("NUT_LOCAL_CHUNK") || !std::getenv("NUT_CENTER_LOAD") || (score_layout && std::strcmp(score_layout,"quad")) ||
           owner || lead || size>1280 || size%16)
            throw std::runtime_error("fused pool/project requires centered asymmetric input and a multiple of 16");
        engine.rt.set_pool_project(size);
    }
    engine.rt.set_pool_prefetch(prefetch);
    std::vector<float> logits(100000);std::vector<uint8_t> classes(10000);
    const bool reader_header=engine.reader && engine.reader->owns_header();
    const char* opener=std::getenv("NUT_READER_OPEN");
    const bool reader_open=opener!=nullptr;
    if(reader_open && (!persistent || !reader_header || packed_file ||
        (std::strcmp(opener,"early")!=0 && std::strcmp(opener,"late")!=0)))
        throw std::runtime_error("reader open needs a persistent original IDX queue with a combined header");
    if(const char* reference=std::getenv("NUT_FORMAL_REFERENCE")) {
        if(!reader_open || !vector_pack || io!="persist8" || !engine.reader ||
           !engine.reader->local_chunk() || !score_layout || (std::string(score_layout)!="pipeline" && std::string(score_layout)!="saturate" && std::string(score_layout)!="quad" && std::string(score_layout).find("wave")!=0))
            throw std::runtime_error("invalid frozen formal configuration");
        return formal_cpu(engine,argv[3],argv[4],reference,weights,scales[0],batch,group,logits,classes);
    }
    struct File { int fd=-1; ~File(){if(fd>=0) close(fd);} } file;
    struct stat st{};
    const auto start=Clock::now();
    if(reader_open) {
        engine.reader->start_path(argv[3],std::strcmp(opener,"late")==0);
    } else {
        file.fd=open(argv[3],O_RDONLY);
        uint8_t header[16];
        uint8_t expected[]={0,0,8,3,0,0,39,16,0,0,0,28,0,0,0,28};
        if(packed_file) std::memcpy(expected,"NQ4\x01",4);
        if(file.fd<0 || fstat(file.fd,&st) || st.st_size!=16+10000*engine.image_bytes ||
           (!reader_header && ((sequential ? read(file.fd,header,16) : pread(file.fd,header,16,0))!=16 ||
                                std::memcmp(header,expected,16))))
            throw std::runtime_error("invalid official IDX input");
        if(engine.reader) engine.reader->start(file.fd);
    }
#ifdef NUT_STAGE_CLOCK
    const auto opened=Clock::now();
#endif
    const float input_step=sum_bits?1.f/(4*((1u<<sum_bits)-1)):(codes_only?17.f/255:1.f/255);
    const auto packed=vector_pack?pack_compact32(weights,scales[0],input_step):linear?quantize(fold_convolutions(weights,compact?4:9,compact?hidden:32),scales,false,true,compact,hidden,input_step):quantize(weights,scales,binary,false);
#ifdef NUT_STAGE_CLOCK
    const auto ready=Clock::now();
#endif
    void* map=nullptr;
    if(mapped) {
        map=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,file.fd,0);
        if(map==MAP_FAILED) throw std::runtime_error("input mmap failed");
    }
    engine.execute(file.fd,map?static_cast<const uint8_t*>(map)+16:nullptr,0,10000,batch,group,packed,logits,classes,sequential);
#ifdef NUT_STAGE_CLOCK
    const auto computed=Clock::now();
#endif
    if(engine.reader) engine.read_bytes=engine.reader->finish();
    if(map && munmap(map,st.st_size)) throw std::runtime_error("input munmap failed");
    const auto stop=Clock::now();
    auto save=[&](const char* suffix,const void* ptr,size_t size){
        std::ofstream f(std::string(argv[4])+suffix,std::ios::binary);
        if(!f.write(static_cast<const char*>(ptr),size)) throw std::runtime_error("output write");
    };
    save(".classes",classes.data(),classes.size());save(".f32",logits.data(),logits.size()*4);
    std::cout<<nlohmann::json({{"backend","NutShellGPU NTAS1 FuncSim CPU"},{"group",group},{"batch",batch},{"images",10000},
#ifdef NUT_STAGE_CLOCK
        {"header_start_ms",std::chrono::duration<double,std::milli>(opened-start).count()},
        {"weight_pack_ms",std::chrono::duration<double,std::milli>(ready-opened).count()},
        {"engine_wall_ms",std::chrono::duration<double,std::milli>(computed-ready).count()},
        {"join_ms",std::chrono::duration<double,std::milli>(stop-computed).count()},
        {"input_view_ms",engine.rt.stage_ns()[0]*1e-6},{"pool_ms",engine.rt.stage_ns()[1]*1e-6},
        {"projection_ms",engine.rt.stage_ns()[2]*1e-6},
#endif
        {"warp_instructions",engine.rt.instructions()},{"contexts",1},{"workers",1},{"same_core_kernel_async_io",io=="piped4"},{"input_mode",io},{"stripe_images",storage_dma?stripe:0},{"read_batches",read_batches},{"main_pixel_bytes",use_reader?engine.reader->main_bytes():0},{"io_threads",use_reader?1:0},{"io_cpu",use_reader?engine.reader->cpu():-1},{"reader_creation_timed",timed_reader},{"reader_slots",reader_slots},{"ahead_batches",use_reader?engine.reader->ahead_batches():0},{"shared_pixel_bytes",10000u*(packed_file?392u:rows_kept*28u)},{"pool_prefetch",prefetch},{"demote",use_reader && engine.reader->demote()},
        {"matrix_pool_images",engine.rt.matrix_pool_images()},{"pool_owner",owner?owner:"both"},{"owner_pool_rows",engine.rt.owner_pool_rows()},{"pool_project_rows",engine.rt.pool_project_rows()},{"first_reader_rows",use_reader?engine.reader->first_reader_rows():0},{"local_reopened",use_reader && engine.reader->local_reopened()},{"balance_mode",std::getenv("NUT_READ_BALANCE")?std::getenv("NUT_READ_BALANCE"):"off"},{"balance_decisions",use_reader?engine.reader->balance_decisions():0},{"pool_streams",streams},{"pool_lead",lead},{"pool_line_step",step},{"local_chunk",use_reader?engine.reader->local_chunk():0},{"front_images",use_reader?engine.reader->front_images():0},{"score_layout",score_layout?score_layout:"original"},{"short_matrix_rows",engine.rt.short_matrix_rows()},{"center_load",std::getenv("NUT_CENTER_LOAD")!=nullptr},{"private_shift",use_reader?engine.reader->private_shift():0},{"borrow_reserve",use_reader?engine.reader->borrow_reserve():0},{"borrow_limit",use_reader?engine.reader->borrow_limit():0},{"borrowed_batches",use_reader?engine.reader->borrowed():0},{"front_batches",use_reader?engine.reader->front_done():0},{"first_local_image",use_reader && local_tail?engine.reader->file_row(engine.reader->remote_end()):10000},{"local_windows",use_reader?engine.reader->local_windows():0},{"split_reads",use_reader?engine.reader->split_reads():0},{"head_publications",use_reader?engine.reader->head_publications():0},
        {"early_pool_rows",use_reader?engine.reader->early_pool_rows():0},{"vector_pack",vector_pack},{"bank_ready",ready_banks},{"pool_banks",pool_banks},{"source_opener",reader_open?opener:"main"},{"reader_checked_header",reader_header},{"reader_pretouch",use_reader && engine.reader->pretouch()},
        {"pipe_main_bytes",use_reader?engine.reader->pipe_main_bytes():0},{"pipe_reader_bytes",use_reader?engine.reader->pipe_reader_bytes():0},
        {"slot_file",use_reader?engine.reader->slot_file_name():"anonymous"},{"file_transfer_bytes",use_reader?engine.reader->file_transfer_bytes():0},
        {"slot_span",use_reader?engine.reader->slot_span():0},{"read_groups",use_reader?engine.reader->read_groups():0},{"published_slots",use_reader?engine.reader->published_slots():0},{"reader_calls",use_reader?engine.reader->reader_calls():0},
        {"release_slots",use_reader?engine.reader->release_slots():0},{"release_hints",use_reader?engine.reader->release_hints():0},
        {"reader_service_ms",use_reader?engine.reader->read_ms():0},{"reader_slot_wait_ms",use_reader?engine.reader->slot_ms():0},{"actual_bytes",engine.read_bytes+engine.rt.bytes_consumed()},{"byte_sum",engine.rt.byte_sum()},{"read_ms",engine.read_ms},{"sim_ms",engine.sim_ms},{"output_ms",engine.output_ms},{"launches",engine.launches},{"elapsed_ms",std::chrono::duration<double,std::milli>(stop-start).count()}}).dump()<<'\n';
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
