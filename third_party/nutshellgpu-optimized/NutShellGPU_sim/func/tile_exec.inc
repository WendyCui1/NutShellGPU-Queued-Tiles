#include "quant_ops.inc"
#include "strided_ops.inc"
#include "score_output.inc"
#include "host_int8.inc"
#include "two_layer.inc"
#include "matrix_pool.inc"
#include "mean_pair.inc"
#include "block_gemm.inc"
// Functional implementation of the experimental NTAS1 tile opcode.
// All data operands live in simulated warp scratch or simulated global memory.
template<int Columns, int FixedK = 0>
static void tile_mma_row(float* dst, const float* a, const float* b,
                         unsigned reduction, unsigned b_stride, unsigned groups, unsigned group_stride) {
    const unsigned depth = FixedK ? FixedK : reduction;
#if defined(__AVX2__) && defined(__FMA__)
    if constexpr (Columns % 8 == 0) {
        __m256 acc[Columns / 8];
        for (unsigned v = 0; v < Columns / 8; ++v) acc[v] = _mm256_loadu_ps(dst + 8*v);
        for (unsigned g=0;g<groups;++g) {
        for (unsigned k = 0; k < depth; ++k) {
            const auto scalar = _mm256_set1_ps(a[g*depth+k]);
            for (unsigned v = 0; v < Columns / 8; ++v)
                acc[v] = _mm256_fmadd_ps(scalar, _mm256_loadu_ps(b + g*group_stride + k*b_stride + 8*v), acc[v]);
        }
        }
        for (unsigned v = 0; v < Columns / 8; ++v) _mm256_storeu_ps(dst + 8*v, acc[v]);
        return;
    }
#endif
    for (unsigned g=0;g<groups;++g)
    for (unsigned k = 0; k < depth; ++k)
        for (unsigned n = 0; n < Columns; ++n)
            dst[n] = std::fma(a[g*depth+k], b[g*group_stride+k*b_stride+n], dst[n]);
}

// Hoist the width decision outside the patch loops so small row copies
// compile to vector loads/stores without a libc call per window row.
template<unsigned FixedWidth>
static void pack_windows(const float* image,float* patch,unsigned channels,
                         unsigned side,unsigned window,unsigned width) {
    const unsigned out=FixedWidth?FixedWidth:width;
    for(unsigned c=0;c<channels;++c) for(unsigned ky=0;ky<window;++ky)
        for(unsigned kx=0;kx<window;++kx) for(unsigned y=0;y<out;++y) {
            std::memcpy(patch,image+(c*side+y+ky)*side+kx,out*sizeof(float));
            patch+=out;
        }
}

int FuncSim::execute_tile(WarpState& w, const Inst& ins, uint32_t mask) {
    if (mask != UINT32_MAX || ins.m != 0) return ERR_BAD_ENCODING;
    auto& t = w.tile;
    const auto op = static_cast<TileOp>(ins.x);
    const uint32_t imm = uint32_t(ins.imm32);
    if (op == TileOp::Begin) {
        if (!imm || imm > TileMaxWords) return ERR_BAD_ENCODING;
        t.words.assign(imm + TileMaxRows*TileMaxColumns, 0.f);
        t.capacity = imm;
        t.rows = t.cols = 0;
        t.pooled=t.bank_head=t.bank_count=t.bank_layout=0;
        t.cfg.fill(0);
        t.cfg[static_cast<unsigned>(TileConfig::Groups)]=1;
        return ERR_OK;
    }
    if (!t.capacity) return ERR_BAD_ENCODING;
    if (op == TileOp::Config) {
        if (ins.d >= t.cfg.size()) return ERR_BAD_ENCODING;
        t.cfg[ins.d] = imm;
        return ERR_OK;
    }
    auto cfg = [&](TileConfig c) {return t.cfg[static_cast<size_t>(c)];};
    auto inside = [&](uint32_t base, uint64_t words) {return base <= t.capacity && words <= t.capacity-base;};
    float* mem = t.words.data();
    float* acc = mem + t.capacity;
    const uint32_t a = imm & 65535, b = imm >> 16;
    auto overlap=[](unsigned x,uint64_t nx,unsigned y,uint64_t ny) {
        return uint64_t(x)<uint64_t(y)+ny && uint64_t(y)<uint64_t(x)+nx;
    };
    if(op==TileOp::ProjectQueuedRanges) {
        if(!(ins.d&16) || !queue_region || !result_rows || grid_x!=1) return ERR_BAD_ENCODING;
        if(pool_project_tile) {
            const unsigned format=ins.d&15;
            if((format!=12 && format!=13) || ins.d!=(128|16|format) || !queue_consumed ||
               !queue_input || queue_image_bytes!=784 || !result_logits || !result_classes ||
               grid_y!=1 || grid_z!=1 || block_x!=32 || block_y!=1 || block_z!=1 ||
               b!=0 || !inside(b,724) || (score_layout!=ScoreLayout::Original && score_layout!=ScoreLayout::Quad))
                return ERR_BAD_ENCODING;
            unsigned remaining=result_rows;
            while(remaining) {
                const auto region=queue_region();
                const unsigned first=region.first,rows=region.second;
                if(!rows || rows>1280 || rows>remaining || first>result_rows ||
                   rows>result_rows-first || !inside(a,16u*rows) || overlap(a,16u*rows,b,724))
                    return ERR_ADDR_OUT_OF_RANGE;
                const unsigned dest=queue_output_row?queue_output_row(first):first;
                if(dest>result_rows || rows>result_rows-dest || dest>result_padded_rows ||
                   rows>result_padded_rows-dest) return ERR_ADDR_OUT_OF_RANGE;
                t.cfg[static_cast<unsigned>(TileConfig::OutputRow)]=dest;
                t.cfg[static_cast<unsigned>(TileConfig::Groups)]=rows;
                const auto* pixels=queue_input(first,rows);
                if(!pixels) return ERR_ADDR_OUT_OF_RANGE;
                PoolFeeder feeder{pixels,reinterpret_cast<uint8_t*>(mem+a),pool_project_tile,format==13,pack_pool_store,pool_streams};
                short_matrix_rows+=project_from_pixels(feeder,mem+b,result_logits+10*dest,
                                                     result_classes+dest,rows,short_matrix_enabled,score_layout);
                queue_consumed(first,rows);
                pool_project_rows+=rows;
                remaining-=rows;
            }
            return ERR_OK;
        }
        Inst pool=ins,project=ins;
        pool.x=static_cast<uint8_t>(TileOp::QueuePool);
        project.x=static_cast<uint8_t>(TileOp::TwoLayerScores10); project.d=0;
        size_t remaining=result_rows;
        while(remaining) {
            int status=execute_tile(w,pool,mask);
            if(status!=ERR_OK) return status;
            const unsigned count=cfg(TileConfig::Groups);
            if(!count || count>remaining) return ERR_ADDR_OUT_OF_RANGE;
            status=execute_tile(w,project,mask);
            if(status!=ERR_OK) return status;
            remaining-=count;
        }
        return ERR_OK;
    }
    if(op==TileOp::DrainPoolBanks) {
        if(!queue_region || !result_rows || t.pooled || t.bank_count) return ERR_BAD_ENCODING;
        Inst service=ins;
        service.x=static_cast<uint8_t>(TileOp::ServePoolBank);
        do {
            const int status=execute_tile(w,service,mask);
            if(status!=ERR_OK || t.pooled>result_rows) return status==ERR_OK?ERR_ADDR_OUT_OF_RANGE:status;
        } while(t.pooled<result_rows || t.bank_count);
        return ERR_OK;
    }
    if(op==TileOp::ServePoolBank) {
        // a = first bank's feature address, b = stride in scratch words.
        if(a<16 || a>t.capacity || b<=16 || b%16 || !(ins.d&16) ||
           !queue_ready || !queue_region || grid_x!=1 || (t.bank_layout && t.bank_layout!=imm))
            return ERR_BAD_ENCODING;
        const unsigned banks=(t.capacity-a+16)/b;
        if(!banks || (t.capacity-a+16)%b) return ERR_ADDR_OUT_OF_RANGE;
        t.bank_layout=imm;
        const bool collect=t.pooled<result_rows && t.bank_count<banks &&
                           (!t.bank_count || queue_ready());
        if(!collect && !t.bank_count) return ERR_BAD_ENCODING;
        const unsigned index=collect?(t.bank_head+t.bank_count)%banks:t.bank_head;
        Inst sub=ins;
        sub.x=static_cast<uint8_t>(collect?TileOp::QueuePoolRecord:TileOp::ProjectPoolRecord);
        sub.imm32=int32_t((a+b*index) | (collect?((b/16-1)<<16):0));
        if(!collect) sub.d=0;
        const int error=execute_tile(w,sub,mask);
        if(error!=ERR_OK) return error;
        if(collect) {
            t.pooled+=cfg(TileConfig::Groups);
            ++t.bank_count;
        } else {
            t.bank_head=(t.bank_head+1)%banks;
            --t.bank_count;
        }
        return ERR_OK;
    }
    if(op==TileOp::QueuePool || op==TileOp::QueuePoolRecord) {
        const bool record=op==TileOp::QueuePoolRecord;
        const unsigned dst=record?a:imm;
        if(record && dst<2) return ERR_ADDR_OUT_OF_RANGE;
        const unsigned format=ins.d&15;
        const bool scheduled=(ins.d&16)!=0;
        const bool wide=(ins.d&128)!=0;
        const unsigned schedule=(ins.d>>5)&3;
        const unsigned blank=wide || format>=14?0:schedule;
        const unsigned image_tile=wide && schedule?(2u<<schedule):1u;
        if(wide && ((format>2 && format<6) || ((format==12 || format==13) && schedule))) return ERR_BAD_ENCODING;
        if(blank>2 || (blank && (format<6 || format>8)) || (format>=14 && schedule>1) || !queue_input || !queue_consumed || grid_x!=1 || grid_y!=1 || grid_z!=1 ||
           block_x!=32 || block_y!=1 || block_z!=1 || (scheduled && !queue_region))
            return ERR_BAD_ENCODING;
        unsigned first=cfg(TileConfig::OutputRow), rows=cfg(TileConfig::Groups);
        if(scheduled) {
            const auto region=queue_region();
            first=region.first;
            rows=region.second;
        }
        const unsigned expected=format==5?392:format==3?672:(format==4?448:784);
        if(queue_image_bytes!=expected || !rows || rows>1280) return ERR_BAD_ENCODING;
        if((record && (!b || rows>b)) || first>result_rows || rows>result_rows-first || !inside(dst,rows*16))
            return ERR_ADDR_OUT_OF_RANGE;
        const unsigned output_first=queue_output_row?queue_output_row(first):first;
        if(output_first>result_rows || rows>result_rows-output_first) return ERR_ADDR_OUT_OF_RANGE;
        if(scheduled) {
            t.cfg[static_cast<unsigned>(TileConfig::OutputRow)]=output_first;
            t.cfg[static_cast<unsigned>(TileConfig::Groups)]=rows;
        }
#ifdef NUT_STAGE_CLOCK
        const auto awaiting=std::chrono::steady_clock::now();
#endif
        const auto* pixels=queue_input(first,rows);
#ifdef NUT_STAGE_CLOCK
        const auto arrived=std::chrono::steady_clock::now();
        queue_stage_ns[0]+=std::chrono::duration_cast<std::chrono::nanoseconds>(arrived-awaiting).count();
#endif
        if(!pixels) return ERR_ADDR_OUT_OF_RANGE;
        auto* features=reinterpret_cast<uint8_t*>(mem+dst);
        if(wide && format>=14) {
            matrix_pool_images+=format==14?matrix_pool_or_scalar<false>(pixels,features,rows,schedule==1):
                                           matrix_pool_or_scalar<true>(pixels,features,rows,schedule==1);
        } else if(format>=14) {
            if(format==14 && schedule==0) pool_mean_pairs<false,false>(pixels,features,rows);
            else if(format==14) pool_mean_pairs<true,false>(pixels,features,rows);
            else if(schedule==0) pool_mean_pairs<false,true>(pixels,features,rows);
            else pool_mean_pairs<true,true>(pixels,features,rows);
        } else if(wide) {
            if(format==12 || format==13) {
                bool tuned=true;
                if(pool_owner!=PoolOwner::Both) {
                    tuned=(pool_owner==PoolOwner::Compute)==queue_source_is_compute;
                    if(tuned) owner_pool_rows+=rows;
                }
                const unsigned streams=tuned?pool_streams:1, lead=tuned?pool_lead:0;
                if(format==12 && pack_pool_store==4) wide_pool<8,true,false,false,true,true,true,2>(pixels,features,rows,1,streams);
                else if(format==12 && pack_pool_store==3) wide_pool<8,true,false,false,true,true,true,1>(pixels,features,rows,1,streams);
                else if(format==12 && pack_pool_store==2) wide_pool<8,true,false,false,true,true,true>(pixels,features,rows,1,streams);
                else if(format==12 && pack_pool_store) wide_pool<8,true,false,false,true,true>(pixels,features,rows,1,streams);
                else if(format==12) wide_pool<8,true,false,false,true>(pixels,features,rows,1,streams,lead,pool_line_step);
                else wide_pool<3,false,false,false,true>(pixels,features,rows,1,streams,lead,pool_line_step);
            }
            else if(format==0 || format==6) wide_pool<8,true>(pixels,features,rows,image_tile);
            else if(format==1 || format==7) wide_pool<4,false,false,true>(pixels,features,rows,image_tile);
            else if(format==2 || format==8) wide_pool<8,false,true>(pixels,features,rows,image_tile);
            else if(format==9) wide_pool<2>(pixels,features,rows,image_tile);
            else if(format==10) wide_pool<3>(pixels,features,rows,image_tile);
            else wide_pool<4>(pixels,features,rows,image_tile);
        } else if(blank) {
            auto run=[&](auto policy) {
                constexpr unsigned P=decltype(policy)::value;
                if(format==6) row_dot_pool<false,false,P>(pixels,features,rows);
                else if(format==7) row_dot_pool<true,false,P>(pixels,features,rows);
                else row_dot_pool<false,true,P>(pixels,features,rows);
            };
            if(blank==1) run(std::integral_constant<unsigned,1>{});
            else run(std::integral_constant<unsigned,2>{});
        } else if(format==0) dilated_pool8(pixels,features,rows);
        else if(format==1) quant_pool4<false>(pixels,features,rows);
        else if(format==2) dilated_pool8<true,true>(pixels,features,rows);
        else if(format==3) dilated_pool8<false,false,false,24>(pixels,features,rows);
        else if(format==6) row_dot_pool<false,false>(pixels,features,rows);
        else if(format==7) row_dot_pool<true,false>(pixels,features,rows);
        else if(format==8) row_dot_pool<false,true>(pixels,features,rows);
        else if(format==9) row_dot_pool<false,false,0,2>(pixels,features,rows);
        else if(format==10) row_dot_pool<false,false,0,3>(pixels,features,rows);
        else if(format==11) row_dot_pool<false,false,0,4>(pixels,features,rows);
        else if(format==12) dilated_pool8<false,false,false,28,1>(pixels,features,rows);
        else if(format==13) dilated_pool8<false,false,false,28,2>(pixels,features,rows);
        else if(format==5) quant_pool4<true>(pixels,features,rows);
        else dilated_pool8<false,false,false,16>(pixels,features,rows);
#ifdef NUT_STAGE_CLOCK
        queue_stage_ns[1]+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-arrived).count();
#endif
        if(record) {
            const uint32_t descriptor[2]={output_first,rows};
            std::memcpy(mem+dst-2,descriptor,sizeof(descriptor));
        }
        queue_consumed(first,rows);
        return ERR_OK;
    }
    if(op==TileOp::ReturnScores10 || op==TileOp::ProjectScores10 || op==TileOp::TwoLayerScores10 || op==TileOp::ProjectPoolRecord) {
        uint32_t first=cfg(TileConfig::OutputRow), rows=cfg(TileConfig::Groups);
        if(op==TileOp::ProjectPoolRecord) {
            if(grid_x!=1 || a<2 || !inside(a-2,2)) return ERR_BAD_ENCODING;
            uint32_t descriptor[2];
            std::memcpy(descriptor,mem+a-2,sizeof(descriptor));
            first=descriptor[0]; rows=descriptor[1];
        }
        if(!result_logits || !result_classes || !rows || rows>1280 || ins.d ||
           grid_y!=1 || grid_z!=1 || block_x!=32 || block_y!=1 || block_z!=1)
            return ERR_BAD_ENCODING;
        const uint64_t start=uint64_t(first)+uint64_t(w.ctaid_x)*rows;
        if(start>result_padded_rows || rows>result_padded_rows-start) return ERR_ADDR_OUT_OF_RANGE;
        const unsigned valid=start<result_rows?unsigned(std::min<uint64_t>(rows,result_rows-start)):0;
        if(op==TileOp::TwoLayerScores10 || op==TileOp::ProjectPoolRecord) {
            // a: 64 byte features per image; b: packed 64x32 and 32x10
            // signed weights followed by per-channel scales and biases in each layer.
            if(!inside(a,16u*rows) || !inside(b,576+148)) return ERR_ADDR_OUT_OF_RANGE;
#ifdef NUT_STAGE_CLOCK
            const auto projecting=std::chrono::steady_clock::now();
#endif
            if(valid) short_matrix_rows+=two_layer_scores(reinterpret_cast<const uint8_t*>(mem+a),mem+b,
                                       result_logits+10*start,result_classes+start,valid,short_matrix_enabled,score_layout);
#ifdef NUT_STAGE_CLOCK
            queue_stage_ns[2]+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-projecting).count();
#endif
            return ERR_OK;
        }
        if(op==TileOp::ReturnScores10) {
            if(!inside(imm,10u*rows)) return ERR_ADDR_OUT_OF_RANGE;
            if(valid) return_scores10(mem+imm,result_logits+10*start,result_classes+start,valid);
            return ERR_OK;
        }
        // Packed 32x10 signed weights followed by ten scales and ten biases.
        if(cfg(TileConfig::GemmDepth)!=32 || cfg(TileConfig::Columns)!=10) return ERR_BAD_ENCODING;
        if(!inside(a,rows*8) || !inside(b,128+20)) return ERR_ADDR_OUT_OF_RANGE;
        if(!valid) return ERR_OK;
        auto* x=reinterpret_cast<const uint8_t*>(mem+a);
        auto* weight=reinterpret_cast<const uint8_t*>(mem+b);
        const float *scale=mem+b+128, *bias=scale+10;
        auto* logits=result_logits+10*start;
        auto* labels=result_classes+start;
#if defined(__linux__) && defined(__x86_64__) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
        const unsigned full=host_matrix_tiles()?valid/16*16:0;
        if(full) matrix_dot<32,10,true,true>(x,weight,scale,bias,reinterpret_cast<uint8_t*>(logits),full,labels);
#else
        const unsigned full=0;
#endif
        if(full<valid) {
            stride_scalar(x+full*32,weight,scale,bias,reinterpret_cast<uint8_t*>(logits+10*full),
                          valid-full,1,1,1,32,10,true);
            for(unsigned i=full;i<valid;++i) {
                const auto* row=logits+10*i;
                labels[i]=uint8_t(std::max_element(row,row+10)-row);
            }
        }
        return ERR_OK;
    }
    if(op==TileOp::PoolPatch16) {
        const unsigned group=cfg(TileConfig::Groups),side=cfg(TileConfig::InputSide),dst=cfg(TileConfig::GemmDest);
        if(!group || group>64 || side!=28 || ins.d || b) return ERR_BAD_ENCODING;
        const unsigned xn=group*196,yn=group*36;
        if(!inside(a,xn) || !inside(dst,yn) || overlap(a,xn,dst,yn)) return ERR_ADDR_OUT_OF_RANGE;
        pool_patch16(reinterpret_cast<const uint8_t*>(mem+a),reinterpret_cast<uint8_t*>(mem+dst),group);
        return ERR_OK;
    }
    if(op==TileOp::PoolPack4 || op==TileOp::StridedDot) {
        const unsigned images=cfg(TileConfig::Groups), h=cfg(TileConfig::InputSide), dst=cfg(TileConfig::GemmDest);
        const unsigned depth=cfg(TileConfig::GemmDepth),columns=cfg(TileConfig::Columns);
        const bool compact_dot=op==TileOp::StridedDot && h==1 &&
                    ((depth==64 && (columns==64 || columns==48 || columns==32 || columns==10)) || ((depth==32 || depth==48) && columns==10));
        if(!images || images>(compact_dot?1280u:(op==TileOp::StridedDot?256u:64u)) || !h || h>64) return ERR_BAD_ENCODING;
        if(op==TileOp::PoolPack4) {
            if(h%4 || ins.d || b) return ERR_BAD_ENCODING;
            const unsigned xn=images*h*h/4, yn=xn/4;
            if(!inside(a,xn) || !inside(dst,yn) || overlap(a,xn,dst,yn)) return ERR_ADDR_OUT_OF_RANGE;
            pool_pack4(reinterpret_cast<const uint8_t*>(mem+a),reinterpret_cast<uint8_t*>(mem+dst),h,images);
            return ERR_OK;
        }
        const unsigned ci=cfg(TileConfig::GemmDepth),co=cfg(TileConfig::Columns),k=cfg(TileConfig::WindowSide);
        const unsigned stride=cfg(TileConfig::BKStride);
        if(!ci || ci%4 || ci>512 || !co || co>128 || !k || k>7 || h<k || !stride || stride>8 || ins.d>1)
            return ERR_BAD_ENCODING;
        const unsigned o=(h-k)/stride+1, pad=(co+15)/16*16;
        const unsigned wn=k*k*(ci/4)*pad, xn=images*h*h*(ci/4);
        const unsigned yn=(uint64_t(images)*o*o*co*(ins.d?4:1)+3)/4;
        if(!inside(a,xn) || !inside(b,wn+2*co) || !inside(dst,yn) ||
           overlap(a,xn,dst,yn) || overlap(b,wn+2*co,dst,yn)) return ERR_ADDR_OUT_OF_RANGE;
        auto* x=reinterpret_cast<const uint8_t*>(mem+a);
        auto* weight=reinterpret_cast<const uint8_t*>(mem+b);
        auto* out=reinterpret_cast<uint8_t*>(mem+dst);
        const float *scale=mem+b+wn,*bias=scale+co;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
#if defined(__linux__) && defined(__x86_64__)
        if(k==1 && stride==1 && ci==16 && co==16 && !ins.d) {
            register_dot16(x,weight,scale,bias,out,images*h*h);return ERR_OK;
        }
        if(k==1 && stride==1 && (images*h*h)%16==0 && host_matrix_tiles()) {
            const unsigned rows=images*h*h;
            if(ci==64 && co==64 && !ins.d) {matrix_64<64>(x,weight,scale,bias,out,rows); return ERR_OK;}
            if(ci==64 && co==48 && !ins.d) {matrix_64<48>(x,weight,scale,bias,out,rows); return ERR_OK;}
            if(ci==48 && co==10 && ins.d) {matrix_dot<48,10,true>(x,weight,scale,bias,out,rows); return ERR_OK;}
            if(ci==64 && co==32 && !ins.d) {matrix_64<32>(x,weight,scale,bias,out,rows); return ERR_OK;}
            if(ci==64 && co==10 && ins.d) {matrix_dot<64,10,true>(x,weight,scale,bias,out,rows); return ERR_OK;}
            if(ci==144 && co==32 && !ins.d) {matrix_144x32(x,weight,scale,bias,out,rows); return ERR_OK;}
            if(ci==16 && co==16 && !ins.d) {matrix_dot<16,16,false>(x,weight,scale,bias,out,rows); return ERR_OK;}
            if(ci==32 && co==10 && ins.d) {matrix_dot<32,10,true>(x,weight,scale,bias,out,rows); return ERR_OK;}
        }
#endif
        if(h==3 && k==1 && stride==1 && ci==16 && co==16 && !ins.d)
            stride_vnni<3,1,1,16,16,false>(x,weight,scale,bias,out,images);
        else if(h==7 && k==1 && stride==1 && ci==4 && co==8 && !ins.d)
            stride_vnni<7,1,1,4,8,false>(x,weight,scale,bias,out,images);
        else if(h==7 && k==3 && stride==2 && ci==8 && co==16 && !ins.d)
            stride_vnni<7,3,2,8,16,false>(x,weight,scale,bias,out,images);
        else if(h==1 && k==1 && stride==1 && ci==144 && co==32 && !ins.d)
            stride_vnni<1,1,1,144,32,false>(x,weight,scale,bias,out,images);
        else if(h==1 && k==1 && stride==1 && ci==32 && co==10 && ins.d)
            stride_vnni<1,1,1,32,10,true>(x,weight,scale,bias,out,images);
        else
#endif
        stride_scalar(x,weight,scale,bias,out,images,h,k,stride,ci,co,ins.d);
        return ERR_OK;
    }
    if(op==TileOp::QConvPool || op==TileOp::QDense) {
        const unsigned depth=cfg(TileConfig::GemmDepth), co=cfg(TileConfig::Columns);
        const unsigned dst=cfg(TileConfig::GemmDest), h=cfg(TileConfig::InputSide), k=cfg(TileConfig::WindowSide);
        const bool conv=op==TileOp::QConvPool;
        if(!depth || depth>1024 || !co || co>128 || ins.d>(conv?0u:1u)) return ERR_BAD_ENCODING;
        if(conv && (!k || k>7 || h<k || h>32 || (h-k+1)%2 || depth>32)) return ERR_BAD_ENCODING;
        const unsigned side=conv?(h-k+1)/2:1;
        auto words=[](unsigned n) { return (n+3)/4; };
        const unsigned wn=conv?depth*k*((k+3)/4)*co:words(depth*co);
        const unsigned xn=words(conv?h*h*depth:depth);
        const unsigned yn=ins.d?co:words(co*side*side);
        if(!inside(a,xn) || !inside(b,wn+2*co) || !inside(dst,yn) ||
           overlap(dst,yn,a,xn) || overlap(dst,yn,b,wn+2*co)) return ERR_ADDR_OUT_OF_RANGE;
        const auto* x=reinterpret_cast<const uint8_t*>(mem+a);
        const auto* w=reinterpret_cast<const uint8_t*>(mem+b);
        auto* y=reinterpret_cast<uint8_t*>(mem+dst);
        const float* scale=mem+b+wn;
        const float* bias=scale+co;
        if(conv) {
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && !defined(NUT_QUANT_SCALAR)
            if(h==28 && k==5 && depth==1 && co==4) qconv_vector<28,5,1,4>(x,w,scale,bias,y);
            else if(h==12 && k==5 && depth==4 && co==8) qconv_vector<12,5,4,8>(x,w,scale,bias,y);
            else
#endif
            qconv_scalar(x,w,scale,bias,y,h,k,depth,co);
        } else quant_dense(x,w,scale,bias,y,depth,co,ins.d);
        return ERR_OK;
    }
    if(op==TileOp::PackWindows) {
        const unsigned side=cfg(TileConfig::InputSide), win=cfg(TileConfig::WindowSide), channels=ins.d;
        if(!channels || !side || side>64 || !win || win>side || win>16) return ERR_BAD_ENCODING;
        const unsigned out=side-win+1, source=channels*side*side, dest=channels*win*win*out*out;
        if(!inside(a,source) || !inside(b,dest) || overlap(a,source,b,dest)) return ERR_ADDR_OUT_OF_RANGE;
        if(out==8) pack_windows<8>(mem+a,mem+b,channels,side,win,out);
        else if(out==24) pack_windows<24>(mem+a,mem+b,channels,side,win,out);
        else pack_windows<0>(mem+a,mem+b,channels,side,win,out);
        return ERR_OK;
    }
    if(op==TileOp::Gemm) {
        const unsigned rows=ins.d&15, cols=cfg(TileConfig::Columns), depth=cfg(TileConfig::GemmDepth);
        const bool cb=ins.d&16, relu=ins.d&32;
        const unsigned bias=cfg(TileConfig::GemmBias), dst=cfg(TileConfig::GemmDest);
        const unsigned ldb=cfg(TileConfig::BKStride), ldd=cfg(TileConfig::DstRowStride);
        if(ins.d>=64 || !rows || rows>8 || !cols || cols>64 || !depth || depth>256 || ldb<cols || ldd<cols)
            return ERR_BAD_ENCODING;
        const uint64_t na=rows*depth, nb=uint64_t(depth-1)*ldb+cols, nd=uint64_t(rows-1)*ldd+cols;
        const unsigned n_bias=cb?cols:rows;
        if(!inside(a,na) || !inside(b,nb) || !inside(bias,n_bias) || !inside(dst,nd) ||
           overlap(a,na,dst,nd) || overlap(b,nb,dst,nd) || overlap(bias,n_bias,dst,nd))
            return ERR_ADDR_OUT_OF_RANGE;
        block_gemm(mem+a,mem+b,mem+bias,mem+dst,rows,cols,depth,ldb,ldd,cb,relu);
        ++tile_mmas;
        tile_fmas+=uint64_t(rows)*cols*depth;
        return ERR_OK;
    }
    if(op==TileOp::StreamPool8 || op==TileOp::StreamPool4) {
        const unsigned images=cfg(TileConfig::Groups);
        const uint64_t bytes=uint64_t(images)*784;
        if(!stream_read || !images || images>1280 || cfg(TileConfig::InputSide)!=28 ||
           cfg(TileConfig::DmaWords)!=bytes/4 || ins.d || !inside(imm,images*16))
            return ERR_BAD_ENCODING;
        const uint64_t offset=uint64_t(w.ctaid_x)*cfg(TileConfig::DmaStride)*4;
        if(offset>host_padded || bytes>host_padded-offset) return ERR_ADDR_OUT_OF_RANGE;
        const size_t available=offset<host_bytes?std::min<uint64_t>(bytes,host_bytes-offset):0;
        const size_t capacity=stream_tile.size()/784;
        if(available%784 || !capacity) return ERR_BAD_ENCODING;
        uint8_t* dst=reinterpret_cast<uint8_t*>(mem+imm);
        const size_t valid=available/784;
        for(size_t first=0;first<valid;) {
            const size_t count=std::min(capacity,valid-first);
            if(!stream_read(offset+first*784,stream_tile.data(),count*784)) return ERR_ADDR_OUT_OF_RANGE;
            dma_bytes+=count*784;
            if(op==TileOp::StreamPool4) quant_pool4<false>(stream_tile.data(),dst+first*64,count);
            else dilated_pool8(stream_tile.data(),dst+first*64,count);
            first+=count;
        }
        std::memset(dst+valid*64,0,(images-valid)*64);
        return ERR_OK;
    }
    // Read-only host DMA aperture: offsets are relative to the mapped payload,
    // with an explicit zero tail for incomplete batches. Account for every byte.
    if(op==TileOp::HostReadPoolPatch || op==TileOp::HostQuantPool) {
        const bool quant=op==TileOp::HostQuantPool;
        const unsigned features=quant?64:144;
        const unsigned images=cfg(TileConfig::Groups),count=cfg(TileConfig::DmaWords);
        if(!host_dma || !images || images>(quant?1280u:256u) || cfg(TileConfig::InputSide)!=28 ||
           count!=images*196 || ins.d || !inside(imm,images*features/4)) return ERR_BAD_ENCODING;
        const uint64_t words=uint64_t(w.ctaid_x)*cfg(TileConfig::DmaStride);
        if(words>host_padded/4 || count>host_padded/4-words) return ERR_ADDR_OUT_OF_RANGE;
        const size_t offset=words*4;
        const size_t valid=offset<host_bytes?std::min(size_t(count)*4,host_bytes-offset):0;
        if(valid%784) return ERR_BAD_ENCODING;
        auto* dst=reinterpret_cast<uint8_t*>(mem+imm);
        if(valid) {
            auto* src=host_dma+offset;
            dma_byte_sum+=sum_source_bytes(src,valid);
            dma_bytes+=valid;
            if(quant) quant_pool4<false>(src,dst,valid/784);
            else pool_patch16(src,dst,valid/784);
        }
        std::memset(dst+valid/784*features,0,(images-valid/784)*features);
        return ERR_OK;
    }
    if (op == TileOp::ReadGlobal || op == TileOp::WriteGlobal || op == TileOp::ReadPoolPatch || op == TileOp::ReadBinaryPoolLut || op == TileOp::ReadDilatedPool || op == TileOp::ReadQuantPool || op == TileOp::ReadPooledQuant4 || op == TileOp::ReadPooledCode4 || op == TileOp::ReadAvgCode4 || op == TileOp::ReadPackedPool) {
        unsigned count = cfg(TileConfig::DmaWords);
        const unsigned images=cfg(TileConfig::Groups);
        const bool binary=op==TileOp::ReadBinaryPoolLut;
        const bool packed=op==TileOp::ReadPackedPool, quant=op==TileOp::ReadQuantPool;
        const unsigned image_bytes=packed?392:784;
        const bool dilated=op==TileOp::ReadDilatedPool || op==TileOp::ReadPooledQuant4 || op==TileOp::ReadPooledCode4 || op==TileOp::ReadAvgCode4 || packed || quant;
        const unsigned out_words=dilated?16:36;
        const bool pool=op==TileOp::ReadPoolPatch || binary || dilated;
        unsigned lut=cfg(TileConfig::ARowStride), threshold=cfg(TileConfig::IndexBase);
        if(binary && (threshold>1020 || !inside(lut,512) || overlap(lut,512,imm,images*36)))
            return ERR_BAD_ENCODING;
        if(pool && (!images || images>(dilated?1280u:256u) || count!=images*(image_bytes/4) || cfg(TileConfig::InputSide)!=28)) return ERR_BAD_ENCODING;
        if (!inside(imm,pool?images*out_words:count) || 4u*ins.d + 4 > params.size()) return ERR_ADDR_OUT_OF_RANGE;
        const uint8_t* p = params.data()+4u*ins.d;
        uint64_t address = uint32_t(p[0]) | (uint32_t(p[1])<<8) | (uint32_t(p[2])<<16) | (uint32_t(p[3])<<24);
        const uint64_t offset = uint64_t(w.ctaid_x)*cfg(TileConfig::DmaStride);
        if (offset > (UINT64_MAX-address)/4) return ERR_ADDR_OUT_OF_RANGE;
        address += 4*offset;
        if (uint64_t(count)*4 > UINT64_MAX-address) return ERR_ADDR_OUT_OF_RANGE;
        if(pool) {
            auto* dst=reinterpret_cast<uint8_t*>(mem+imm);
            auto transform=[&](const uint8_t* src,uint8_t* target,unsigned n){
                if(packed) quant_pool4<true>(src,target,n);
                else if(quant) quant_pool4<false>(src,target,n);
                else if(op==TileOp::ReadPooledCode4) dilated_pool8<true,true>(src,target,n);
                else if(op==TileOp::ReadAvgCode4) dilated_pool8<true,true,true>(src,target,n);
                else if(op==TileOp::ReadPooledQuant4) dilated_pool8<true>(src,target,n);
                else if(dilated) dilated_pool8(src,target,n);
                else if(binary) binary_pool_lut(src,target,n,reinterpret_cast<const uint8_t*>(mem+lut),threshold);
                else pool_patch16(src,target,n);
            };
            if(auto* src=global_mem.contiguous(address,count*4)) {
                if(pool_prefetch_images && dilated) {
                    const unsigned step=pool_prefetch_images;
                    for(unsigned i=0;i<images;i+=step) {
                        const unsigned next=std::min(images,i+step);
                        const auto* upcoming=src+next*image_bytes;
                        const unsigned bytes=std::min(step,images-next)*image_bytes;
                        for(unsigned offset=0;offset<bytes;offset+=64)
                            __builtin_prefetch(upcoming+offset,0,3);
                        transform(src+i*image_bytes,dst+i*out_words*4,next-i);
                    }
                } else transform(src,dst,images);
            }
            else {
                std::array<uint8_t,784> buf;
                for(unsigned i=0;i<images;++i) {
                    global_mem.read_bytes(address+image_bytes*i,buf.data(),image_bytes);
                    transform(buf.data(),dst+out_words*4*i,1);
                }
            }
        } else if (op == TileOp::ReadGlobal) global_mem.read_bytes(address,mem+imm,count*4);
        else global_mem.write_bytes(address,mem+imm,count*4);
        return ERR_OK;
    }
    if (op == TileOp::BiasRow || op == TileOp::BiasColumn) {
        const unsigned rows = ins.d, cols = cfg(TileConfig::Columns);
        if (!rows || rows>TileMaxRows || !cols || cols>TileMaxColumns) return ERR_BAD_ENCODING;
        if (!inside(imm,op==TileOp::BiasRow ? rows : cols)) return ERR_ADDR_OUT_OF_RANGE;
        t.rows=rows; t.cols=cols;
        for (unsigned m=0;m<rows;++m) {
            if (op==TileOp::BiasRow) std::fill_n(acc+m*cols,cols,mem[imm+m]);
            else std::copy_n(mem+imm,cols,acc+m*cols);
        }
        return ERR_OK;
    }
    if (op == TileOp::Mma) {
        const unsigned k = ins.d, sa=cfg(TileConfig::ARowStride), sb=cfg(TileConfig::BKStride);
        const unsigned groups=cfg(TileConfig::Groups), gs=cfg(TileConfig::BGroupStride);
        if (!t.rows || !k || k>32 || !groups || groups>8) return ERR_BAD_ENCODING;
        if (!inside(a,uint64_t(t.rows-1)*sa+k*groups) || !inside(b,uint64_t(groups-1)*gs+uint64_t(k-1)*sb+t.cols))
            return ERR_ADDR_OUT_OF_RANGE;
        for (unsigned m=0;m<t.rows;++m) {
            float* row = acc+m*t.cols;
            const float* left = mem+a+m*sa;
            const float* right = mem+b;
            if (k==5 && sb==1 && t.cols==8) {
                tile_mma_row<8,5>(row,left,right,5,1,groups,gs);
                continue;
            }
            if (k==5 && sb==1 && t.cols==24) {
                tile_mma_row<24,5>(row,left,right,5,1,groups,gs);
                continue;
            }
            switch(t.cols) {
            case 8: tile_mma_row<8>(row,left,right,k,sb,groups,gs); break;
            case 16: tile_mma_row<16>(row,left,right,k,sb,groups,gs); break;
            case 24: tile_mma_row<24>(row,left,right,k,sb,groups,gs); break;
            case 32: tile_mma_row<32>(row,left,right,k,sb,groups,gs); break;
            default:
                for (unsigned g=0;g<groups;++g)
                for (unsigned j=0;j<k;++j)
                    for (unsigned n=0;n<t.cols;++n)
                        row[n]=std::fma(left[g*k+j],right[g*gs+j*sb+n],row[n]);
            }
        }
        ++tile_mmas;
        tile_fmas += uint64_t(groups)*k*t.rows*t.cols;
        return ERR_OK;
    }
    if (op == TileOp::Store) {
        unsigned stride = cfg(TileConfig::DstRowStride);
        if (!t.rows || ins.d>1) return ERR_BAD_ENCODING;
        if (!inside(imm,uint64_t(t.rows-1)*stride+t.cols)) return ERR_ADDR_OUT_OF_RANGE;
        for (unsigned m=0;m<t.rows;++m)
            for(unsigned n=0;n<t.cols;++n) {
                const float v=acc[m*t.cols+n];
                mem[imm+m*stride+n]=(ins.d && v<0.f) ? 0.f : v;
            }
        return ERR_OK;
    }
    if (op == TileOp::Max2Index) {
        const unsigned h=ins.d, side=h/2, arg=cfg(TileConfig::ArgAddress);
        if (!h || h>32 || h%2) return ERR_BAD_ENCODING;
        if (!inside(a,h*h) || !inside(b,side*side) || !inside(arg,side*side))
            return ERR_ADDR_OUT_OF_RANGE;
        const uint64_t base=uint64_t(w.ctaid_x)*cfg(TileConfig::IndexStride)+cfg(TileConfig::IndexBase);
        if (base>UINT32_MAX-(h*h-1)) return ERR_ADDR_OUT_OF_RANGE;
#if defined(__AVX512F__)
        // Adjacent pool windows are independent. Strict comparisons keep the
        // first winner on ties (including signed zero) and preserve NaN rules.
        if(!overlap(a,h*h,b,side*side) && !overlap(a,h*h,arg,side*side) &&
           !overlap(b,side*side,arg,side*side)) {
            const __m512i even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
            const __m512i odd=_mm512_add_epi32(even,_mm512_set1_epi32(1));
            const __mmask16 out_mask=__mmask16((1u<<side)-1);
            const __mmask16 low=__mmask16((1u<<std::min(h,16u))-1);
            const __mmask16 high=h>16?__mmask16((1u<<(h-16))-1):0;
            for(unsigned y=0;y<side;++y) {
                const float* upper=mem+a+2*y*h;
                const float* lower=upper+h;
                const auto u0=_mm512_maskz_loadu_ps(low,upper), l0=_mm512_maskz_loadu_ps(low,lower);
                const auto u1=high?_mm512_maskz_loadu_ps(high,upper+16):_mm512_setzero_ps();
                const auto l1=high?_mm512_maskz_loadu_ps(high,lower+16):_mm512_setzero_ps();
                auto best=_mm512_permutex2var_ps(u0,even,u1);
                const auto start=_mm512_add_epi32(even,_mm512_set1_epi32(uint32_t(base)+2*y*h));
                auto winner=start;
                auto compare=[&](__m512 value,unsigned delta) {
                    const auto greater=_mm512_cmp_ps_mask(value,best,_CMP_GT_OQ);
                    best=_mm512_mask_mov_ps(best,greater,value);
                    winner=_mm512_mask_add_epi32(winner,greater,start,_mm512_set1_epi32(delta));
                };
                compare(_mm512_permutex2var_ps(u0,odd,u1),1);
                compare(_mm512_permutex2var_ps(l0,even,l1),h);
                compare(_mm512_permutex2var_ps(l0,odd,l1),h+1);
                _mm512_mask_storeu_ps(mem+b+y*side,out_mask,best);
                _mm512_mask_storeu_epi32(mem+arg+y*side,out_mask,winner);
            }
            return ERR_OK;
        }
#endif
        for (unsigned y=0;y<side;++y) for(unsigned x=0;x<side;++x) {
            unsigned idx=2*y*h+2*x;
            const unsigned start=idx;
            for (unsigned delta : {1u,h,h+1}) if(mem[a+start+delta]>mem[a+idx]) idx=start+delta;
            const uint32_t argmax=uint32_t(base)+idx;
            mem[b+y*side+x]=mem[a+idx];
            std::memcpy(mem+arg+y*side+x,&argmax,4);
        }
        return ERR_OK;
    }
    return ERR_BAD_ENCODING;
}
