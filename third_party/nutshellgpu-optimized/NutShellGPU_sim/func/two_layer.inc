// Two consecutive quantized projections. All three weight panels share one
// host tile configuration. Intermediate UINT8 activations occupy 512 bytes.
// Supply small groups of rows immediately before their matrix loads. The
// guest scratch retains every generated feature row after the instruction.
struct PoolFeeder {
    const uint8_t* image;
    uint8_t* features;
    unsigned stripe;
    bool three_bit;
    unsigned store,streams;
    void fill(unsigned base,unsigned count) const {
        const auto* src=image+size_t(base)*784;
        auto* dest=features+size_t(base)*64;
        if(three_bit) wide_pool<3,false,false,false,true>(src,dest,count,1);
        else if(store==4) wide_pool<8,true,false,false,true,true,true,2>(src,dest,count,1,streams);
        else if(store==3) wide_pool<8,true,false,false,true,true,true,1>(src,dest,count,1,streams);
        else if(store==2) wide_pool<8,true,false,false,true,true,true>(src,dest,count,1,streams);
        else if(store==1) wide_pool<8,true,false,false,true,true>(src,dest,count,1,streams);
        else wide_pool<8,true,false,false,true>(src,dest,count,1,streams);
    }
};
#if defined(__linux__) && defined(__x86_64__) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
template<bool Short=false,ScoreLayout Layout=ScoreLayout::Original,bool Feed=false>
__attribute__((target("amx-tile,amx-int8"),noinline))
static void two_layer_tiles(const uint8_t* x,const float* weights,float* scores,uint8_t* classes,unsigned rows,const PoolFeeder* feeder=nullptr) {
    const float* hidden_scale=weights+512;
    const float* hidden_bias=hidden_scale+32;
    const float* head=hidden_bias+32;
    constexpr bool saturate=Layout==ScoreLayout::Saturate || Layout==ScoreLayout::Quad;
    constexpr bool pipeline=Layout==ScoreLayout::Pipeline || saturate;
    MatrixConfig cfg;
    for(unsigned i=0;i<=6;++i) {cfg.rows[i]=16;cfg.bytes[i]=64;}
    const unsigned height=Short?rows:16u;
    if constexpr(Short) {
        // Change only M. The 64- and 32-wide reduction dimensions of the weight panels stay intact.
        for(unsigned id:{0u,3u,4u,6u}) cfg.rows[id]=uint8_t(height);
    }
    cfg.rows[5]=8;
    cfg.bytes[6]=32;
    if constexpr(pipeline) {
        cfg.bytes[7]=64; cfg.rows[7]=uint8_t(height);
    } else if constexpr(Layout!=ScoreLayout::Original) {
        cfg.bytes[5]=40; cfg.bytes[7]=40; cfg.rows[7]=uint8_t(height);
    }
    _tile_loadconfig(&cfg);
    _tile_loadd(1,weights,128);
    _tile_loadd(2,weights+16,128);
    _tile_loadd(5,head,64);
    const auto scale_lo=_mm512_loadu_ps(hidden_scale),scale_hi=_mm512_loadu_ps(hidden_scale+16);
    const auto bias_lo=_mm512_loadu_ps(hidden_bias),bias_hi=_mm512_loadu_ps(hidden_bias+16);
    const auto last_scale=_mm512_maskz_loadu_ps(0x3ff,head+128);
    const auto last_bias=_mm512_mask_loadu_ps(_mm512_set1_ps(saturate?-INFINITY:0.f),0x3ff,head+138);
    alignas(64) int32_t accum[16][32];
    alignas(64) uint8_t hidden[16][32];
    alignas(64) int32_t compact[16*10];
    __m512 scales[5],biases[5];
    if constexpr(Layout==ScoreLayout::Dense || Layout==ScoreLayout::Direct) {
        // Sixteen lanes advance the class index by six modulo ten. The five vectors then repeat.
        static constexpr auto phase=[] {
            std::array<std::array<int32_t,16>,5> table{};
            for(unsigned k=0;k<5;++k) for(unsigned j=0;j<16;++j) table[k][j]=(16*k+j)%10;
            return table;
        }();
        for(unsigned k=0;k<5;++k) {
            const auto idx=_mm512_loadu_si512(phase[k].data());
            scales[k]=_mm512_permutexvar_ps(idx,last_scale);
            biases[k]=_mm512_permutexvar_ps(idx,last_bias);
        }
    }
    auto requantize=[](const int32_t* row,__m512 scale,__m512 bias) {
        const auto raw=_mm512_cvtepi32_ps(_mm512_load_si512(row));
        auto f=_mm512_add_ps(_mm512_mul_ps(raw,scale),bias);
        f=_mm512_max_ps(_mm512_setzero_ps(),_mm512_min_ps(_mm512_set1_ps(255),f));
        return _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(f));
    };
    unsigned next_feed=0;
    auto fill_before_load=[&](unsigned base) {
        if constexpr(Feed) {
            if(base==next_feed) {
                const unsigned count=std::min(feeder->stripe,rows-base);
                feeder->fill(base,count);
                next_feed+=count;
            }
        }
    };
    for(unsigned base=0;base<rows;base+=16) {
        if(!pipeline || base==0) {
            fill_before_load(base);
            _tile_loadd(0,x+base*64,64);
            _tile_zero(3); _tile_zero(4);
            _tile_dpbusd(3,0,1); _tile_dpbusd(4,0,2);
        }
        _tile_stored(3,&accum[0][0],128); _tile_stored(4,&accum[0][16],128);
        if constexpr(pipeline) {
            // Keep the next input's hidden projection live in tmm3/4 while
            // the current input's requantization and classifier use tmm6/7.
            if(base+16<rows) {
                fill_before_load(base+16);
                _tile_loadd(0,x+(base+16)*64,64);
                _tile_zero(3); _tile_zero(4);
                _tile_dpbusd(3,0,1); _tile_dpbusd(4,0,2);
            }
        }
        for(unsigned r=0;r<height;++r) {
            if constexpr(saturate) {
                // Bound checked by project_tiles. Signed narrowing then unsigned
                // packing implements the rounded clamp on two 16-channel panels.
                auto rounded=[](const int32_t* source,__m512 scale,__m512 bias) {
                    auto value=_mm512_cvtepi32_ps(_mm512_load_si512(source));
                    return _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_add_ps(_mm512_mul_ps(value,scale),bias)));
                };
                auto bytes=_mm256_packus_epi16(rounded(accum[r],scale_lo,bias_lo),
                                                rounded(accum[r]+16,scale_hi,bias_hi));
                _mm256_store_si256(reinterpret_cast<__m256i*>(hidden[r]),_mm256_permute4x64_epi64(bytes,0xd8));
                continue;
            }
            const auto lo=requantize(accum[r],scale_lo,bias_lo);
            const auto hi=requantize(accum[r]+16,scale_hi,bias_hi);
            _mm256_store_si256(reinterpret_cast<__m256i*>(hidden[r]),
                _mm256_inserti128_si256(_mm256_castsi128_si256(lo),hi,1));
        }
        _tile_loadd(6,hidden,32);
        auto* dest=scores+10*base;
        void* panel=Layout==ScoreLayout::Direct?static_cast<void*>(dest):static_cast<void*>(compact);
        if constexpr(Layout==ScoreLayout::Original) {
            _tile_zero(3); _tile_dpbusd(3,6,5); _tile_stored(3,accum,128);
        } else if constexpr(pipeline) {
            _tile_zero(7); _tile_dpbusd(7,6,5); _tile_stored(7,accum,128);
        } else {
            _tile_zero(7); _tile_dpbusd(7,6,5); _tile_stored(7,panel,40);
        }
        if constexpr(Layout==ScoreLayout::Dense || Layout==ScoreLayout::Direct) {
            const auto* source=static_cast<const uint8_t*>(panel);
            unsigned phase=0;
            for(unsigned i=0;i<height*10;i+=16) {
                const unsigned n=std::min(16u,height*10-i);
                const auto mask=__mmask16((1u<<n)-1);
                const auto q=_mm512_maskz_loadu_epi32(mask,source+4*i);
                const auto f=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(q),scales[phase]),biases[phase]);
                _mm512_mask_storeu_ps(dest+i,mask,f);
                if(++phase==5) phase=0;
            }
            for(unsigned r=0;r<height;++r) {
                const float* row=dest+10*r;
                classes[base+r]=argmax_scores10(_mm512_maskz_loadu_ps(0x3ff,row),row);
            }
        } else if constexpr(Layout==ScoreLayout::Quad && !Short) {
            for(unsigned r=0;r<16;r+=4) {
                __m512 v[4];
                for(unsigned j=0;j<4;++j) {
                    auto q=_mm512_cvtepi32_ps(_mm512_load_si512(accum[r+j]));
                    v[j]=_mm512_add_ps(_mm512_mul_ps(q,last_scale),last_bias);
                    _mm512_mask_storeu_ps(dest+10*(r+j),0x3ff,v[j]);
                }
                auto half=[](__m512 x,__m512 y) {
                    return _mm512_max_ps(_mm512_shuffle_f32x4(x,y,0x44),_mm512_shuffle_f32x4(x,y,0xee));
                };
                auto ab=half(v[0],v[1]),cd=half(v[2],v[3]);
                auto m=_mm512_max_ps(_mm512_shuffle_f32x4(ab,cd,0x88),_mm512_shuffle_f32x4(ab,cd,0xdd));
                m=_mm512_max_ps(m,_mm512_permute_ps(m,0x4e));
                m=_mm512_max_ps(m,_mm512_permute_ps(m,0xb1));
                auto winner=[](__m512 values,__m512 peak) {
                    return uint8_t(__builtin_ctz(_mm512_cmp_ps_mask(values,peak,_CMP_EQ_OQ)));
                };
                classes[base+r]=winner(v[0],_mm512_shuffle_f32x4(m,m,0x00));
                classes[base+r+1]=winner(v[1],_mm512_shuffle_f32x4(m,m,0x55));
                classes[base+r+2]=winner(v[2],_mm512_shuffle_f32x4(m,m,0xaa));
                classes[base+r+3]=winner(v[3],_mm512_shuffle_f32x4(m,m,0xff));
            }
        } else for(unsigned r=0;r<height;++r) {
            __m512i q;
            if constexpr(Layout==ScoreLayout::Row) q=_mm512_maskz_loadu_epi32(0x3ff,compact+10*r);
            else q=_mm512_load_si512(accum[r]);
            const auto f=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(q),last_scale),last_bias);
            if constexpr(saturate) {
                _mm512_mask_storeu_ps(dest+10*r,0x3ff,f);
                const auto peak=_mm512_set1_ps(_mm512_reduce_max_ps(f));
                classes[base+r]=uint8_t(__builtin_ctz(_mm512_cmp_ps_mask(f,peak,_CMP_EQ_OQ)));
            } else classes[base+r]=store_scores10(f,dest+10*r);
        }
    }
    _tile_release();
}
// Batch the two matrix passes and their SIMD epilogues within a bounded working set.
template<unsigned Wave>
__attribute__((target("amx-tile,amx-int8"),noinline))
static void wave_project(const uint8_t* x,const float* w,float* logits,uint8_t* classes,unsigned rows) {
    MatrixConfig cfg;
    for(unsigned i=0;i<8;++i) {cfg.rows[i]=16;cfg.bytes[i]=64;}
    cfg.rows[5]=8; cfg.bytes[6]=32;
    _tile_loadconfig(&cfg);
    _tile_loadd(1,w,128); _tile_loadd(2,w+16,128); _tile_loadd(5,w+576,64);
    alignas(64) int32_t panel[Wave][32];
    alignas(64) uint8_t hidden[Wave][32];
    auto scale0=_mm512_loadu_ps(w+512),scale1=_mm512_loadu_ps(w+528);
    auto bias0=_mm512_loadu_ps(w+544),bias1=_mm512_loadu_ps(w+560);
    auto sc=_mm512_maskz_loadu_ps(0x3ff,w+704);
    auto bi=_mm512_mask_loadu_ps(_mm512_set1_ps(-INFINITY),0x3ff,w+714);
    auto convert=[](const int32_t* a,__m512 s,__m512 b) {
        auto v=_mm512_cvtepi32_ps(_mm512_load_si512(a));
        return _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_add_ps(_mm512_mul_ps(v,s),b)));
    };
    for(unsigned base=0;base<rows;base+=Wave) {
        unsigned n=std::min(Wave,rows-base);
        for(unsigned r=0;r<n;r+=16) {
            _tile_loadd(0,x+(base+r)*64,64);
            _tile_zero(3); _tile_zero(4);
            _tile_dpbusd(3,0,1); _tile_dpbusd(4,0,2);
            _tile_stored(3,panel[r],128); _tile_stored(4,panel[r]+16,128);
        }
        for(unsigned r=0;r<n;++r) {
            auto q=_mm256_packus_epi16(convert(panel[r],scale0,bias0),convert(panel[r]+16,scale1,bias1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(hidden[r]),_mm256_permute4x64_epi64(q,0xd8));
        }
        for(unsigned r=0;r<n;r+=16) {
            _tile_loadd(6,hidden[r],32); _tile_zero(7); _tile_dpbusd(7,6,5); _tile_stored(7,panel[r],128);
        }
        for(unsigned r=0;r<n;++r) {
            auto q=_mm512_cvtepi32_ps(_mm512_load_si512(panel[r]));
            auto f=_mm512_add_ps(_mm512_mul_ps(q,sc),bi);
            _mm512_mask_storeu_ps(logits+10*(base+r),0x3ff,f);
            auto peak=_mm512_set1_ps(_mm512_reduce_max_ps(f));
            classes[base+r]=uint8_t(__builtin_ctz(_mm512_cmp_ps_mask(f,peak,_CMP_EQ_OQ)));
        }
    }
    _tile_release();
}
static bool bounded_project_weights(const float* w) {
    auto bounded=[](__m512 v) {
            auto mag=_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v),_mm512_set1_epi32(0x7fffffff)));
            return _mm512_cmp_ps_mask(mag,_mm512_set1_ps(512),_CMP_LT_OQ)==0xffff;
        };
    return bounded(_mm512_loadu_ps(w+512)) && bounded(_mm512_loadu_ps(w+528)) &&
           bounded(_mm512_loadu_ps(w+544)) && bounded(_mm512_loadu_ps(w+560)) &&
           bounded(_mm512_maskz_loadu_ps(0x3ff,w+704)) && bounded(_mm512_maskz_loadu_ps(0x3ff,w+714));
}
template<bool Short=false>
static void project_tiles(const uint8_t* x,const float* w,float* f,uint8_t* c,unsigned n,ScoreLayout layout) {
    switch(layout) {
    case ScoreLayout::Wave32:
    case ScoreLayout::Wave64:
    case ScoreLayout::Wave128:
    case ScoreLayout::Quad:
    case ScoreLayout::Saturate: {
        // |dot64| <= 64*255*128. Coefficients below 512 also keep
        // output logits finite. All other models retain original FP32 behavior.
        if(bounded_project_weights(w)) {
            if constexpr(!Short) {
                if(layout==ScoreLayout::Wave32) return wave_project<32>(x,w,f,c,n);
                if(layout==ScoreLayout::Wave64) return wave_project<64>(x,w,f,c,n);
                if(layout==ScoreLayout::Wave128) return wave_project<128>(x,w,f,c,n);
            }
            if(layout==ScoreLayout::Quad) return two_layer_tiles<Short,ScoreLayout::Quad>(x,w,f,c,n);
            return two_layer_tiles<Short,ScoreLayout::Saturate>(x,w,f,c,n);
        }
        return two_layer_tiles<Short,ScoreLayout::Pipeline>(x,w,f,c,n);
    }
    case ScoreLayout::Pipeline: return two_layer_tiles<Short,ScoreLayout::Pipeline>(x,w,f,c,n);
    case ScoreLayout::Row: return two_layer_tiles<Short,ScoreLayout::Row>(x,w,f,c,n);
    case ScoreLayout::Dense: return two_layer_tiles<Short,ScoreLayout::Dense>(x,w,f,c,n);
    case ScoreLayout::Direct: return two_layer_tiles<Short,ScoreLayout::Direct>(x,w,f,c,n);
    default: return two_layer_tiles<Short>(x,w,f,c,n);
    }
}
#endif
static unsigned two_layer_scores(const uint8_t* x,const float* weights,float* scores,uint8_t* classes,unsigned rows,bool short_matrix,ScoreLayout layout) {
    unsigned done=0;
#if defined(__linux__) && defined(__x86_64__) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
    if(host_matrix_tiles()) {
        done=rows/16*16;
        if(done) project_tiles(x,weights,scores,classes,done,layout);
        const unsigned tail=rows-done;
        if(tail && short_matrix) {
            project_tiles<true>(x+64*done,weights,scores+10*done,classes+done,tail,layout);
            return tail;
        }
    }
#endif
    const auto* head=weights+576;
    for(unsigned r=done;r<rows;++r) {
        uint8_t h[32];
        stride_scalar(x+64*r,reinterpret_cast<const uint8_t*>(weights),weights+512,weights+544,h,1,1,1,1,64,32,false);
        float* row=scores+10*r;
        stride_scalar(h,reinterpret_cast<const uint8_t*>(head),head+128,head+138,
                      reinterpret_cast<uint8_t*>(row),1,1,1,1,32,10,true);
        classes[r]=uint8_t(std::max_element(row,row+10)-row);
    }
    return 0;
}

static unsigned project_from_pixels(PoolFeeder feeder,const float* weights,float* scores,
                                    uint8_t* classes,unsigned rows,bool short_matrix,ScoreLayout layout) {
    unsigned done=0;
#if defined(__linux__) && defined(__x86_64__) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
    if(host_matrix_tiles()) {
        done=rows/16*16;
        if(done) {
            if(layout==ScoreLayout::Quad && bounded_project_weights(weights))
                two_layer_tiles<false,ScoreLayout::Quad,true>(feeder.features,weights,scores,classes,done,&feeder);
            else two_layer_tiles<false,ScoreLayout::Original,true>(feeder.features,weights,scores,classes,done,&feeder);
        }
    }
#endif
    const unsigned tail=rows-done;
    if(!tail) return 0;
    feeder.fill(done,tail);
    return two_layer_scores(feeder.features+64*done,weights,scores+10*done,classes+done,tail,
                            short_matrix,layout);
}
