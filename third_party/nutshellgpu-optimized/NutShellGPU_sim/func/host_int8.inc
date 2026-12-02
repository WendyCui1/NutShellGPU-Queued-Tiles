// Host lowering for the existing unsigned-byte / signed-byte StridedDot ISA.
#if defined(__linux__) && defined(__x86_64__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
static bool host_matrix_tiles() {
    static const bool enabled=[] {
        unsigned a,b,c,d;
        if(!__get_cpuid_count(7,0,&a,&b,&c,&d) || !(d&(1u<<24)) || !(d&(1u<<25))) return false;
        return syscall(SYS_arch_prctl,0x1023,18)==0;
    }();
    return enabled;
}
#if defined(__AVX512VNNI__)
// K=16 uses four vector dot products. Retain all 16x16 weights in
// registers and avoid a tile-store/tile-reload for the rounding epilogue.
static void register_dot16(const uint8_t* x,const uint8_t* w,const float* scale,
                           const float* bias,uint8_t* dst,unsigned rows) {
    const __m512i w0=_mm512_loadu_si512(w),w1=_mm512_loadu_si512(w+64);
    const __m512i w2=_mm512_loadu_si512(w+128),w3=_mm512_loadu_si512(w+192);
    const __m512 sc=_mm512_loadu_ps(scale),bs=_mm512_loadu_ps(bias);
    for(unsigned i=0;i<rows;++i) {
        const uint8_t* a=x+i*16;
        auto sum=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_set1_epi32(packed_weight(a)),w0);
        sum=_mm512_dpbusd_epi32(sum,_mm512_set1_epi32(packed_weight(a+4)),w1);
        sum=_mm512_dpbusd_epi32(sum,_mm512_set1_epi32(packed_weight(a+8)),w2);
        sum=_mm512_dpbusd_epi32(sum,_mm512_set1_epi32(packed_weight(a+12)),w3);
        auto val=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(sum),sc),bs);
        val=_mm512_max_ps(_mm512_setzero_ps(),_mm512_min_ps(_mm512_set1_ps(255),val));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+i*16),_mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(val)));
    }
}
#endif
struct alignas(64) MatrixConfig {
    uint8_t palette=1,start=0,reserved[14]{};
    uint16_t bytes[8]{},reserved2[8]{};
    uint8_t rows[8]{},reserved3[8]{};
};
static_assert(sizeof(MatrixConfig)==64);
// One 64-byte K panel covers the entire dot product. All four N panels
// remain resident while independent batches of 16 input rows pass through.
template<unsigned N>
__attribute__((target("amx-tile,amx-int8"),noinline))
static void matrix_64(const uint8_t* x,const uint8_t* w,const float* scale,
                         const float* bias,uint8_t* out,unsigned rows) {
    MatrixConfig cfg;
    for(unsigned i=0;i<6;++i) {cfg.rows[i]=16;cfg.bytes[i]=64;}
    _tile_loadconfig(&cfg);
    _tile_loadd(1,w,N*4);
    _tile_loadd(2,w+64,N*4);
    if constexpr(N>=48) _tile_loadd(3,w+128,N*4);
    if constexpr(N==64) _tile_loadd(4,w+192,N*4);
    alignas(64) int32_t partial[4][16][16];
    for(unsigned i=0;i<rows;i+=16) {
        _tile_loadd(0,x+i*64,64);
        if constexpr(N==32) {
            // Two independent accumulator tiles; store in NHWC row order so
            // the epilogue writes both output panels with one contiguous store.
            alignas(64) int32_t accum[16][32];
            _tile_zero(3);
            _tile_zero(4);
            _tile_dpbusd(3,0,1);
            _tile_dpbusd(4,0,2);
            _tile_stored(3,&accum[0][0],128);
            _tile_stored(4,&accum[0][16],128);
            const auto sc0=_mm512_loadu_ps(scale),sc1=_mm512_loadu_ps(scale+16);
            const auto b0=_mm512_loadu_ps(bias),b1=_mm512_loadu_ps(bias+16);
            auto pack=[](const int32_t* src,__m512 sc,__m512 bs) {
                auto v=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(src)),sc),bs);
                v=_mm512_max_ps(_mm512_setzero_ps(),_mm512_min_ps(_mm512_set1_ps(255),v));
                return _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(v));
            };
            for(unsigned r=0;r<16;++r) {
                const auto lo=pack(&accum[r][0],sc0,b0),hi=pack(&accum[r][16],sc1,b1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+(i+r)*32),
                                    _mm256_inserti128_si256(_mm256_castsi128_si256(lo),hi,1));
            }
            continue;
        }
        _tile_zero(5);_tile_dpbusd(5,0,1);_tile_stored(5,partial[0],64);
        _tile_zero(5);_tile_dpbusd(5,0,2);_tile_stored(5,partial[1],64);
        if constexpr(N>=48) {_tile_zero(5);_tile_dpbusd(5,0,3);_tile_stored(5,partial[2],64);}
        if constexpr(N==64) {_tile_zero(5);_tile_dpbusd(5,0,4);_tile_stored(5,partial[3],64);}
        for(unsigned panel=0;panel<N/16;++panel) {
            const auto sc=_mm512_loadu_ps(scale+panel*16),bs=_mm512_loadu_ps(bias+panel*16);
            for(unsigned r=0;r<16;++r) {
                auto f=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(partial[panel][r])),sc),bs);
                f=_mm512_max_ps(_mm512_setzero_ps(),_mm512_min_ps(_mm512_set1_ps(255),f));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out+(i+r)*N+panel*16),_mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(f)));
            }
        }
    }
    _tile_release();
}
// Reuse four of six weight tiles for the entire M dimension. Splitting
// K=144 into three equal 48-byte panels keeps a single input tile shape.
__attribute__((target("amx-tile,amx-int8"),noinline))
static void matrix_144x32(const uint8_t* x,const uint8_t* w,const float* scale,
                          const float* bias,uint8_t* out,unsigned rows) {
    MatrixConfig cfg;
    for(unsigned i=0;i<8;++i) {
        cfg.rows[i]=i<3?16:12;
        cfg.bytes[i]=i==2?48:64;
    }
    _tile_loadconfig(&cfg);
    _tile_loadd(3,w,128);
    _tile_loadd(4,w+64,128);
    _tile_loadd(5,w+48*32,128);
    _tile_loadd(6,w+48*32+64,128);
    const auto sc0=_mm512_loadu_ps(scale),sc1=_mm512_loadu_ps(scale+16);
    const auto b0=_mm512_loadu_ps(bias),b1=_mm512_loadu_ps(bias+16);
    alignas(64) int32_t partial[16][32];
    for(unsigned i=0;i<rows;i+=16) {
        const uint8_t* src=x+i*144;
        _tile_zero(0);
        _tile_zero(1);
        _tile_loadd(2,src,144);
        _tile_dpbusd(0,2,3);
        _tile_dpbusd(1,2,4);
        _tile_loadd(2,src+48,144);
        _tile_dpbusd(0,2,5);
        _tile_dpbusd(1,2,6);
        _tile_loadd(2,src+96,144);
        _tile_loadd(7,w+96*32,128);
        _tile_dpbusd(0,2,7);
        _tile_loadd(7,w+96*32+64,128);
        _tile_dpbusd(1,2,7);
        _tile_stored(0,&partial[0][0],128);
        _tile_stored(1,&partial[0][16],128);
        for(unsigned r=0;r<16;++r) {
            auto pack=[](const int32_t* accum,__m512 sc,__m512 bs) {
                auto y=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(accum)),sc),bs);
                y=_mm512_max_ps(_mm512_setzero_ps(),_mm512_min_ps(_mm512_set1_ps(255),y));
                return _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(y));
            };
            auto lo=pack(partial[r],sc0,b0);
            auto hi=pack(partial[r]+16,sc1,b1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+(i+r)*32),
                                _mm256_inserti128_si256(_mm256_castsi128_si256(lo),hi,1));
        }
    }
    _tile_release();
}
template<unsigned K,unsigned N,bool Final,bool ReturnScores=false>
__attribute__((target("amx-tile,amx-int8"),noinline))
static void matrix_dot(const uint8_t* x,const uint8_t* w,const float* scale,const float* bias,
                       uint8_t* dst,unsigned rows,uint8_t* classes=nullptr) {
    static_assert(!ReturnScores || (Final && N==10));
    constexpr unsigned pad=(N+15)/16*16, tail=K%64;
    MatrixConfig cfg;
    auto shape=[&](unsigned i,unsigned r,unsigned b){cfg.rows[i]=r;cfg.bytes[i]=b;};
    shape(0,16,64);shape(1,16,64);
    if constexpr(K>=64){shape(2,16,64);shape(3,16,64);shape(4,16,64);}
    if constexpr(tail){shape(5,16,tail);shape(6,tail/4,64);shape(7,tail/4,64);}
    _tile_loadconfig(&cfg);
    alignas(64) int32_t acc[16][pad];
    // With just one K panel, B is invariant for all input rows.
    if constexpr(K<64) {
        _tile_loadd(6,w,pad*4);
        if constexpr(N>16) _tile_loadd(7,w+64,pad*4);
    }
    for(unsigned row=0;row<rows;row+=16) {
        _tile_zero(0);
        if constexpr(N>16) _tile_zero(1);
        for(unsigned k=0;k<K/64*64;k+=64) {
            _tile_loadd(2,x+row*K+k,K);
            _tile_loadd(3,w+k*pad,pad*4);
            _tile_dpbusd(0,2,3);
            if constexpr(N>16) {
                _tile_loadd(4,w+k*pad+64,pad*4);
                _tile_dpbusd(1,2,4);
            }
        }
        if constexpr(tail) {
            _tile_loadd(5,x+row*K+(K-tail),K);
            if constexpr(K>=64) _tile_loadd(6,w+(K-tail)*pad,pad*4);
            _tile_dpbusd(0,5,6);
            if constexpr(N>16) {
                if constexpr(K>=64) _tile_loadd(7,w+(K-tail)*pad+64,pad*4);
                _tile_dpbusd(1,5,7);
            }
        }
        _tile_stored(0,&acc[0][0],pad*4);
        if constexpr(N>16) _tile_stored(1,&acc[0][16],pad*4);
        for(unsigned ch=0;ch<N;ch+=16) {
            const unsigned width=std::min(16u,N-ch);
            const __mmask16 mask=(1u<<width)-1;
            const auto sc=_mm512_maskz_loadu_ps(mask,scale+ch),bs=_mm512_maskz_loadu_ps(mask,bias+ch);
            for(unsigned i=0;i<16;++i) {
                auto f=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(&acc[i][ch])),sc),bs);
                unsigned off=(row+i)*N+ch;
                if constexpr(ReturnScores) classes[row+i]=store_scores10(f,reinterpret_cast<float*>(dst)+off);
                else if constexpr(Final) _mm512_mask_storeu_ps(dst+off*4,mask,f);
                else {
                    f=_mm512_max_ps(_mm512_setzero_ps(),_mm512_min_ps(_mm512_set1_ps(255),f));
                    _mm_mask_storeu_epi8(dst+off,mask,_mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(f)));
                }
            }
        }
    }
    _tile_release();
}
#endif
