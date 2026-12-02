// Treat the 24 sampled columns as K and the eight horizontal windows as N.
// A tile load's 84-byte row stride selects the eight vertical output positions.
#if defined(__linux__) && defined(__x86_64__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
template<bool FourBit,bool Pair>
__attribute__((target("amx-tile,amx-int8"),noinline))
static void matrix_pool(const uint8_t* src,uint8_t* pooled,unsigned count) {
    alignas(64) static constexpr auto taps=[] {
        std::array<int8_t,6*8*4> packed{};
        for(unsigned x=0;x<8;++x) for(unsigned dx:{0u,2u}) {
            const unsigned k=3*x+dx;
            packed[(k/4*8+x)*4+k%4]=1;
        }
        return packed;
    }();
    MatrixConfig cfg;
    cfg.rows[0]=cfg.rows[3]=cfg.rows[2]=8;
    cfg.bytes[0]=cfg.bytes[3]=24;
    cfg.rows[1]=6; cfg.bytes[1]=cfg.bytes[2]=32;
    if constexpr(Pair) {
        cfg.rows[4]=cfg.rows[5]=cfg.rows[6]=8;
        cfg.bytes[4]=cfg.bytes[5]=24; cfg.bytes[6]=32;
    }
    _tile_loadconfig(&cfg);
    _tile_loadd(1,taps.data(),32);
    alignas(64) int32_t sums[2][64];
    auto pack=[](const int32_t* values,uint8_t* out) {
        for(unsigned j=0;j<64;j+=16) {
            const auto sum=_mm512_load_si512(values+j);
            const auto q=_mm512_srli_epi32(_mm512_add_epi32(sum,_mm512_set1_epi32(2)),FourBit?6:2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out+j),_mm512_cvtusepi32_epi8(q));
        }
    };
    for(unsigned i=0;i<count;i+=Pair?2:1) {
        const uint8_t* top=src+size_t(i)*784+58;
        _tile_loadd(0,top,84); _tile_loadd(3,top+56,84);
        _tile_zero(2); _tile_dpbusd(2,0,1); _tile_dpbusd(2,3,1);
        if constexpr(Pair) {
            if(i+1<count) {
                _tile_loadd(4,top+784,84); _tile_loadd(5,top+784+56,84);
                _tile_zero(6); _tile_dpbusd(6,4,1); _tile_dpbusd(6,5,1);
                _tile_stored(6,sums[1],32);
                pack(sums[1],pooled+size_t(i+1)*64);
            }
        }
        _tile_stored(2,sums[0],32);
        pack(sums[0],pooled+size_t(i)*64);
    }
    _tile_release();
}
#endif
template<bool FourBit>
static unsigned matrix_pool_or_scalar(const uint8_t* src,uint8_t* dst,unsigned rows,bool pair) {
#if defined(__linux__) && defined(__x86_64__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
    if(host_matrix_tiles()) {
        if(pair) matrix_pool<FourBit,true>(src,dst,rows);
        else matrix_pool<FourBit,false>(src,dst,rows);
        return rows;
    }
#endif
    dilated_pool8<FourBit,FourBit>(src,dst,rows);
    return 0;
}
