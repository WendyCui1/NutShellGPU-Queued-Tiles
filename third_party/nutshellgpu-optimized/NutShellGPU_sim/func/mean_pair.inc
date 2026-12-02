// Each rounded vertical average has one associated parity bit; it suffices to reconstruct
// the rounded four-sample mean without widening the original byte inputs.
template<bool Correct,bool FourBit>
static void pool_mean_pairs(const uint8_t* images,uint8_t* dst,unsigned count) {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
    static constexpr auto indices=[] {
        std::array<uint8_t,64> p{};
        for(unsigned y=0;y<2;++y) for(unsigned x=0;x<8;++x) {
            p[16*y+2*x]=uint8_t(y*32+3*x);
            p[16*y+2*x+1]=uint8_t(y*32+3*x+2);
        }
        return p;
    }();
    const auto idx=_mm512_loadu_si512(indices.data());
    auto rows=[](const uint8_t* p) {
        const auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+84));
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
    };
    auto horizontal=[&](__m512i v) {
        const auto pairs=_mm512_castsi512_si256(_mm512_permutexvar_epi8(idx,v));
        return _mm256_maddubs_epi16(pairs,_mm256_set1_epi8(1));
    };
    for(unsigned n=0;n<count;++n) for(unsigned y=0;y<8;y+=2) {
        const uint8_t* top=images+784*n+(2+3*y)*28+2;
        const auto a=rows(top),b=rows(top+56);
        auto summed=_mm256_add_epi16(horizontal(_mm512_avg_epu8(a,b)),_mm256_set1_epi16(1));
        if constexpr(Correct) {
            const auto odd=_mm512_and_si512(_mm512_xor_si512(a,b),_mm512_set1_epi8(1));
            const auto any=_mm256_min_epu16(horizontal(odd),_mm256_set1_epi16(1));
            summed=_mm256_sub_epi16(summed,any);
        }
        const auto mean=_mm256_srli_epi16(summed,FourBit?5:1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+64*n+8*y),_mm256_cvtusepi16_epi8(mean));
    }
#else
    for(unsigned n=0;n<count;++n) for(unsigned y=0;y<8;++y) for(unsigned x=0;x<8;++x) {
        const uint8_t* p=images+784*n+(2+3*y)*28+2+3*x;
        const unsigned left=p[0]+p[56],right=p[2]+p[58];
        unsigned value=(left+1)/2+(right+1)/2+1;
        if constexpr(Correct) value-=(left|right)&1;
        dst[n*64+y*8+x]=uint8_t(value>>(FourBit?5:1));
    }
#endif
}
