// Pack the two folded projection panels from the original FP32 convolution
// weights. Preserve each dot product's reduction order and the model's scales.
std::vector<uint32_t> pack_compact32(const std::vector<float>& raw,float step,float pixel_step) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
    const float* first_bias=raw.data()+256;
    const float* second=first_bias+16;
    const float* second_bias=second+32*64;
    const float* head=second_bias+32;
    const float* head_bias=head+320;
    constexpr unsigned first_words=576,head_words=148;
    std::vector<uint32_t> packed(first_words+head_words,0);
    auto quantized=[](__m512 row,float scale) {
        const auto q=_mm512_cvtps_epi32(_mm512_div_ps(row,_mm512_set1_ps(scale)));
        return _mm512_cvtsepi32_epi8(q);
    };
    auto absvec=[](__m512 v) {
        return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v),_mm512_set1_epi32(0x7fffffff)));
    };
    for(unsigned c=0;c<32;++c) {
        float bias=second_bias[c];
        __m512 folded[4],maximum=_mm512_setzero_ps();
        for(unsigned p=0;p<4;++p) {
            auto row=_mm512_setzero_ps();
            for(unsigned k=0;k<16;++k) {
                const float coeff=second[(c*4+p)*16+k];
                row=_mm512_add_ps(row,_mm512_mul_ps(_mm512_set1_ps(coeff),_mm512_loadu_ps(raw.data()+k*16)));
                bias+=coeff*first_bias[k];
            }
            folded[p]=row;
            maximum=_mm512_max_ps(maximum,absvec(row));
        }
        const float peak=_mm512_reduce_max_ps(maximum),ws=peak==0?1:peak/127;
        for(unsigned p=0;p<4;++p) {
            uint32_t groups[4];
            _mm_storeu_si128(reinterpret_cast<__m128i*>(groups),quantized(folded[p],ws));
            for(unsigned y=0;y<4;++y) packed[((p/2)*8+(p%2)+2*y)*32+c]=groups[y];
        }
        packed[512+c]=bits(pixel_step*ws/step);
        packed[544+c]=bits(bias/step);
    }
    for(unsigned c=0;c<10;++c) {
        const auto lo=_mm512_loadu_ps(head+c*32),hi=_mm512_loadu_ps(head+c*32+16);
        const float peak=_mm512_reduce_max_ps(_mm512_max_ps(absvec(lo),absvec(hi)));
        const float ws=peak==0?1:peak/127;
        uint32_t groups[8];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(groups),quantized(lo,ws));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(groups+4),quantized(hi,ws));
        for(unsigned k=0;k<8;++k) packed[first_words+k*16+c]=groups[k];
        packed[first_words+128+c]=bits(step*ws);
        packed[first_words+138+c]=bits(head_bias[c]);
    }
    return packed;
#else
    return quantize(fold_convolutions(raw,4,32),{step},false,true,true,32,pixel_step);
#endif
}
