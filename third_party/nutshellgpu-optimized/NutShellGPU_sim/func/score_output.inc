// Return ten unmodified FP32 logits and the first winning index.
#if defined(__AVX512F__) && !defined(NUT_QUANT_SCALAR)
static inline uint8_t argmax_scores10(__m512 row,const float* dest) {
    constexpr __mmask16 live=0x3ff;
    if(_mm512_mask_cmp_ps_mask(live,row,row,_CMP_UNORD_Q))
        return uint8_t(std::max_element(dest,dest+10)-dest);
    row=_mm512_mask_mov_ps(_mm512_set1_ps(-INFINITY),live,row);
    const auto maximum=_mm512_set1_ps(_mm512_reduce_max_ps(row));
    const unsigned winners=_mm512_mask_cmp_ps_mask(live,row,maximum,_CMP_EQ_OQ);
    return uint8_t(__builtin_ctz(winners));
}
static inline uint8_t store_scores10(__m512 row,float* dest) {
    _mm512_mask_storeu_ps(dest,0x3ff,row);
    return argmax_scores10(row,dest);
}
#endif
static void return_scores10(const float* src,float* dest,uint8_t* classes,unsigned rows) {
    for(unsigned i=0;i<rows;++i,src+=10,dest+=10) {
#if defined(__AVX512F__) && !defined(NUT_QUANT_SCALAR)
        classes[i]=store_scores10(_mm512_maskz_loadu_ps(0x3ff,src),dest);
#else
        std::memcpy(dest,src,10*sizeof(float));
        classes[i]=uint8_t(std::max_element(src,src+10)-src);
#endif
    }
}
