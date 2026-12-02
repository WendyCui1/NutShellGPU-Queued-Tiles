// Bounded warp matrix instruction. Accumulate in increasing K order, including
// masked output tails. A, B and D refer only to verified ranges in warp scratch.
#if defined(__AVX512F__)
template<unsigned Rows, unsigned Vecs>
static void block_gemm_avx512(const float* a,const float* b,const float* bias,float* dst,
                              unsigned cols,unsigned depth,unsigned ldb,unsigned ldd,
                              bool column_bias,bool relu) {
    __m512 acc[Rows][Vecs];
    const unsigned tail=cols-16*(Vecs-1);
    const __mmask16 last=__mmask16((1u<<tail)-1);
    for(unsigned m=0;m<Rows;++m) for(unsigned v=0;v<Vecs;++v) {
        const auto mask=v+1==Vecs?last:__mmask16(0xffff);
        acc[m][v]=column_bias?_mm512_maskz_loadu_ps(mask,bias+16*v):_mm512_set1_ps(bias[m]);
    }
    for(unsigned k=0;k<depth;++k) {
        __m512 inputs[Vecs];
        for(unsigned v=0;v<Vecs;++v) {
            const auto mask=v+1==Vecs?last:__mmask16(0xffff);
            inputs[v]=_mm512_maskz_loadu_ps(mask,b+k*ldb+16*v);
        }
        for(unsigned m=0;m<Rows;++m) {
            const __m512 scale=_mm512_set1_ps(a[m*depth+k]);
            for(unsigned v=0;v<Vecs;++v) acc[m][v]=_mm512_fmadd_ps(scale,inputs[v],acc[m][v]);
        }
    }
    for(unsigned m=0;m<Rows;++m) for(unsigned v=0;v<Vecs;++v) {
        auto val=acc[m][v];
        if(relu) val=_mm512_mask_mov_ps(val,_mm512_cmp_ps_mask(val,_mm512_setzero_ps(),_CMP_LT_OQ),_mm512_setzero_ps());
        const auto mask=v+1==Vecs?last:__mmask16(0xffff);
        _mm512_mask_storeu_ps(dst+m*ldd+16*v,mask,val);
    }
}
template<unsigned Rows>
static void gemm_width(const float* a,const float* b,const float* bias,float* dst,
                       unsigned cols,unsigned depth,unsigned ldb,unsigned ldd,bool cb,bool relu) {
    switch((cols+15)/16) {
    case 1: block_gemm_avx512<Rows,1>(a,b,bias,dst,cols,depth,ldb,ldd,cb,relu); break;
    case 2: block_gemm_avx512<Rows,2>(a,b,bias,dst,cols,depth,ldb,ldd,cb,relu); break;
    case 3: block_gemm_avx512<Rows,3>(a,b,bias,dst,cols,depth,ldb,ldd,cb,relu); break;
    case 4: block_gemm_avx512<Rows,4>(a,b,bias,dst,cols,depth,ldb,ldd,cb,relu); break;
    }
}
#endif
static void block_gemm(const float* a,const float* b,const float* bias,float* dst,unsigned rows,
                       unsigned cols,unsigned depth,unsigned ldb,unsigned ldd,bool cb,bool relu) {
    unsigned m=0;
#if defined(__AVX512F__)
    for(;m+4<=rows;m+=4)
        gemm_width<4>(a+m*depth,b,bias+(cb?0:m),dst+m*ldd,cols,depth,ldb,ldd,cb,relu);
    if(m+2<=rows) {
        gemm_width<2>(a+m*depth,b,bias+(cb?0:m),dst+m*ldd,cols,depth,ldb,ldd,cb,relu);
        m+=2;
    }
#endif
    for(;m<rows;++m) for(unsigned n=0;n<cols;++n) {
        float value=bias[cb?n:m];
        for(unsigned k=0;k<depth;++k) value=std::fma(a[m*depth+k],b[k*ldb+n],value);
        dst[m*ldd+n]=(relu && value<0.f)?0.f:value;
    }
}
