// Unsigned activations, signed weights, exact int32 dots. Guest addresses
// and shapes are checked at decode/execute time in execute_tile.
static uint8_t requant(float x) {
    return uint8_t(std::nearbyint(std::max(0.f,std::min(255.f,x))));
}
static int32_t packed_weight(const uint8_t* p) {
    int32_t v;
    std::memcpy(&v,p,4);
    return v;
}
static void qconv_scalar(const uint8_t* input,const uint8_t* weight,const float* scale,
                         const float* bias,uint8_t* dst,unsigned h,unsigned k,unsigned ci,unsigned co) {
    const unsigned out=h-k+1, side=out/2, groups=(k+3)/4;
    for(unsigned c=0;c<co;++c) for(unsigned y=0;y<side;++y) for(unsigned x=0;x<side;++x) {
        int best=INT32_MIN;
        for(unsigned dy=0;dy<2;++dy) for(unsigned dx=0;dx<2;++dx) {
            int v=0;
            for(unsigned i=0;i<ci;++i) for(unsigned ky=0;ky<k;++ky) for(unsigned kx=0;kx<k;++kx) {
                const unsigned j=(((i*k+ky)*groups+kx/4)*co+c)*4+kx%4;
                v+=int(input[(i*h+2*y+dy+ky)*h+2*x+dx+kx])*int(int8_t(weight[j]));
            }
            best=std::max(best,v);
        }
        dst[(c*side+y)*side+x]=requant(float(best)*scale[c]+bias[c]);
    }
}
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && !defined(NUT_QUANT_SCALAR)
template<unsigned H,unsigned K,unsigned CI,unsigned CO>
static void qconv_vector(const uint8_t* input,const uint8_t* weight,const float* scale,
                         const float* bias,uint8_t* dst) {
    constexpr unsigned out=H-K+1, side=out/2, groups=(K+3)/4;
    alignas(64) static constexpr auto order=[] {
        std::array<uint8_t,64> idx{};
        for(unsigned n=0;n<16;++n) for(unsigned j=0;j<4;++j) idx[4*n+j]=n+j;
        return idx;
    }();
    const auto indices=_mm512_load_si512(order.data());
    for(unsigned y=0;y<out;y+=2) for(unsigned x=0;x<out;x+=16) {
        __m512i top[CO],bottom[CO];
        for(unsigned c=0;c<CO;++c) top[c]=bottom[c]=_mm512_setzero_si512();
        for(unsigned i=0;i<CI;++i) for(unsigned ky=0;ky<K;++ky) {
            const uint8_t* row=input+(i*H+y+ky)*H+x;
            const __mmask64 readmask=(uint64_t(1)<<(H-x))-1;
            const auto a=_mm512_maskz_loadu_epi8(readmask,row);
            const auto b=_mm512_maskz_loadu_epi8(readmask,row+H);
            for(unsigned g=0;g<groups;++g) {
                const auto ix=_mm512_add_epi8(indices,_mm512_set1_epi8(g*4));
                const auto u=_mm512_permutexvar_epi8(ix,a), v=_mm512_permutexvar_epi8(ix,b);
                for(unsigned c=0;c<CO;++c) {
                    const auto raw=uint32_t(packed_weight(weight+4*(((i*K+ky)*groups+g)*CO+c)));
                    constexpr unsigned tail=K%4;
                    const uint32_t mask=(tail && g+1==groups)?((uint32_t(1)<<(8*tail))-1):UINT32_MAX;
                    const auto w=_mm512_set1_epi32(raw&mask);
                    top[c]=_mm512_dpbusd_epi32(top[c],u,w);
                    bottom[c]=_mm512_dpbusd_epi32(bottom[c],v,w);
                }
            }
        }
        for(unsigned c=0;c<CO;++c) {
            auto m=_mm512_max_epi32(top[c],bottom[c]);
            m=_mm512_max_epi32(m,_mm512_shuffle_epi32(m,_MM_PERM_CDAB));
            m=_mm512_maskz_compress_epi32(0x5555,m);
            auto f=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(m),_mm512_set1_ps(scale[c])),_mm512_set1_ps(bias[c]));
            f=_mm512_min_ps(_mm512_set1_ps(255.f),_mm512_max_ps(_mm512_setzero_ps(),f));
            const auto bytes=_mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(f));
            const unsigned n=std::min(16u,out-x)/2;
            std::memcpy(dst+(c*side+y/2)*side+x/2,&bytes,n);
        }
    }
}
#endif
static void quant_dense(const uint8_t* x,const uint8_t* w,const float* scale,const float* bias,
                        uint8_t* out,unsigned depth,unsigned channels,bool logits) {
    for(unsigned c=0;c<channels;++c) {
        int dot=0;
#if defined(__AVX512VNNI__) && !defined(NUT_QUANT_SCALAR)
        auto sum=_mm512_setzero_si512();
        unsigned j=0;
        for(;j+64<=depth;j+=64)
            sum=_mm512_dpbusd_epi32(sum,_mm512_loadu_si512(x+j),_mm512_loadu_si512(w+c*depth+j));
        if(j<depth) {
            const __mmask64 mask=(uint64_t(1)<<(depth-j))-1;
            sum=_mm512_dpbusd_epi32(sum,_mm512_maskz_loadu_epi8(mask,x+j),_mm512_maskz_loadu_epi8(mask,w+c*depth+j));
        }
        dot=_mm512_reduce_add_epi32(sum);
#else
        for(unsigned j=0;j<depth;++j) dot+=int(x[j])*int(int8_t(w[c*depth+j]));
#endif
        const float value=float(dot)*scale[c]+bias[c];
        if(logits) std::memcpy(out+4*c,&value,4);
        else out[c]=requant(value);
    }
}
