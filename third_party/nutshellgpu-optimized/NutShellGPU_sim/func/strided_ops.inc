// Mean over each 2x2 byte window (round halves up). Pack adjacent 2x2
// windows into NHWC groups of four for a subsequent 1x1 matrix product.
static void pool_pack4(const uint8_t* src,uint8_t* dst,unsigned side,unsigned images) {
    for(unsigned n=0;n<images;++n) for(unsigned y=0;y<side;y+=4) {
        const uint8_t* rows=src+n*side*side+y*side;
        uint8_t* packed=dst+(n*side/4+y/4)*side;
#if defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(NUT_QUANT_SCALAR)
        if(side==28) {
            auto reduce=[&](const uint8_t* r) {
                const auto ones=_mm256_set1_epi8(1);
                auto a=_mm256_maddubs_epi16(_mm256_maskz_loadu_epi8(0x0fffffff,r),ones);
                auto b=_mm256_maddubs_epi16(_mm256_maskz_loadu_epi8(0x0fffffff,r+28),ones);
                auto mean=_mm256_srli_epi16(_mm256_add_epi16(_mm256_set1_epi16(2),_mm256_add_epi16(a,b)),2);
                return _mm256_cvtusepi16_epi8(mean);
            };
            const auto a=reduce(rows),b=reduce(rows+56);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(packed),_mm_unpacklo_epi16(a,b));
            _mm_mask_storeu_epi32(packed+16,7,_mm_unpackhi_epi16(a,b));
            continue;
        }
#endif
        for(unsigned x=0;x<side;x+=4) for(unsigned dy=0;dy<2;++dy) for(unsigned dx=0;dx<2;++dx) {
            const auto* p=rows+dy*2*side+x+dx*2;
            packed[x+dy*2+dx]=uint8_t((p[0]+p[1]+p[side]+p[side+1]+2)/4);
        }
    }
}
// Pool the centered 24x24 field. Emit nine 4x4 patches in row-major order.
static void pool_patch16(const uint8_t* src,uint8_t* dst,unsigned images) {
    for(unsigned n=0;n<images;++n) for(unsigned by=0;by<3;++by) {
        const auto* top=src+n*784+(2+8*by)*28+2;
        auto* out=dst+(n*3+by)*48;
#if defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(NUT_QUANT_SCALAR)
        __m128 row[4];
        for(unsigned y=0;y<4;++y) {
            const auto* in=top+56*y;
            const auto one=_mm256_set1_epi8(1);
            auto a=_mm256_maddubs_epi16(_mm256_maskz_loadu_epi8(0xffffff,in),one);
            auto b=_mm256_maddubs_epi16(_mm256_maskz_loadu_epi8(0xffffff,in+28),one);
            auto mean=_mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a,b),_mm256_set1_epi16(2)),2);
            row[y]=_mm_castsi128_ps(_mm256_cvtusepi16_epi8(mean));
        }
        _MM_TRANSPOSE4_PS(row[0],row[1],row[2],row[3]);
        for(unsigned j=0;j<3;++j) _mm_storeu_si128(reinterpret_cast<__m128i*>(out+j*16),_mm_castps_si128(row[j]));
#else
        for(unsigned j=0;j<3;++j) for(unsigned y=0;y<4;++y) for(unsigned x=0;x<4;++x) {
            const auto* p=top+8*j+56*y+2*x;
            out[j*16+y*4+x]=(p[0]+p[1]+p[28]+p[29]+2)/4;
        }
#endif
    }
}
static void stride_scalar(const uint8_t* x,const uint8_t* w,const float* scale,const float* bias,
                          uint8_t* dest,unsigned batch,unsigned h,unsigned k,unsigned stride,unsigned ci,
                          unsigned co,bool last) {
    const unsigned o=(h-k)/stride+1,pad=(co+15)/16*16;
    for(unsigned n=0;n<batch;++n) for(unsigned y=0;y<o;++y) for(unsigned col=0;col<o;++col)
        for(unsigned c=0;c<co;++c) {
            int sum=0;
            for(unsigned ky=0;ky<k;++ky) for(unsigned kx=0;kx<k;++kx) for(unsigned i=0;i<ci;++i) {
                unsigned q=(ky*k+kx)*ci+i;
                sum+=int(x[((n*h+y*stride+ky)*h+col*stride+kx)*ci+i])*
                     int(int8_t(w[(q/4*pad+c)*4+q%4]));
            }
            float val=float(sum)*scale[c]+bias[c];
            unsigned id=((n*o+y)*o+col)*co+c;
            if(last) std::memcpy(dest+4*id,&val,4);
            else dest[id]=requant(val);
        }
}
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
template<unsigned H,unsigned K,unsigned S,unsigned CI,unsigned CO,bool Last>
static void stride_vnni(const uint8_t* x,const uint8_t* w,const float* scale,const float* bias,
                        uint8_t* dest,unsigned batch) {
    constexpr unsigned O=(H-K)/S+1,blocks=(CO+15)/16;
    for(unsigned block=0;block<blocks;++block) {
        constexpr unsigned pad=blocks*16;
        const unsigned col=block*16, width=std::min(16u,CO-col);
        const __mmask16 mask=__mmask16((1u<<width)-1);
        const auto sc=_mm512_maskz_loadu_ps(mask,scale+col), bi=_mm512_maskz_loadu_ps(mask,bias+col);
        for(unsigned n=0;n<batch;++n) for(unsigned y=0;y<O;++y) for(unsigned j=0;j<O;++j) {
            auto sum=_mm512_setzero_si512();
            for(unsigned ky=0;ky<K;++ky) for(unsigned kx=0;kx<K;++kx) for(unsigned z=0;z<CI;z+=4) {
                const auto* pixel=x+((n*H+y*S+ky)*H+j*S+kx)*CI+z;
                const auto ww=_mm512_loadu_si512(w+4*((((ky*K+kx)*CI+z)/4)*pad+col));
                sum=_mm512_dpbusd_epi32(sum,_mm512_set1_epi32(packed_weight(pixel)),ww);
            }
            auto f=_mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(sum),sc),bi);
            unsigned id=((n*O+y)*O+j)*CO+col;
            if constexpr(Last) _mm512_mask_storeu_ps(dest+4*id,mask,f);
            else {
                f=_mm512_min_ps(_mm512_set1_ps(255.f),_mm512_max_ps(_mm512_setzero_ps(),f));
                const auto bytes=_mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(f));
                std::memcpy(dest+id,&bytes,width);
            }
        }
    }
}
#endif


static uint64_t sum_source_bytes(const uint8_t* bytes,size_t n) {
    size_t i=0; uint64_t result=0;
#if defined(__AVX512BW__) && !defined(NUT_QUANT_SCALAR)
    __m512i acc=_mm512_setzero_si512();
    for(;i+64<=n;i+=64)
        acc=_mm512_add_epi64(acc,_mm512_sad_epu8(_mm512_loadu_si512(bytes+i),_mm512_setzero_si512()));
    result=uint64_t(_mm512_reduce_add_epi64(acc));
#endif
    for(;i<n;++i) result+=bytes[i];
    return result;
}

// Threshold each 2x2 sum, then gather eight packed output channels from a
// shared 256-entry table for each nonoverlapping 2x4 binary receptive field.
static void binary_pool_lut(const uint8_t* image,uint8_t* out,unsigned count,
                            const uint8_t* table,unsigned threshold) {
    for(unsigned n=0;n<count;++n) for(unsigned y=2;y<26;y+=4) {
        const uint8_t* p=image+n*784+y*28+2;
        unsigned masks[2]{};
        for(unsigned r=0;r<2;++r,p+=56) {
#if defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(NUT_QUANT_SCALAR)
            const auto ones=_mm256_set1_epi8(1);
            auto upper=_mm256_maddubs_epi16(_mm256_maskz_loadu_epi8(0xffffff,p),ones);
            auto lower=_mm256_maddubs_epi16(_mm256_maskz_loadu_epi8(0xffffff,p+28),ones);
            masks[r]=_mm256_cmpge_epi16_mask(_mm256_add_epi16(upper,lower),_mm256_set1_epi16(threshold));
#else
            for(unsigned x=0;x<12;++x) {
                auto a=p+2*x;
                masks[r]|=unsigned(unsigned(a[0]+a[1]+a[28]+a[29])>=threshold)<<x;
            }
#endif
        }
        for(unsigned shift=0;shift<12;shift+=4) {
            unsigned code=((masks[0]>>shift)&15) | (((masks[1]>>shift)&15)<<4);
            std::memcpy(out,table+code*8,8);out+=8;
        }
    }
}

// Average a 2x2 dilated stencil (offsets 0,2) at stride three. The 8x8
// raster is entirely inside the centered 24x24 field of each 28x28 image.
template<bool QuantizeMean=false,bool CodesOnly=false,bool VerticalAverage=false,unsigned StoredRows=28,unsigned EdgePolicy=0>
static void dilated_pool8(const uint8_t* images,uint8_t* out,unsigned count) {
    for(unsigned n=0;n<count;++n) for(unsigned y=0;y<8;++y) {
        constexpr unsigned second=StoredRows==16?28:56;
        const unsigned row=StoredRows==28?2+3*y:(StoredRows==24?3*y:2*y);
        const uint8_t* top=images+n*(StoredRows*28)+row*28+2;
        if constexpr(EdgePolicy) {
            static_assert(StoredRows==28 && !QuantizeMean && !CodesOnly && !VerticalAverage);
            if(y==0 || y==7) {
                // Keep just the inward sample row, or sample the vertical midpoint.
                const auto* src=top+(EdgePolicy==1?(y==0?56:0):28);
#if defined(__AVX512VBMI__) && defined(__AVX512VL__) && !defined(NUT_QUANT_SCALAR)
                const auto pick=_mm256_setr_epi8(0,2,3,5,6,8,9,11,12,14,15,17,18,20,21,23,
                                                0,2,3,5,6,8,9,11,12,14,15,17,18,20,21,23);
                const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                const auto chosen=_mm256_castsi256_si128(_mm256_permutexvar_epi8(pick,v));
                const auto sum=_mm_maddubs_epi16(chosen,_mm_set1_epi8(1));
                const auto mean=_mm_srli_epi16(_mm_add_epi16(sum,_mm_set1_epi16(EdgePolicy==1?2:1)),EdgePolicy==1?2:1);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out),_mm_packus_epi16(mean,mean));
#else
                for(unsigned x=0;x<8;++x)
                    out[x]=uint8_t((src[3*x]+src[3*x+2]+(EdgePolicy==1?2:1))/(EdgePolicy==1?4:2));
#endif
                out+=8;
                continue;
            }
        }
#if defined(__AVX512VBMI__) && defined(__AVX512VL__) && !defined(NUT_QUANT_SCALAR)
        const auto pick=_mm256_setr_epi8(0,2,3,5,6,8,9,11,12,14,15,17,18,20,21,23,
                                        0,2,3,5,6,8,9,11,12,14,15,17,18,20,21,23);
        const auto ones=_mm_set1_epi8(1);
        auto pairs=[&](const uint8_t* row){
            __m256i data;
            if constexpr(StoredRows==28) data=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
            else data=_mm256_maskz_loadu_epi8(0x00ffffff,row);
            auto chosen=_mm256_permutexvar_epi8(pick,data);
            return _mm_maddubs_epi16(_mm256_castsi256_si128(chosen),ones);
        };
        __m128i mean;
        if constexpr(VerticalAverage) {
            const auto upper=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(top));
            const auto lower=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(top+second));
            const auto vertical=_mm256_avg_epu8(upper,lower);
            const auto chosen=_mm256_permutexvar_epi8(pick,vertical);
            const auto sum=_mm_maddubs_epi16(_mm256_castsi256_si128(chosen),ones);
            mean=_mm_srli_epi16(_mm_add_epi16(sum,_mm_set1_epi16(1)),5);
        } else {
            const auto sum=_mm_add_epi16(pairs(top),pairs(top+second));
            mean=_mm_srli_epi16(_mm_add_epi16(sum,_mm_set1_epi16(2)),QuantizeMean?6:2);
        }
        if constexpr(QuantizeMean && !CodesOnly) mean=_mm_add_epi16(mean,_mm_slli_epi16(mean,4));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out),_mm_packus_epi16(mean,mean));
#else
        for(unsigned x=0;x<8;++x) {
            const auto* q=top+x*3;
            const unsigned mean=(q[0]+q[2]+q[second]+q[second+2]+2)/4;
            if constexpr(VerticalAverage) {
                unsigned left=(q[0]+q[second]+1)/2, right=(q[2]+q[second+2]+1)/2;
                out[x]=uint8_t((left+right+1)/32);
            } else out[x]=uint8_t(QuantizeMean?(mean>>4)*(CodesOnly?1:17):mean);
        }
#endif
        out+=8;
    }
}

// Each 32-bit lane holds the four UINT8 samples of a single output.
// All eight windows of one row fit in two 32-byte source operands.
template<bool PixelQ4,bool PoolQ4,unsigned BlankPolicy=0,unsigned CodeBits=0>
static void row_dot_pool(const uint8_t* images,uint8_t* out,unsigned count) {
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && !defined(NUT_QUANT_SCALAR)
    const auto pick=_mm256_setr_epi8(
        0,2,32,34, 3,5,35,37, 6,8,38,40, 9,11,41,43,
        12,14,44,46, 15,17,47,49, 18,20,50,52, 21,23,53,55);
    for(unsigned n=0;n<count;++n) for(unsigned y=0;y<8;++y) {
        const uint8_t* top=images+784*n+(2+3*y)*28+2;
        const auto upper=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(top));
        const auto lower=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(top+56));
        if constexpr(BlankPolicy!=0) {
            if(BlankPolicy==2 || y==0 || y==7) {
                // Only bits participating in this stencil can prevent skipping.
                constexpr int8_t m=PixelQ4?-16:-1;
                const auto mask=_mm256_setr_epi8(m,0,m,m,0,m,m,0,m,m,0,m,m,0,m,m,
                                                0,m,m,0,m,m,0,m,0,0,0,0,0,0,0,0);
                if(_mm256_testz_si256(_mm256_or_si256(upper,lower),mask)) {
                    std::memset(out+64*n+8*y,0,8);
                    continue;
                }
            }
        }
        auto samples=_mm256_permutex2var_epi8(upper,pick,lower);
        if constexpr(CodeBits) {
            const auto high=_mm256_and_si256(samples,_mm256_set1_epi8(char(0xffu<<(8-CodeBits))));
            const auto sums=_mm256_dpbusd_epi32(_mm256_setzero_si256(),high,_mm256_set1_epi8(1));
            const auto codes=_mm256_srli_epi32(sums,8-CodeBits);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out+64*n+8*y),_mm256_cvtusepi32_epi8(codes));
            continue;
        }
        if constexpr(PixelQ4)
            samples=_mm256_and_si256(_mm256_srli_epi16(samples,4),_mm256_set1_epi8(15));
        const auto sum=_mm256_dpbusd_epi32(_mm256_setzero_si256(),samples,_mm256_set1_epi8(1));
        auto scaled=sum;
        if constexpr(PixelQ4) scaled=_mm256_add_epi32(sum,_mm256_slli_epi32(sum,4));
        const auto mean=_mm256_srli_epi32(_mm256_add_epi32(scaled,_mm256_set1_epi32(2)),PoolQ4?6:2);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out+64*n+8*y),_mm256_cvtusepi32_epi8(mean));
    }
#else
    if constexpr(PixelQ4 || CodeBits) {
        for(unsigned n=0;n<count;++n) for(unsigned y=0;y<8;++y) for(unsigned x=0;x<8;++x) {
            const auto* ptr=images+784*n+(2+3*y)*28+2+3*x;
            constexpr unsigned shift=CodeBits?8-CodeBits:4;
            const unsigned sum=(ptr[0]>>shift)+(ptr[2]>>shift)+(ptr[56]>>shift)+(ptr[58]>>shift);
            if constexpr(CodeBits) out[64*n+8*y+x]=uint8_t(sum);
            else out[64*n+8*y+x]=uint8_t((17*sum+2)/4);
        }
    } else dilated_pool8<PoolQ4,PoolQ4>(images,out,count);
#endif
}

// Two output rows of eight windows fit in one ZMM dot instruction. Each
// source operand consists of two short row spans; no 64-byte crop overread.
template<unsigned Bits,bool RoundU8=false,bool PoolCode=false,bool ExpandPixelQ4=false,bool CenterLoad=false,bool GatherStore=false,bool ByteExtract=false,unsigned LoadBias=0>
static void wide_pool(const uint8_t* images,uint8_t* out,unsigned count,unsigned image_tile,
                      unsigned streams=1,unsigned lead=0,unsigned line_step=128) {
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && !defined(NUT_QUANT_SCALAR)
    static_assert(!ByteExtract || (GatherStore && RoundU8 && Bits==8));
    auto make_indices=[](unsigned middle) {
        std::array<uint8_t,64> idx{};
        for(unsigned y=0;y<2;++y) for(unsigned x=0;x<8;++x) for(unsigned k=0;k<4;++k)
            if constexpr(CenterLoad) {
                // Outer rows occupy the low/high halves of operand A. Inner rows begin
                // at bytes 0 and 28 of the single 64-byte memory operand B.
                const unsigned tap_base[2][2]={{LoadBias?2u:0u,64+middle},{64+28+middle,32+(LoadBias?6u:0u)}};
                idx[y*32+4*x+k]=uint8_t(tap_base[y][k/2]+3*x+2*(k%2));
            } else idx[y*32+4*x+k]=uint8_t(y*32+3*x+2*(k%2)+64*(k/2));
        return idx;
    };
    const auto indices=make_indices(LoadBias?2:0);
    const auto odd_indices=make_indices(LoadBias==2?10:(LoadBias?2:0));
    const auto lookup=_mm512_loadu_si512(indices.data());
    const auto odd_lookup=_mm512_loadu_si512(odd_indices.data());
    auto combine=[](const uint8_t* p) {
        const auto first=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto next=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+84));
        return _mm512_inserti64x4(_mm512_castsi256_si512(first),next,1);
    };
    auto pool_values=[&](unsigned n,unsigned y) {
        const auto* top=images+n*784+(2+3*y)*28+2;
        __m512i values;
        if constexpr(CenterLoad) {
            const auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(top-(LoadBias?2:0)));
            const auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(top+140-(LoadBias?6:0)));
            const auto outer=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);
            const unsigned middle=LoadBias==2 && (y&2)?10:(LoadBias?2:0);
            values=_mm512_permutex2var_epi8(outer,(y&2)?odd_lookup:lookup,_mm512_loadu_si512(top+56-middle));
        } else values=_mm512_permutex2var_epi8(combine(top),lookup,combine(top+56));
        if constexpr(Bits<8) values=_mm512_and_si512(values,_mm512_set1_epi8(char(0xffu<<(8-Bits))));
        // In byte-extract mode byte 1 is exactly floor((sum+2)/4).
        auto sums=_mm512_dpbusd_epi32(_mm512_set1_epi32(ByteExtract?128:(GatherStore && RoundU8?2:0)),values,_mm512_set1_epi8(ByteExtract?64:1));
        if constexpr(ByteExtract) return sums;
        if constexpr(Bits<8) sums=_mm512_srli_epi32(sums,8-Bits);
        if constexpr(ExpandPixelQ4) sums=_mm512_add_epi32(sums,_mm512_slli_epi32(sums,4));
        if constexpr(GatherStore && RoundU8) sums=_mm512_srli_epi32(sums,2);
        else if constexpr(RoundU8 || ExpandPixelQ4 || PoolCode)
            sums=_mm512_srli_epi32(_mm512_add_epi32(sums,_mm512_set1_epi32(2)),PoolCode?6:2);
        return sums;
    };
    auto pool_pair=[&](unsigned n,unsigned y) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+n*64+y*8),_mm512_cvtusepi32_epi8(pool_values(n,y)));
    };
    if constexpr(GatherStore) {
        const auto order=_mm512_setr_epi32(0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15);
        const unsigned stride=(count+streams-1)/streams;
        for(unsigned off=0;off<stride;++off) for(unsigned n=off;n<count;n+=stride) {
            if constexpr(ByteExtract) {
                static constexpr auto lanes=[] {
                    std::array<uint8_t,64> v{};
                    for(unsigned i=0;i<64;++i) v[i]=uint8_t(4*(i%32)+1);
                    return v;
                }();
                const auto select=_mm512_loadu_si512(lanes.data());
                auto a=_mm512_permutex2var_epi8(pool_values(n,0),select,pool_values(n,2));
                auto b=_mm512_permutex2var_epi8(pool_values(n,4),select,pool_values(n,6));
                _mm512_storeu_si512(out+64*n,_mm512_shuffle_i64x2(a,b,0x44));
                continue;
            }
            auto top=_mm512_packus_epi32(pool_values(n,0),pool_values(n,2));
            auto bottom=_mm512_packus_epi32(pool_values(n,4),pool_values(n,6));
            auto packed=_mm512_packus_epi16(top,bottom);
            _mm512_storeu_si512(out+64*n,_mm512_permutexvar_epi32(order,packed));
        }
        return;
    }
    if constexpr(CenterLoad) {
        if(streams>1 || lead) {
            const unsigned length=(count+streams-1)/streams;
            for(unsigned offset=0;offset<length;++offset) {
                for(unsigned start=0;start+offset<count;start+=length) {
                    const unsigned n=start+offset;
                    if(lead && offset+lead<length && n+lead<count) {
                        const auto* next=images+size_t(n+lead)*784;
                        // First and last rows of the centered stencil lie within these offsets.
                        for(unsigned pos=58;pos<=725;pos+=line_step) __builtin_prefetch(next+pos,0,3);
                    }
                    for(unsigned y=0;y<8;y+=2) pool_pair(n,y);
                }
            }
            return;
        }
    }
    if(image_tile==1) {
        for(unsigned n=0;n<count;++n) for(unsigned y=0;y<8;y+=2) pool_pair(n,y);
    } else {
        for(unsigned start=0;start<count;start+=image_tile) {
            const unsigned end=std::min(count,start+image_tile);
            for(unsigned y=0;y<8;y+=2) for(unsigned n=start;n<end;++n) pool_pair(n,y);
        }
    }
#else
    if constexpr(RoundU8 || PoolCode || ExpandPixelQ4) row_dot_pool<ExpandPixelQ4,PoolCode>(images,out,count);
    else row_dot_pool<false,false,0,Bits>(images,out,count);
#endif
}

#if defined(NUT_Q4_ROW_PAIR) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && !defined(NUT_QUANT_SCALAR)
template<bool Packed>
static void quant_pool4_pair(const uint8_t* images,uint8_t* out,unsigned count) {
    constexpr unsigned pitch=Packed?14:28;
    // Each 32-bit lane holds the four unsigned samples of one output pixel.
    // Addresses are relative to the cropped input, whose column 2 is even.
    static constexpr auto offsets=[] {
        std::array<uint8_t,64> idx{};
        for(unsigned lane=0;lane<16;++lane) for(unsigned tap=0;tap<4;++tap) {
            unsigned row=(lane/8)*3+(tap/2)*2;
            unsigned x=(lane%8)*3+(tap%2)*2;
            idx[4*lane+tap]=row*pitch+(Packed?x/2:x);
        }
        return idx;
    }();
    const auto indices=_mm512_loadu_si512(offsets.data());
    const auto zeros=_mm512_setzero_si512();
    for(unsigned n=0;n<count;++n) for(unsigned row=0;row<8;row+=2) {
        const uint8_t* base=images+n*28*pitch+(2+3*row)*pitch+(Packed?1:2);
        const auto first=_mm512_loadu_si512(base);
        __m512i samples;
        if constexpr(Packed) {
            const auto last=_mm512_maskz_loadu_epi8(0x3ffffu,base+64);
            samples=_mm512_permutex2var_epi8(first,indices,last);
            // Consecutive outputs start alternately on low and high nibbles.
            samples=_mm512_mask_blend_epi8(0xf0f0f0f0f0f0f0f0ULL,samples,_mm512_srli_epi16(samples,4));
            samples=_mm512_and_si512(samples,_mm512_set1_epi8(15));
        } else {
            const auto second=_mm512_loadu_si512(base+64);
            const auto third=_mm512_loadu_si512(base+128);
            const auto first_two=_mm512_permutex2var_epi8(first,indices,second);
            const auto use_third=_mm512_movepi8_mask(indices);
            samples=_mm512_mask_permutexvar_epi8(first_two,use_third,indices,third);
            samples=_mm512_and_si512(samples,_mm512_set1_epi8(char(0xf0)));
        }
        auto sums=_mm512_dpbusd_epi32(zeros,samples,_mm512_set1_epi8(1));
        if constexpr(!Packed) sums=_mm512_srli_epi32(sums,4);
        const auto scaled=_mm512_add_epi32(sums,_mm512_slli_epi32(sums,4));
        const auto avg=_mm512_srli_epi32(_mm512_add_epi32(scaled,_mm512_set1_epi32(2)),2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out),_mm512_cvtusepi32_epi8(avg));
        out+=16;
    }
}
#endif

// Average the four dilated samples after quantizing each raw pixel to UINT4.
// The packed control uses the same nibble convention as online conversion.
template<bool Packed>
static void quant_pool4(const uint8_t* images,uint8_t* out,unsigned count) {
#if defined(NUT_Q4_ROW_PAIR) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && !defined(NUT_QUANT_SCALAR)
    quant_pool4_pair<Packed>(images,out,count);
    return;
#endif
    constexpr unsigned pitch=Packed?14:28;
    for(unsigned n=0;n<count;++n) for(unsigned y=0;y<8;++y) {
        const uint8_t* upper=images+n*28*pitch+(2+3*y)*pitch+(Packed?1:2);
#if defined(__AVX512VBMI__) && defined(__AVX512VL__) && !defined(NUT_QUANT_SCALAR)
        auto samples=[](const uint8_t* row) {
            const auto idx=_mm_setr_epi8(0,2,3,5,6,8,9,11,12,14,15,17,18,20,21,23);
            const auto sel=_mm256_castsi128_si256(idx);
            if constexpr(Packed) {
                const auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
                const auto low=_mm_and_si128(v,_mm_set1_epi8(15));
                const auto high=_mm_and_si128(_mm_srli_epi16(v,4),_mm_set1_epi8(15));
                const auto expanded=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(low,high)),_mm_unpackhi_epi8(low,high),1);
                return _mm256_castsi256_si128(_mm256_permutexvar_epi8(sel,expanded));
            } else {
                const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
                const auto bytes=_mm256_castsi256_si128(_mm256_permutexvar_epi8(sel,v));
                return _mm_and_si128(_mm_srli_epi16(bytes,4),_mm_set1_epi8(15));
            }
        };
        auto sums=_mm_add_epi16(_mm_maddubs_epi16(samples(upper),_mm_set1_epi8(1)),
                                _mm_maddubs_epi16(samples(upper+2*pitch),_mm_set1_epi8(1)));
        sums=_mm_add_epi16(sums,_mm_slli_epi16(sums,4));
        const auto avg=_mm_srli_epi16(_mm_add_epi16(sums,_mm_set1_epi16(2)),2);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out),_mm_packus_epi16(avg,avg));
#else
        auto pixel=[](const uint8_t* row,unsigned x) {
            if constexpr(Packed) return (row[x/2]>>(4*(x%2)))&15;
            else return row[x]>>4;
        };
        for(unsigned x=0;x<8;++x) {
            const unsigned j=3*x;
            const int sum=pixel(upper,j)+pixel(upper,j+2)+pixel(upper+2*pitch,j)+pixel(upper+2*pitch,j+2);
            out[x]=uint8_t((sum*17+2)/4);
        }
#endif
        out+=8;
    }
}
