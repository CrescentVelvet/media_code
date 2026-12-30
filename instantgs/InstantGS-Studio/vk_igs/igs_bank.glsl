// 32 neighbouring splats have one contiguous plane for each vec4.
// Layout stays 352 bytes per splat. No truncation or packing of floats.
#ifdef IGS_BANK
layout(std430,set=0,binding=0) buffer GaussBuf { uvec4 bank[]; };
#ifdef K_DENS_APPLY
layout(std430,set=0,binding=8) writeonly buffer NextBuf { uvec4 childBank[]; };
#endif
uint bank_at(uint i) {return (i&~31u)*22u+(i&31u);}
#define GET_G(i,f,n) uintBitsToFloat(bank[bank_at(i)+32u*(n)])
#define GET_FLAGS(i) bank[bank_at(i)+32u*7u]

GaussGpu load_gauss(uint i) {
    uint b=bank_at(i);
    GaussGpu g;
    g.pSigma=uintBitsToFloat(bank[b+0u]);
    g.colorAlpha=uintBitsToFloat(bank[b+32u]);
    g.sh[0]=uintBitsToFloat(bank[b+64u]);
    g.sh[1]=uintBitsToFloat(bank[b+96u]);
    g.sh[2]=uintBitsToFloat(bank[b+128u]);
    g.stats0=uintBitsToFloat(bank[b+160u]);
    g.intervalGrad=uintBitsToFloat(bank[b+192u]);
    g.flags=bank[b+224u];
    g.corr=uintBitsToFloat(bank[b+544u]);
    g.axes=uintBitsToFloat(bank[b+576u]);
    g.quat=uintBitsToFloat(bank[b+608u]);
    g.quatM=uintBitsToFloat(bank[b+640u]);
    g.quatV=uintBitsToFloat(bank[b+672u]);
    vec4 a;
    a=uintBitsToFloat(bank[b+256u]);
    g.m[0]=a.x; g.m[1]=a.y; g.m[2]=a.z; g.m[3]=a.w;
    a=uintBitsToFloat(bank[b+288u]);
    g.m[4]=a.x; g.m[5]=a.y; g.m[6]=a.z; g.m[7]=a.w;
    a=uintBitsToFloat(bank[b+320u]);
    g.m[8]=a.x; g.m[9]=a.y; g.m[10]=a.z; g.m[11]=a.w;
    a=uintBitsToFloat(bank[b+352u]);
    g.m[12]=a.x; g.m[13]=a.y; g.m[14]=a.z; g.m[15]=a.w;
    a=uintBitsToFloat(bank[b+384u]);
    g.m[16]=a.x; g.m[17]=a.y; g.v[0]=a.z; g.v[1]=a.w;
    a=uintBitsToFloat(bank[b+416u]);
    g.v[2]=a.x; g.v[3]=a.y; g.v[4]=a.z; g.v[5]=a.w;
    a=uintBitsToFloat(bank[b+448u]);
    g.v[6]=a.x; g.v[7]=a.y; g.v[8]=a.z; g.v[9]=a.w;
    a=uintBitsToFloat(bank[b+480u]);
    g.v[10]=a.x; g.v[11]=a.y; g.v[12]=a.z; g.v[13]=a.w;
    a=uintBitsToFloat(bank[b+512u]);
    g.v[14]=a.x; g.v[15]=a.y; g.v[16]=a.z; g.v[17]=a.w;
    return g;
}
#ifdef K_DENS_APPLY
#define DST_BANK childBank
#else
#define DST_BANK bank
#endif
void store_gauss(uint i, GaussGpu g) {
    uint b=bank_at(i);
    DST_BANK[b+0u]=floatBitsToUint(g.pSigma);
    DST_BANK[b+32u]=floatBitsToUint(g.colorAlpha);
    DST_BANK[b+64u]=floatBitsToUint(g.sh[0]);
    DST_BANK[b+96u]=floatBitsToUint(g.sh[1]);
    DST_BANK[b+128u]=floatBitsToUint(g.sh[2]);
    DST_BANK[b+160u]=floatBitsToUint(g.stats0);
    DST_BANK[b+192u]=floatBitsToUint(g.intervalGrad);
    DST_BANK[b+224u]=g.flags;
    DST_BANK[b+544u]=floatBitsToUint(g.corr);
    DST_BANK[b+576u]=floatBitsToUint(g.axes);
    DST_BANK[b+608u]=floatBitsToUint(g.quat);
    DST_BANK[b+640u]=floatBitsToUint(g.quatM);
    DST_BANK[b+672u]=floatBitsToUint(g.quatV);
    DST_BANK[b+256u]=floatBitsToUint(vec4(g.m[0],g.m[1],g.m[2],g.m[3]));
    DST_BANK[b+288u]=floatBitsToUint(vec4(g.m[4],g.m[5],g.m[6],g.m[7]));
    DST_BANK[b+320u]=floatBitsToUint(vec4(g.m[8],g.m[9],g.m[10],g.m[11]));
    DST_BANK[b+352u]=floatBitsToUint(vec4(g.m[12],g.m[13],g.m[14],g.m[15]));
    DST_BANK[b+384u]=floatBitsToUint(vec4(g.m[16],g.m[17],g.v[0],g.v[1]));
    DST_BANK[b+416u]=floatBitsToUint(vec4(g.v[2],g.v[3],g.v[4],g.v[5]));
    DST_BANK[b+448u]=floatBitsToUint(vec4(g.v[6],g.v[7],g.v[8],g.v[9]));
    DST_BANK[b+480u]=floatBitsToUint(vec4(g.v[10],g.v[11],g.v[12],g.v[13]));
    DST_BANK[b+512u]=floatBitsToUint(vec4(g.v[14],g.v[15],g.v[16],g.v[17]));
}
#undef DST_BANK
#else
layout(std430,set=0,binding=0) buffer GaussBuf { GaussGpu gauss[]; };
#define GET_G(i,f,n) gauss[i].f
#define GET_FLAGS(i) gauss[i].flags
#define load_gauss(i) gauss[i]
#ifdef K_DENS_APPLY
layout(std430,set=0,binding=8) writeonly buffer NextBuf { GaussGpu nextGauss[]; };
#define store_gauss(i,g) nextGauss[i]=g
#else
#define store_gauss(i,g) gauss[i]=g
#endif
#endif
