// FP32 handoff between the two eyes, five 16-byte planes per Gaussian.
// Only eye A writes. A stale token means this Gaussian was invisible in A.
// Store the three SH1 basis values once, instead of nine basis*dc products.
// SH2/3 still use the two independent colour gradients in igs_higher.glsl.
#ifdef K_COMPACT_A
void savePair(uint i,PParamGpu a,vec3 basis) {
    pairData[i]=uvec4(floatBitsToUint(basis),pc.u3);
    pairData[kMaxGauss+i]=floatBitsToUint(a.dp);
    pairData[2u*kMaxGauss+i]=floatBitsToUint(a.dcolor);
    pairData[3u*kMaxGauss+i]=floatBitsToUint(a.misc);
    pairData[4u*kMaxGauss+i]=floatBitsToUint(vec4(a.dsh[0].w,a.dsh[1].w,a.dsh[2].w,a.gradDir.w));
}
#else
bool pairPresent(uint i) {return pairData[i].w==pc.u3;}
PParamGpu loadPair(uint i) {
    PParamGpu a;
    vec3 basis=uintBitsToFloat(pairData[i].xyz);
    a.dp=uintBitsToFloat(pairData[kMaxGauss+i]);
    a.dcolor=uintBitsToFloat(pairData[2u*kMaxGauss+i]);
    a.misc=uintBitsToFloat(pairData[3u*kMaxGauss+i]);
    vec4 torque=uintBitsToFloat(pairData[4u*kMaxGauss+i]);
    for(int k=0;k<3;++k)a.dsh[k]=vec4(basis*a.dcolor[k],torque[k]);
    a.gradDir=vec4(a.dp.xyz,torque.w);
    a.flags=uvec4(1u,pc.u3,0u,0u);
    return a;
}
#endif
