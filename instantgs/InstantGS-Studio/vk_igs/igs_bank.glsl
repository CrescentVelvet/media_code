// 32 neighbouring splats have one contiguous plane for each vec4.
// Layout stays 352 bytes per splat. No truncation or packing of floats.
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
