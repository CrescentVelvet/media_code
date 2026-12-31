// Optional FP32 SH2/3. 22 x vec4 is the base GaussGpu, followed by
// contiguous RGB planes for each triplet (coefficient, Adam m, Adam v).
uint shIndex(uint i,uint k) { return (22u+3u*k)*kMaxGauss+i; }
#ifdef K_BASE_B
uint shCount() {return 0u;}
#elif defined(K_FIVE_B)
uint shCount() {return 5u;}
#elif defined(K_HIRED_B)
// The host selects this variant only after activation of the last SH band.
uint shCount() {return 12u;}
#else
uint shCount() {return (pc.options>>24u)&15u;}
#endif

#ifdef K_SH_APPLY
void moveHigher(uint i,uint dst,bool born) {
    for(uint k=0u;k<shCount();++k) {
        uint a=shIndex(i,k), b=shIndex(dst,k);
        childBank[b]=bank[a];
        childBank[b+kMaxGauss]=born?uvec4(0u):bank[a+kMaxGauss];
        childBank[b+2u*kMaxGauss]=born?uvec4(0u):bank[a+2u*kMaxGauss];
    }
}
#else
float shBasis(uint k,vec3 d) {
    float x=d.x,y=d.y,z=d.z,xx=x*x,yy=y*y,zz=z*z;
    switch(k) {
        case 0u:return 1.09254843*x*y;
        case 1u:return -1.09254843*y*z;
        case 2u:return 0.315391565*(2.0*zz-xx-yy);
        case 3u:return -1.09254843*x*z;
        case 4u:return 0.546274215*(xx-yy);
        case 5u:return -0.59004359*y*(3.0*xx-yy);
        case 6u:return 2.89061144*x*y*z;
        case 7u:return -0.45704580*y*(4.0*zz-xx-yy);
        case 8u:return 0.37317633*z*(2.0*zz-3.0*xx-3.0*yy);
        case 9u:return -0.45704580*x*(4.0*zz-xx-yy);
        case 10u:return 1.44530572*z*(xx-yy);
        default:return -0.59004359*x*(xx-3.0*yy);
    }
}
#ifdef IGS_GROUP_SH
// Store four consecutive bases of one colour in a vec4. SH3 has 12 new
// coefficients: nine planes without unused lanes, versus twelve RGB planes.
// During SH2 the last three lanes of group 1 are still zero.
vec4 groupBasis(uint k,vec3 d) {
    if(k==0u) return vec4(shBasis(0u,d),shBasis(1u,d),shBasis(2u,d),shBasis(3u,d));
    if(k==4u) {
        if(shCount()==5u) return vec4(shBasis(4u,d),0,0,0);
        return vec4(shBasis(4u,d),shBasis(5u,d),shBasis(6u,d),shBasis(7u,d));
    }
    return vec4(shBasis(8u,d),shBasis(9u,d),shBasis(10u,d),shBasis(11u,d));
}
#endif
#ifdef K_SH_ADAM
// Private to a reduction invocation. Zero also handles visibility in A only.
// The first view's gradient is already in the parameter buffer. Keep both
// gradients until this update to avoid subtracting nearly equal FP32 values.
vec3 dcA=vec3(0.0),dcB=vec3(0.0);
vec3 viewDir(vec3 pos,uint id) {
    vec3 d=pos-views[id].eye.xyz;
    float len=length(d);
    return len<1e-8?vec3(0,0,1):d/len;
}
#ifdef IGS_GROUP_SH
void adamPlane(uint i,uint plane,vec4 grad,vec2 ic,float rate) {
    uint j=shIndex(i,plane);
    vec4 m=0.6*uintBitsToFloat(bank[j+kMaxGauss])+0.4*grad;
    vec4 v=0.9985*uintBitsToFloat(bank[j+2u*kMaxGauss])+0.0015*grad*grad;
    vec4 t=uintBitsToFloat(bank[j])-rate*(m*ic.x)/(sqrt(v*ic.y)+1e-8);
    bank[j]=floatBitsToUint(t);
    bank[j+kMaxGauss]=floatBitsToUint(m);
    bank[j+2u*kMaxGauss]=floatBitsToUint(v);
}
#endif
#ifdef K_PLANES_B
void adamTriplet(uint i,uint k,vec3 da,vec3 db,vec2 ic,float invViews,float rate) {
    vec4 a=groupBasis(k,da),b=groupBasis(k,db);
    uint plane=3u*(k>>2u);
    adamPlane(i,plane,   (dcA.x*a+dcB.x*b)*invViews,ic,rate);
    adamPlane(i,plane+1u,(dcA.y*a+dcB.y*b)*invViews,ic,rate);
    adamPlane(i,plane+2u,(dcA.z*a+dcB.z*b)*invViews,ic,rate);
}
#endif
void updateHigher(uint i,vec3 pos,vec2 ic,float invViews,float rate) {
    if (shCount()==0u) return;
    vec3 da=viewDir(pos,(pc.options>>16u)&63u),db=viewDir(pos,pc.u1);
#ifdef K_PLANES_B
    // SH2 uses two groups with the final three lanes masked by groupBasis.
    // Never touch the third group before SH3 is active.
    adamTriplet(i,0u,da,db,ic,invViews,rate);
    adamTriplet(i,4u,da,db,ic,invViews,rate);
#ifndef K_FIVE_B
    adamTriplet(i,8u,da,db,ic,invViews,rate);
#endif
#elif defined(IGS_GROUP_SH)
    for(uint k=0u;k<shCount();k+=4u) {
        vec4 a=groupBasis(k,da),b=groupBasis(k,db);
        for(uint c=0u;c<3u;++c) {
            adamPlane(i,3u*(k>>2u)+c,(dcA[c]*a+dcB[c]*b)*invViews,ic,rate);
        }
    }
#else
    for(uint k=0u;k<shCount();++k) {
        uint j=shIndex(i,k);
        vec3 grad=(dcA*shBasis(k,da)+dcB*shBasis(k,db))*invViews;
        vec3 m=0.6*uintBitsToFloat(bank[j+kMaxGauss]).xyz+0.4*grad;
        vec3 v=0.9985*uintBitsToFloat(bank[j+2u*kMaxGauss]).xyz+0.0015*grad*grad;
        vec3 c=uintBitsToFloat(bank[j]).xyz-rate*(m*ic.x)/(sqrt(v*ic.y)+1e-8);
        bank[j]=floatBitsToUint(vec4(c,0.0));
        bank[j+kMaxGauss]=floatBitsToUint(vec4(m,0.0));
        bank[j+2u*kMaxGauss]=floatBitsToUint(vec4(v,0.0));
    }
#endif
}
#endif
#endif
