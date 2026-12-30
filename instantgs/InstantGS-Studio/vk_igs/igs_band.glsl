// One subgroup produces a 28x6 rectangle with a two-pixel halo.
// BAND folds both 3x3 passes into one dispatch. AXIS keeps affine_ssim
// and reuses its three coefficient rows in registers during the adjoint.
// Clamping the window centre BEFORE taking a tap preserves edge replication.
vec3 horizontal(vec3 v, uint l, uint r) {
    return kSsimSide*(subgroupShuffle(v,l)+subgroupShuffle(v,r))+kSsimEdge*v;
}

void band_loss() {
    uint width=pc.u0, lane=gl_SubgroupInvocationID;
    int origin=int(gl_WorkGroupID.x)*28-2, upper=int(width)-1;
    int x=clamp(origin+int(lane),0,upper);
    uint l=uint(clamp(max(x-1,0)-origin,0,31));
    uint r=uint(clamp(min(x+1,upper)-origin,0,31));
    uint first=gl_WorkGroupID.y*6u;
    bool owned=lane>=2u && lane<30u;
    vec3 a0=vec3(0),a1=a0,b0=a0,b1=a0,c0=a0,c1=a0;
    float err=0.0;
    for(int i=0;i<8;++i) {
        int y=clamp(int(first)+i-1,0,upper);
        uint p=uint(y)*width+uint(x);
        vec3 da,db,dc;
#ifdef K_LOSS_BAND
        vec3 sx=vec3(0),sy=sx,sxx=sx,syy=sx,sxy=sx;
        const float wc=kSsimSide*kSsimSide, we=kSsimSide*kSsimEdge, wm=kSsimEdge*kSsimEdge;
#define BTAP(F,T,W) { vec3 f=(F),t=(T); sx+=f*(W); sy+=t*(W); sxx+=(f*f)*(W); syy+=(t*t)*(W); sxy+=(f*t)*(W); }
#define BROW(P,S,M) { uint at=(P); vec3 u=work[kWorkFinal*kMaxN+at].xyz,v=targets[pc.u1+at].xyz; \
    BTAP(subgroupShuffle(u,l),subgroupShuffle(v,l),S) BTAP(u,v,M) BTAP(subgroupShuffle(u,r),subgroupShuffle(v,r),S) }
        BROW(uint(max(y-1,0))*width+uint(x),wc,we)
        BROW(p,we,wm)
        BROW(uint(min(y+1,upper))*width+uint(x),wc,we)
#undef BROW
#undef BTAP
        vec3 mx,my;
        finish_ssim(sx,sy,sxx,syy,sxy,mx,my,da,db,dc);
        db*=2.0;
        da=fma(-dc,my,fma(-db,mx,da));
#else
        da=work[kWorkDA*kMaxN+p].xyz;
        db=work[kWorkDB*kMaxN+p].xyz;
        dc=work[kWorkDC*kMaxN+p].xyz;
#endif
        vec3 a=horizontal(da,l,r),b=horizontal(db,l,r),c=horizontal(dc,l,r);
        if(i>=2 && owned) {
            uint pix=(first+uint(i-2))*width+uint(x);
            vec3 px=work[kWorkFinal*kMaxN+pix].xyz, py=targets[pc.u1+pix].xyz;
            vec3 sa=kSsimSide*(a0+a)+kSsimEdge*a1;
            vec3 sb=kSsimSide*(b0+b)+kSsimEdge*b1;
            vec3 sc=kSsimSide*(c0+c)+kSsimEdge*c1;
            vec3 gs=fma(sb,px,fma(sc,py,sa)),d=px-py;
            err+=dot(d,d);
            vec3 base=sign(d)*(pc.f0>0.0?pc.f0:enabled(kDssim)?0.0:0.35)+12.0*d;
            work[kWorkLoss*kMaxN+pix]=vec4(base-gs*(pc.f1>0.0?pc.f1:enabled(kDssim)?2.0:1.3),0);
        }
        a0=a1; a1=a; b0=b1; b1=b; c0=c1; c1=c;
    }
    float sum=subgroupAdd(err);
    if(lane==0u)
        work[kWorkMse*kMaxN+gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x]=vec4(sum,0,0,0);
}
