// GPU-only density events. The training dispatch has finished consuming all
// tile slots and gradients. Reuse those buffers for ranks and the next model.
// u0 live count, u1 capacity, u2 growth cap (zero for prune/reset only),
// u3 reset / warm / recycle / refill / rebalance. f0 alpha cutoff, f1 minimum
// world radius, f2 geometry flags, f3 growth fraction.
const uint dMeta = kTilesMetaOverflow + 5u;
const uint dNone = 0x7fffffffu, dWeak = 0x80000000u, dDead = 0xffffffffu;
const uint dBlocks = 5u * kMaxGauss;
bool densityBit(uint v) { return (pc.u3 & v) != 0u; }
void put4(uint i, uvec4 v) {
    for (uint k=0; k<4; ++k) gaussSlots[i+k] = v[k];
}
uvec4 get4(uint i) {
    return uvec4(gaussSlots[i],gaussSlots[i+1],gaussSlots[i+2],gaussSlots[i+3]);
}

#if defined(K_DENS_MARK)
shared uint count[3];
uint classify(uint i) {
    vec4 p=GET_G(i,pSigma,0u), c=GET_G(i,colorAlpha,1u);
    vec2 yz=GET_G(i,axes,18u).xy;
    uvec3 vis=GET_FLAGS(i).xyz;
    if (densityBit(32u)) {
        float avgAlpha=GET_G(i,corr,17u).z;
        if(avgAlpha>0.0) c.w=avgAlpha;
    }
    if (densityBit(1u)) c.w=clamp(c.w*0.90,0.005,0.98);
    float finiteCheck=dot(p.xyz,p.xyz)+dot(c.xyz,c.xyz)+p.w+c.w+yz.x+yz.y;
    if (isinf(finiteCheck) || isnan(finiteCheck) || (densityBit(2u) && vis.z==0u) || c.w<pc.f0) return dDead;
    if (pc.u2==0u || vis.y==0u) return dNone;
    vec3 scores=GET_G(i,stats0,5u).xyz;
    if (c.w<=0.08) {
        if (!densityBit(4u) || vis.x<6u || isinf(scores.x+scores.y) || isnan(scores.x+scores.y)) return dNone;
        float weak=max(0.0,max(scores.x/float(vis.x),scores.y/float(vis.y)));
        return dWeak | floatBitsToUint(weak);
    }
    if (max(max(p.w,yz.x),yz.y)<=pc.f1) return dNone;
    float rank=scores.y/float(vis.y+uint(densityBit(8u)));
    if (enabled(kAbsRank)) {
        // InstantGS long-axis consistency score, applied under the mobile
        // growth budget. Keep the extra zero observation of REFILL.
        float a=GET_G(i,stats0,5u).w;
        float t=clamp((scores.y+1e-8)/(a+1e-8),0.0,1.0);
        float t2=t*t,t4=t2*t2,t8=t4*t4;
        rank=(a/float(vis.y+1u))*(0.8+25.0*((t8*t4)*(t2*t)));
    }
    if (densityBit(16u) && scores.z>1.6) rank*=1.25;
    if ((pc.options&8u)!=0u) rank*=clamp(scores.z,0.5,3.0);
    if (!(rank>0.0) || isnan(rank) || isinf(rank)) return dNone;
    // Float bits are ordered for positive ranks. Both selections take the
    // smallest keys so that ties can be resolved by stable parallel scans.
    return dNone-floatBitsToUint(rank);
}
void main() {
    uint l=gl_LocalInvocationID.x, i=gl_GlobalInvocationID.x;
    if (l<3u) count[l]=0u;
    barrier();
    if (i<pc.u0) {
        uint key=classify(i);
        gaussSlots[i]=key;
        if (key!=dDead) {
            atomicAdd(count[0],1u);
            if (key!=dNone) atomicAdd(count[key<dWeak?1:2],1u);
        }
    }
    barrier();
    if (l<3u) atomicAdd(tileMeta[dMeta+l],count[l]);
}

#elif defined(K_DENS_CUT)
// Exact order statistic by four MSD radix digits. Eight histograms avoid
// serializing the exponent bucket. One group handles up to 120k keys. There
// is no per-Gaussian CPU readback, device-wide spinlock or floating atomic.
shared uint hist[2048];
shared uint digit[256];
shared uint chosen, residual, eligible;
uvec2 threshold(uint kind, uint n) {
    uint l=gl_LocalInvocationID.x;
    if (l==0u) { chosen=kind; residual=n; }
    barrier();
    uint mask=dWeak;
    for (int shift=24; shift>=0; shift-=8) {
        for (uint k=l;k<2048u;k+=256u) hist[k]=0u;
        barrier();
        uint old=chosen, at=residual;
        for (uint i=l;i<pc.u0;i+=256u) {
            uint key=gaussSlots[i];
            if ((key & mask)==old && key!=dNone && key!=dDead)
                atomicAdd(hist[((l & 7u)<<8u) + ((key>>shift)&255u)],1u);
        }
        barrier();
        uint v=0u;
        for (uint k=l; k<2048u; k+=256u) v+=hist[k];
        digit[l]=v;
        barrier();
        for (uint d=1u;d<256u;d*=2u) {
            uint sum=digit[l]+(l>=d ? digit[l-d]:0u);
            barrier();
            digit[l]=sum;
            barrier();
        }
        if (digit[l]>=at && digit[l]-v<at) {
            chosen=old | (l<<shift);
            residual=at-(digit[l]-v);
        }
        barrier();
        mask|=255u<<shift;
    }
    uvec2 result=uvec2(chosen,residual);
    barrier();
    return result;
}
void main() {
    uint l=gl_LocalInvocationID.x;
    uint live=tileMeta[dMeta], room=pc.u1-min(pc.u1,live);
    uint recycle=densityBit(4u) ? live/100u:0u;
    uint want=min(min(pc.u2,uint(float(live)*pc.f3)),
                  min(tileMeta[dMeta+1],room+min(recycle,tileMeta[dMeta+2])));
    uvec2 best=uvec2(0u), worst=uvec2(dWeak,0u);
    if (want!=0u) best=threshold(0u,want);
    if (want>room) {
        if (l==0u) eligible=0u;
        barrier();
        uint limit=dWeak|floatBitsToUint(0.1*uintBitsToFloat(dNone-best.x));
        uint local=0u;
        for (uint i=l;i<pc.u0;i+=256u) {
            uint k=gaussSlots[i];
            local+=uint(k>=dWeak && k<limit);
        }
        atomicAdd(eligible,local);
        barrier();
        if (eligible<want-room) {
            want=room+eligible;
            best=uvec2(0u);
            if (want!=0u) best=threshold(0u,want);
        }
        if (want>room) worst=threshold(dWeak,want-room);
    }
    if (l==0u) {
        tileMeta[dMeta+3]=best.x; tileMeta[dMeta+4]=best.y;
        tileMeta[dMeta+5]=worst.x; tileMeta[dMeta+6]=worst.y;
        tileMeta[dMeta+7]=want; tileMeta[dMeta+8]=want-min(room,want);
        tileMeta[dMeta+9]=live+min(room,want);
    }
}

#elif defined(K_DENS_SCAN) || defined(K_DENS_PREFIX)
shared uvec4 sums[256];
uvec4 inclusive(uvec4 x, uint l) {
    sums[l]=x;
    barrier();
    for (uint d=1u;d<256u;d*=2u) {
        if (l>=d) x+=sums[l-d];
        barrier();
        sums[l]=x;
        barrier();
    }
    return x;
}
#ifdef K_DENS_SCAN
void main() {
    uint i=gl_GlobalInvocationID.x, l=gl_LocalInvocationID.x;
    uint k=i<pc.u0 ? gaussSlots[i] : dDead;
    uint a=tileMeta[dMeta+3], b=tileMeta[dMeta+5];
    uvec4 v=inclusive(uvec4(k!=dDead && !(k>=dWeak && k<b),k<a,k==a,k==b),l);
    if (i<pc.u0) put4(kMaxGauss+4u*i,v);
    if (l==255u) put4(dBlocks+4u*gl_WorkGroupID.x,v);
}
#else
void main() {
    // At 160k the first pass has 625 blocks. Keep the same 256 lanes
    // and include a third block in each local exclusive prefix if needed.
    uint l=gl_LocalInvocationID.x, n=(pc.u0+255u)/256u;
    uint stride=n>512u?3u:2u, a=stride*l;
    uvec4 va=a<n ? get4(dBlocks+4u*a):uvec4(0u);
    uvec4 vb=a+1u<n ? get4(dBlocks+4u*a+4u):uvec4(0u);
    uvec4 vc=stride==3u && a+2u<n ? get4(dBlocks+4u*a+8u):uvec4(0u);
    uvec4 v=inclusive(va+vb+vc,l);
    if (a<n) put4(dBlocks+4u*a,v-va-vb-vc);
    if (a+1u<n) put4(dBlocks+4u*a+4u,v-vb-vc);
    if (stride==3u && a+2u<n) put4(dBlocks+4u*a+8u,v-vc);
    if (l==255u) {
        uint keep=v.x-min(v.w,tileMeta[dMeta+6]);
        uint children=v.y+min(v.z,tileMeta[dMeta+4]);
        if (keep+children!=tileMeta[dMeta+9] || children!=tileMeta[dMeta+7] ||
            keep+children>pc.u1 || keep>pc.u0 || children>keep)
            tileMeta[dMeta+10]=1u;
    }
}
#endif

#elif defined(K_DENS_APPLY)
void main() {
    uint i=gl_GlobalInvocationID.x;
    if (i>=pc.u0 || tileMeta[dMeta+10]!=0u) return;
    uint k=gaussSlots[i], a=tileMeta[dMeta+3], b=tileMeta[dMeta+5];
    if (k==dDead || (k>=dWeak && k<b)) return;
    uvec4 v=get4(kMaxGauss+4u*i)+get4(dBlocks+4u*gl_WorkGroupID.x);
    if (k==b && v.w<=tileMeta[dMeta+6]) return;
    uint dst=v.x-min(v.w,tileMeta[dMeta+6])-1u;
    GaussGpu g=load_gauss(i);
    if(densityBit(32u) && g.corr.z>0.0) {
        g.pSigma.w=g.sh[0].w;g.axes.xy=vec2(g.sh[1].w,g.sh[2].w);
        g.colorAlpha.w=g.corr.z;
    }
    // Limit oversized foreground footprints at the last prune only. These
    // centres belong to the training path, never to the held-out views.
    uint nc=pc.u3>>16u;
    if(nc!=0u) {
        float nearest2=3.402823e+38;
        for(uint j=0u;j<nc;++j) {
            uint h=4096u+4u*j;
            vec3 d=g.pSigma.xyz-vec3(radiusTable[h],radiusTable[h+1u],radiusTable[h+2u]);
            nearest2=min(nearest2,dot(d,d));
        }
        float radius=max(0.5*pc.f1,sqrt(nearest2)/float((pc.options>>8u)&255u));
        g.pSigma.w=min(g.pSigma.w,radius);
        g.axes.xy=min(g.axes.xy,vec2(radius));
    }
    if (densityBit(1u)) {
        g.colorAlpha.w=clamp(g.colorAlpha.w*0.9,0.005,0.98);
        g.m[7]=g.v[7]=0.0;
        if(g.corr.z>0.0)g.corr.z=clamp(0.9*g.corr.z,0.005,0.98);
    }
    vec3 direction=g.intervalGrad.xyz;
    g.stats0.yzw=vec3(0.0);
    g.intervalGrad=vec4(0.0); g.flags.y=0u;
    bool split=k<a || (k==a && v.z<=tileMeta[dMeta+4]);
    bool siblings=(pc.options&16u)!=0u;
    uint births=v.y+min(v.z,tileMeta[dMeta+4]);
    if(siblings) dst+=births-uint(split);
    // Optional warm restart at the transition to fine fitting. Preserve all
    // values, accumulated visibility and EMA. The base and higher SH states
    // share bias-correction counters, so clear their moments together.
    if (split || densityBit(64u)) {
        g.corr.xy=vec2(0.0);
        g.axes.zw=vec2(0.0);
        for (int j=0;j<18;++j) { g.m[j]=0.0; g.v[j]=0.0; }
        g.quatM=vec4(0.0); g.quatV=vec4(0.0);
    }
    if (split) {
        uint child=siblings?dst+1u:tileMeta[dMeta]-tileMeta[dMeta+8]+births-1u;
        vec3 s=vec3(g.pSigma.w,g.axes.xy);
        int axis=s.y>s.x ? 1:0;
        if (s.z>s[axis]) axis=2;
        if((pc.options&4u)!=0u && dot(direction,direction)>0.0) {
            // Rank the three principal directions by projected work along
            // the actual interval gradient. Retain a bias to long axes.
            vec3 q=-g.quat.yzw;
            vec3 t=2.0*cross(q,direction);
            vec3 local=direction+g.quat.x*t+cross(q,t);
            vec3 utility=s*(abs(local)+0.2*length(local));
            axis=utility.y>utility.x?1:0;
            if(utility.z>utility[axis])axis=2;
        }
        vec3 delta=vec3(0.0); delta[axis]=s[axis];
        if (enabled(kRotate)) {
            vec3 t=2.0*cross(g.quat.yzw,delta);
            delta+=g.quat.x*t+cross(g.quat.yzw,t);
        }
        bool rebalance=densityBit(16u);
        float r=s[axis];
        float alpha=g.colorAlpha.w;
        float share=rebalance ? 0.625+0.125*alpha:0.8;
        if((pc.options&1u)!=0u) {
            // Preserve integrated linear density and second moment along
            // the chosen axis. Alpha compositing remains nonlinear.
            const float h=0.68;
            delta*=sqrt(1.0-h*h);s[axis]=r*h;share=0.5/h;
        } else if((pc.options&2u)!=0u) {
            s[axis]=r*0.45;
        } else {
            if (rebalance) delta*=0.6;
            else s*=0.89302855;
            s[axis]=r*(rebalance ? 0.8:0.55);
        }
        g.pSigma.w=s.x; g.axes=vec4(s.yz,0.0,0.0);
        g.colorAlpha.w=clamp(alpha*share,0.005,0.98);
        g.stats0=vec4(0.0); g.flags=uvec4(0,0,1,0); g.corr=vec4(0.0);
        vec3 p=g.pSigma.xyz;
        g.pSigma.xyz=p+delta;
        store_gauss(child,g);
#ifdef K_SH_APPLY
        moveHigher(i,child,true);
#endif
        g.pSigma.xyz=p-delta;
    }
    store_gauss(dst,g);
#ifdef K_SH_APPLY
    moveHigher(i,dst,split || densityBit(64u));
#endif
}
#endif
