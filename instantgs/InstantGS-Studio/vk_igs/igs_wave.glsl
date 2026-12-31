// A single tile at 84x84 can contain thousands of records. Use four
// subgroups for four consecutive 64-splat intervals of the same sorted list.
// Each one produces premultiplied colour and transmittance. Prefix composition
// is front to back. The two masks and checkpoints are consumed by the regular
// backward kernel. There are no cross-workgroup synchronization assumptions.
shared vec4 partial[4*64];
#ifdef K_FORWARD_JOINT
shared uint shortKeys[128];
void joint_sort(uint count,uint tile,uint off,uint tid) {
    uint v=shuffle_sort(tid<count?tileEntries[off+tid]:0xffffffffu,tid);
    // At most two cross-subgroup merges. The 32-key suffix of each
    // merge stays in registers. No reads are made past the final key.
    for(uint k=64u;k<=128u && k/2u<count;k*=2u) {
        for(uint j=k/2u;j>=32u;j/=2u) {
            shortKeys[tid]=v;
            barrier();
            uint b=shortKeys[tid^j];
            v=((tid&k)!=0u)==((tid&j)!=0u)?min(v,b):max(v,b);
            barrier();
        }
        v=shuffle_merge(v,tid,k);
    }
    uint outKey=emit_key(v,tile);
    if(tid<count) tileEntries[off+tid]=outKey;
    shortKeys[tid]=outKey;
    barrier();
}
#endif
void wave_forward() {
    uint tx=gl_WorkGroupID.x,ty=gl_WorkGroupID.y,tile=ty*pc.u2+tx;
    uint count=tileMeta[kTilesMetaOverflow]==0u?tileMeta[tile]:0u;
    uint off=tileMeta[kMaxTiles+tile];
    uint lane=gl_SubgroupInvocationID,group=gl_SubgroupID;
#ifdef K_FORWARD_JOINT
    if(count>0u && count<=pc.u3) joint_sort(count,tile,off,group*32u+lane);
#endif
    int x=int(tx*8u+(lane&7u)),y=int(ty*8u+(lane>>3u));
    if(gl_LocalInvocationIndex==0u && count>0u) {
        uint n=(count+63u)/64u;
        uint first=atomicAdd(tileMeta[kJobs],n);
        for(uint k=0;k<n;++k) tileMeta[kJobBase+first+k]=tile|(k<<kTileBits);
    }
    bool ok=x<int(pc.u0) && y<int(pc.u1),full=ok && y+4<int(pc.u1);
    vec3 c0=vec3(0.0),c1=vec3(0.0);
    float t0=ok?1.0:0.0,t1=full?1.0:0.0;
    uint bound0=0u,bound1=0u;
    uint hit=hitStart(tile,off)+lane;
    for(uint window=0u;window<count;window+=256u) {
        uint start=window+group*64u;
        vec3 v0=vec3(0.0),v1=vec3(0.0);
        float a0=1.0,a1=1.0;
        // Apply the termination threshold within the local interval and
        // again to the actual incoming prefix at each boundary. An interval
        // crossing the threshold may include a small extra tail (< transCut
        // per colour channel). Both passes use exactly the same accepted hits.
        for(uint base=start;base<min(count,start+64u);base+=32u) {
            uint bits0=0u,bits1=0u;
            for(uint j=base;j<min(base+32u,count);++j) {
                if(max(a0*t0,a1*t1)<pc.transCut) break;
#ifdef K_FORWARD_JOINT
                uint id=(count<=pc.u3?shortKeys[j]:tileEntries[off+j])&kIdMask;
#else
                uint id=tileEntries[off+j]&kIdMask;
#endif
                vec4 uv=proj[id].uvIa;
                vec3 Q=proj[id].conic.xyz,col=proj[id].rgbWide.xyz;
                ivec4 b=proj[id].bbox;
                vec2 d0=vec2(x,y)+.5-uv.xy;
                vec2 d1=vec2(d0.x,float(y)+4.5-uv.y);
                vec2 d=max(vec2(0.0),vec2(dot(d0,conic_apply(Q,d0)),dot(d1,conic_apply(Q,d1))));
                vec2 a=uv.w*exp2(-0.7213475204444817*d);
                bool inX=x>=b.x && x<b.y;
                bool m0=inX && y>=b.z && y<b.w && a.x>=pc.alphaFloor && d.x<=10.0 && a0*t0>=pc.transCut;
                bool m1=inX && y+4>=b.z && y+4<b.w && a.y>=pc.alphaFloor && d.y<=10.0 && a1*t1>=pc.transCut;
                uint bit=1u<<(j-base);
                bits0|=m0?bit:0u;bits1|=m1?bit:0u;
                a=vec2(m0?a.x:0.0,m1?a.y:0.0);
                v0+=col*(a.x*a0); v1+=col*(a.y*a1);
                a0*=1.0-a.x; a1*=1.0-a.y;
            }
            uint addr=hit+(base/32u)*64u;
            tileMeta[addr]=bits0;tileMeta[addr+32u]=bits1;
        }
        barrier();
        partial[group*64u+lane]=vec4(v0,a0);
        partial[group*64u+lane+32u]=vec4(v1,a1);
        barrier();
        for(uint k=0u;k<4u;++k) {
            uint pos=window+64u*k;
            if(pos>=count) break;
            if(group==k && pos!=0u) {
                uint cursor=chunkStart(tile,off,pos/64u)+lane;
                work[cursor]=vec4(c0,t0);work[cursor+32u]=vec4(c1,t1);
            }
            vec4 p=partial[k*64u+lane],q=partial[k*64u+lane+32u];
            if(t0>=pc.transCut) {
                c0+=t0*p.xyz;t0*=p.w;bound0=min(count,pos+64u);
            }
            if(t1>=pc.transCut) {
                c1+=t1*q.xyz;t1*=q.w;bound1=min(count,pos+64u);
            }
        }
    }
    if(group!=0u || !ok) return;
    uint p=uint(y)*pc.u0+uint(x);
    work[p]=vec4(c0,t0);work[kLast+p].x=float(bound0);
    if(full) {
        p+=4u*pc.u0;
        work[p]=vec4(c1,t1);work[kLast+p].x=float(bound1);
    }
}
