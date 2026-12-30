// Geometry pass on banked state. Preserve optimizer history and SH.
vec4 guard_row(uint i) {
    return vec4(radiusTable[i],radiusTable[i+1u],radiusTable[i+2u],radiusTable[i+3u]);
}

float soften(float a,float factor) {
    // Studio stores activated opacity. Subtract the penalty in logit space.
    return max(0.005,a/(a+(1.0-a)*factor));
}

void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=pc.u0 || tileMeta[kTilesMetaOverflow]!=0u)return;
    GaussGpu g=load_gauss(i);
    uint bad=0u,nearCount=0u,first=pc.u1,last=0u;
    bool supported=false;
    for(uint j=0u;j<pc.u1;++j) {
        uint b=pc.u2+140u*j;
        vec4 eye=guard_row(b+12u),forward=guard_row(b+8u);
        vec3 delta=g.pSigma.xyz-eye.xyz;
        float z=dot(forward.xyz,delta);
        if(!(z>1e-5))continue;
        vec4 right=guard_row(b),down=guard_row(b+4u);
        vec2 xy=vec2(dot(right.xyz,delta)*right.w,dot(down.xyz,delta)*down.w)/z+vec2(forward.w,eye.w);
        if(!all(greaterThanEqual(xy,vec2(0))) || !all(lessThan(xy,vec2(336))))continue;
        uvec2 cell=uvec2(xy)/32u;
        float d=radiusTable[b+16u+11u*cell.y+cell.x];
        if(d<=0.0)continue;
        if(z<0.70*d) {
            ++bad;
            first=min(first,j);
            last=j;
            if(z<0.48*d)++nearCount;
        }
        if(z>0.84*d && z<1.18*d)supported=true;
    }
    if(!supported && bad>=3u && last-first>=3u && g.colorAlpha.w>0.005) {
        float factor=exp(pc.f0*((nearCount>=3u || bad>=7u)?3.0:1.25));
        g.colorAlpha.w=soften(g.colorAlpha.w,factor);
        if(g.corr.z>0.0)g.corr.z=soften(g.corr.z,factor);
        atomicAdd(tileMeta[kTilesMetaOverflow+2u],1u);
        store_gauss(i,g);
    }
}
