// Keep a 16 x 12 quality grid at 336, 432 and 480.
// The local SSIM window matches the training weights and clamped borders.
shared vec2 qualitySum[64];
void main() {
    uint lane=gl_LocalInvocationID.x;
    uint cell=gl_WorkGroupID.x;
    uint w=kHighSide/16u,h=kHighSide/12u;
    ivec2 origin=ivec2((cell%16u)*w,(cell/16u)*h);
    vec2 total=vec2(0);
    for(uint k=lane;k<w*h;k+=64u) {
        ivec2 p=origin+ivec2(k%w,k/w);
        vec3 x=vec3(0),y=vec3(0),xx=vec3(0),yy=vec3(0),xy=vec3(0);
        for(int j=-1;j<=1;++j) for(int i=-1;i<=1;++i) {
            ivec2 q=clamp(p+ivec2(i,j),ivec2(0),ivec2(int(kHighSide)-1));
            uint t=uint(q.y)*kHighSide+uint(q.x);
            vec3 a=work[t].xyz,b=targets[pc.u1+t].xyz;
            float w=(i==0?kSsimEdge:kSsimSide)*(j==0?kSsimEdge:kSsimSide);
            x+=w*a; y+=w*b; xx+=w*a*a; yy+=w*b*b; xy+=w*a*b;
            if(i==0 && j==0) total.x+=dot(a-b,a-b);
        }
        vec3 ss=((2.0*x*y+kSsimC1)*(2.0*(xy-x*y)+kSsimC2))/
            ((x*x+y*y+kSsimC1)*(max(xx-x*x,vec3(0))+max(yy-y*y,vec3(0))+kSsimC2));
        total.y+=ss.x+ss.y+ss.z;
    }
    qualitySum[lane]=total;
    barrier();
    for(uint k=32u;k>0u;k>>=1u) {
        if(lane<k)qualitySum[lane]+=qualitySum[lane+k];
        barrier();
    }
    if(lane==0u)work[pc.u2+cell]=vec4(qualitySum[0]/float(w*h*3u),float(pc.u3),0.0);
}
