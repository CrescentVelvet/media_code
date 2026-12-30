// A 16x8 output block needs 18x10 SSIM windows. Load the 20x12 halo
// once, compute exactly the same RGB derivatives and keep the five
// intermediate vectors in 22,080 bytes of workgroup memory.
shared vec4 sImage[240],sRef[240];
shared vec4 sMeanX[180],sMeanY[180],sA[180],sB[180],sC[180];
void tiled_loss() {
    uint l=gl_LocalInvocationIndex;
    ivec2 origin=ivec2(gl_WorkGroupID.xy)*ivec2(16,8);
    uint width=pc.u0;
    ivec2 limit=ivec2(int(width)-1);
    for (uint i=l;i<240u;i+=128u) {
        ivec2 xy=clamp(origin+ivec2(i%20u,i/20u)-2,ivec2(0),limit);
        uint pix=uint(xy.y)*width+uint(xy.x);
        sImage[i]=work[pix];
        sRef[i]=targets[pc.u1+pix];
    }
    barrier();
    float wc=kSsimSide*kSsimSide, we=kSsimSide*kSsimEdge, wm=kSsimEdge*kSsimEdge;
    for (uint i=l;i<180u;i+=128u) {
        // Clamp the window centre as well as the source pixels. At x=0
        // the left and centre derivatives use the same window.
        ivec2 local=clamp(origin+ivec2(i%18u,i/18u)-1,ivec2(0),limit)-origin+2;
        int at=local.y*20+local.x;
        vec3 x=vec3(0),y=vec3(0),xx=vec3(0),yy=vec3(0),xy=vec3(0);
#define PIXEL(I,K) { \
        vec3 a=sImage[at+(I)].xyz,b=sRef[at+(I)].xyz; \
        x+=a*(K); y+=b*(K); xx+=(a*a)*(K); yy+=(b*b)*(K); xy+=(a*b)*(K); \
    }
        PIXEL(-21,wc) PIXEL(-20,we) PIXEL(-19,wc)
        PIXEL(-1,we)  PIXEL(0,wm)   PIXEL(1,we)
        PIXEL(19,wc)  PIXEL(20,we)  PIXEL(21,wc)
#undef PIXEL
        vec3 mx,my,da,db,dc;
        finish_ssim(x,y,xx,yy,xy,mx,my,da,db,dc);
        sMeanX[i]=vec4(mx,0);sMeanY[i]=vec4(my,0);
        sA[i]=vec4(da,0);sB[i]=vec4(db,0);sC[i]=vec4(dc,0);
    }
    barrier();
    uvec2 p=gl_LocalInvocationID.xy;
    uint local=(p.y+2u)*20u+p.x+2u;
    vec3 x=sImage[local].xyz,y=sRef[local].xyz;
    vec3 diff=x-y;
    bool live=all(lessThan(gl_GlobalInvocationID.xy,uvec2(width)));
    float sum=subgroupAdd(live?dot(diff,diff):0.0);
    if (gl_SubgroupInvocationID==0u) {
        uint group=gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x;
        work[kWorkMse*kMaxN+4u*group+gl_SubgroupID]=vec4(sum,0,0,0);
    }
    if (!live) return;
    int center=int((p.y+1u)*18u+p.x+1u);
    vec3 grad=vec3(0);
#define BACK(I,K) { \
        int idx=center+(I); \
        grad+=(sA[idx].xyz+sB[idx].xyz*(x-sMeanX[idx].xyz)*2.0+ \
               sC[idx].xyz*(y-sMeanY[idx].xyz))*(K); \
    }
    BACK(-19,wc) BACK(-18,we) BACK(-17,wc)
    BACK(-1,we)  BACK(0,wm)   BACK(1,we)
    BACK(17,wc)  BACK(18,we)  BACK(19,wc)
#undef BACK
    uint pix=gl_GlobalInvocationID.y*width+gl_GlobalInvocationID.x;
    work[kWorkLoss*kMaxN+pix]=vec4(sign(diff)*(enabled(kDssim)?0.0:0.35)+diff*12.0-grad*(enabled(kDssim)?2.0:1.3),0);
}
