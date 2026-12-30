// Disjoint 2x2 or 4x4 SSIM windows. A subgroup contains whole patches.
// Derivative of the sum of pixel losses (each patch score is weighted by
// its area). No intermediate full-frame moments or gradient gathers.
// All three input sides are divisible by four. The spare lanes in the
// last group must participate in both shuffle and arithmetic operations.
void pooled_loss() {
    uint side=pc.u0, size=side*side;
    uint lane=gl_SubgroupInvocationID;
    uint group=gl_WorkGroupID.x*2u+gl_SubgroupID;
    uint id=group*32u+lane;
    uint win=pc.u3;
    uint pix=id;
    if(win>1u) {
        uint region=id/(win*win);
        uint x=region%(side/win)*win+id%win;
        uint y=region/(side/win)*win+id/win%win;
        pix=y*side+x;
    }
    bool valid=pix<size;
    uint index=min(pix,size-1u);
    vec3 px=work[index].xyz,py=targets[pc.u1+index].xyz;
    vec3 d=px-py;
    vec3 g=sign(d)*(pc.f0>0.0?pc.f0:enabled(kDssim)?0.0:0.35)+12.0*d;
    if(win>1u) {
        vec3 x=px,y=py,xx=x*x,yy=y*y,xy=x*y;
        for(uint mask=1u;mask<win*win;mask<<=1u) {
            x+=subgroupShuffleXor(x,mask);
            y+=subgroupShuffleXor(y,mask);
            xx+=subgroupShuffleXor(xx,mask);
            yy+=subgroupShuffleXor(yy,mask);
            xy+=subgroupShuffleXor(xy,mask);
        }
        float inv=1.0/float(win*win);
        vec3 mx,my,da,db,dc;
        finish_ssim(x*inv,y*inv,xx*inv,yy*inv,xy*inv,mx,my,da,db,dc);
        vec3 grad=da+2.0*db*(px-mx)+dc*(py-my);
        g-=grad*(pc.f1>0.0?pc.f1:enabled(kDssim)?2.0:1.3);
    }
    float error=subgroupAdd(valid?dot(d,d):0.0);
    if(lane==0u) work[kWorkMse*kMaxN+group]=vec4(error,0,0,0);
    if(valid) work[kWorkLoss*kMaxN+pix]=vec4(g,0);
}
