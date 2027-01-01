// Both pixels of a lane share their x and the same ordered splat list.
// One adjoint of the remaining colour per pixel is sufficient. Keep the
// FP32 q of each pixel independent to avoid cancellation in thin conics.
{
    uint bit=1u<<j;
    bool hit0=(bits0&bit)!=0u, hit1=(bits1&bit)!=0u;
#ifdef K_BACKWARD_SINGLE
    // If no lane needs both rows, evaluate just the participating pixel.
    // Non-participants have zero kernel and leave both pixel states alone.
    if((doubles&bit)==0u) {
        vec2 d=vec2(dx,float(hit0?py0:py1)+0.5-uv.y);
        vec2 q=conic_apply(p.conic.xyz,d);
        float kernel=exp2(-0.7213475204444817*max(0.0,dot(d,q)));
        if(!hit0 && !hit1)kernel=0.0;
        float a=alphaScale*kernel;
        float tr=hit0?tpre0:tpre1;
        vec3 grad=hit0?grad0:grad1;
        vec3 rgb=grad*(tr*a);
        gx=rgb.x;gy=rgb.y;gz=rgb.z;
        float front=tr*dot(grad,color);
        float rest=hit0?remain0:remain1;
        float adj=(front-rest)/(1.0-a);
        rest-=a*front;
        tr*=1.0-a;
        remain0=hit0?rest:remain0; remain1=hit1?rest:remain1;
        tpre0=hit0?tr:tpre0; tpre1=hit1?tr:tpre1;
        ga=adj*kernel;
        vec2 m=(adj*a)*q;
        gu=m.x;gv=m.y;gs=m.x*q.x;gxyyy=m*q.y;
    } else
#endif
#ifdef K_BACKWARD_SPAN
    if(hit0||hit1)
#endif
    {
#ifdef K_BACKWARD_AXIS
        // Pair the same coordinate across pixels. Preserve the mask,
        // adjoint recurrence, reduction tree and private write ownership.
        vec2 dy=vec2(float(py0)+.5,float(py1)+.5)-uv.y;
        vec2 qx=p.conic.x*dx+p.conic.y*dy, qy=p.conic.y*dx+p.conic.z*dy;
        vec2 d2=max(vec2(0.),dx*qx+dy*qy);
#else
        vec2 d0=vec2(dx,float(py0)+0.5-uv.y);
        vec2 d1=vec2(dx,float(py1)+0.5-uv.y);
        vec2 q0=conic_apply(p.conic.xyz,d0);
        vec2 q1=conic_apply(p.conic.xyz,d1);
        vec2 d2=max(vec2(0.0),vec2(dot(d0,q0),dot(d1,q1)));
#endif
        vec2 kernel=exp2(-0.7213475204444817*d2);
        kernel=vec2(hit0?kernel.x:0.0,hit1?kernel.y:0.0);
        vec2 a=alphaScale*kernel, tr=vec2(tpre0,tpre1);
        vec2 w=tr*a;
        vec3 rgb=grad0*w.x+grad1*w.y;
        gx=rgb.x;gy=rgb.y;gz=rgb.z;
        vec2 front=tr*vec2(dot(grad0,color),dot(grad1,color));
        vec2 rest=vec2(remain0,remain1);
        vec2 adj=(front-rest)/(1.0-a);
        rest-=a*front;
        remain0=rest.x;remain1=rest.y;
        tr*=1.0-a;
        tpre0=tr.x;tpre1=tr.y;
        ga=dot(adj,kernel);
#ifdef K_BACKWARD_AXIS
        vec2 mx=(adj*a)*qx,my=(adj*a)*qy;
        gu=mx.x+mx.y; gv=my.x+my.y;
        gs=dot(mx,qx); gxyyy=vec2(dot(mx,qy),dot(my,qy));
#else
        vec2 m0=(adj.x*a.x)*q0,m1=(adj.y*a.y)*q1;
        gu=m0.x+m1.x;gv=m0.y+m1.y;
        gs=m0.x*q0.x+m1.x*q1.x;
        gxyyy=m0*q0.y+m1*q1.y;
#endif
    }
}
