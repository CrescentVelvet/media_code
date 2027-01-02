"""Bounded FP32 ray replay for the gsplat classic CUDA path (PyTorch 2.8)."""

import ctypes as ct
from functools import lru_cache

import torch

# One thread per pixel. The expression tree matters near 1/255, as does the
# serial prefix at the exclusive 1e-4 stop. The tile list is already sorted.
_SOURCE = r"""
extern "C" __global__ void replay(
    const float* xy, const float* q, const float* op,
    const long long* ids, const long long* lengths,
    const long long* px, const long long* py,
    int pixels, int lanes, int stride, int width, int height,
    float* raw, float* alpha, float* vis, float* prefix) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels || px[p] >= width || py[p] >= height) return;
    int tile = p / lanes;
    float t = 1.f;
    float x = float(px[p]) + .5f, y = float(py[p]) + .5f;
    for (int j = 0; j < lengths[tile]; ++j) {
        int i = ids[tile * stride + j];
        float u = xy[2*i] - x, v = xy[2*i+1] - y;
        const float* a = q + 3*i;
        float power = .5f * (a[0]*u*u + a[2]*v*v) + a[1]*u*v;
        float r = op[i] * __expf(-power);
        if (power < 0.f || r < 1.f/255.f) continue;
        float b = fminf(.999f, r);
        float next = t * (1.f - b);
        if (next <= 1.e-4f) break;
        int k = p * stride + j;
        raw[k] = r;
        alpha[k] = b;
        vis[k] = b * t;
        prefix[k] = next;
        t = next;
    }
}
"""


@lru_cache(None)
def kernel(device):
    # Wheel installations provide the versioned NVRTC soname only. Load the
    # matching toolkit and compile a cubin for this device, without a build tree.
    from torch.cuda._utils import _cuda_load_module

    lib = ct.CDLL("libnvrtc.so." + torch.version.cuda.split(".")[0])
    program = ct.c_void_p()

    def check(code):
        if code:
            raise RuntimeError(f"A8 NVRTC error {code}")

    check(lib.nvrtcCreateProgram(ct.byref(program), _SOURCE.encode(), b"a8.cu", 0, None, None))
    try:
        major, minor = torch.cuda.get_device_capability(device)
        flags = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"--use_fast_math")
        status = lib.nvrtcCompileProgram(program, len(flags), flags)
        size = ct.c_size_t()
        if status:
            check(lib.nvrtcGetProgramLogSize(program, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"A8 NVRTC {status}: {log.value.decode()}")
        check(lib.nvrtcGetCUBINSize(program, ct.byref(size)))
        binary = ct.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(program, binary))
        return _cuda_load_module(binary.raw, ["replay"])["replay"]
    finally:
        check(lib.nvrtcDestroyProgram(ct.byref(program)))


def replay(means, conics, opacity, gid, length, x, y, w, h):
    device = means.device
    args = [means, conics, opacity, gid, length, x, y]
    if not all(
        t.device == device and t.dtype == (torch.float32 if i < 3 else torch.long) for i, t in enumerate(args)
    ):
        raise ValueError("unexpected CUDA replay layout")
    if x.numel() * gid.shape[1] >= 2**31 or len(means) >= 2**31 // 3:
        raise ValueError("CUDA replay index overflow")
    out = means.new_zeros((4, *x.shape, gid.shape[1])).unbind()
    with torch.cuda.device(device):
        kernel(device)(
            grid=((x.numel() + 127) // 128, 1, 1),
            block=(128, 1, 1),
            args=[*(t.contiguous() for t in args), x.numel(), x.shape[1], gid.shape[1], w, h, *out],
        )
    return out
