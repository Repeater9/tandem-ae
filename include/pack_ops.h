#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <int Bytes>
union BytePack;

template <>
union BytePack<2> {
    uint16_t native;
};

template <>
union BytePack<4> {
    uint32_t native;
    BytePack<2> half[2];
};

template <>
union BytePack<8> {
    uint64_t native;
    BytePack<4> half[2];
};

template <>
union __align__(16) BytePack<16> {
    uint64_t u64[2];
    BytePack<8> half[2];
};

template <typename T>
struct BytePackOf {
    static constexpr int Size = sizeof(T);
    using Pack = BytePack<Size>;
};

template <typename T>
__device__ __forceinline__ typename BytePackOf<T>::Pack toPack(T value) {
    union {
        typename BytePackOf<T>::Pack pack;
        T elt;
    };
    elt = value;
    return pack;
}

template <typename T>
__device__ __forceinline__ T fromPack(typename BytePackOf<T>::Pack pack) {
    union {
        typename BytePackOf<T>::Pack packed;
        T elt;
    };
    packed = pack;
    return elt;
}

template <int Bytes>
__device__ __forceinline__ BytePack<Bytes> ld_volatile_global(uintptr_t addr);

template <int Bytes>
__device__ __forceinline__ void st_global(uintptr_t addr, BytePack<Bytes> value);

template <typename T>
__device__ __forceinline__ uintptr_t cvta_to_global(T* ptr) {
    return __cvta_generic_to_global((const void*)ptr);
}

__device__ __forceinline__ void st_relaxed_sys_global(volatile uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(cvta_to_global(ptr)), "l"(val) : "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

template <typename T>
struct FuncSum {
    using EltType = T;
};

template <typename RedOp, int EltPerPack>
struct ApplyReduce {
    static constexpr int Size = EltPerPack * sizeof(typename RedOp::EltType);

    __device__ __forceinline__ static BytePack<Size> reduce(
        RedOp redOp, BytePack<Size> a, BytePack<Size> b
    ) {
        a.half[0] = ApplyReduce<RedOp, EltPerPack / 2>::reduce(redOp, a.half[0], b.half[0]);
        a.half[1] = ApplyReduce<RedOp, EltPerPack / 2>::reduce(redOp, a.half[1], b.half[1]);
        return a;
    }
};

template <typename T>
struct ApplyReduce<FuncSum<T>, 1> {
    __device__ __forceinline__ static BytePack<sizeof(T)> reduce(
        FuncSum<T> redOp, BytePack<sizeof(T)> a, BytePack<sizeof(T)> b
    ) {
        return toPack<T>(fromPack<T>(a) + fromPack<T>(b));
    }
};

template <>
struct ApplyReduce<FuncSum<half>, 1> {
    __device__ __forceinline__ static BytePack<sizeof(half)> reduce(
        FuncSum<half> redOp, BytePack<sizeof(half)> a, BytePack<sizeof(half)> b
    ) {
        return toPack<half>(__hadd(fromPack<half>(a), fromPack<half>(b)));
    }
};

template <>
struct ApplyReduce<FuncSum<half>, 2> {
    __device__ __forceinline__ static BytePack<sizeof(half2)> reduce(
        FuncSum<half> redOp, BytePack<sizeof(half2)> a, BytePack<sizeof(half2)> b
    ) {
        return toPack<half2>(__hadd2(fromPack<half2>(a), fromPack<half2>(b)));
    }
};

template <>
struct ApplyReduce<FuncSum<__nv_bfloat16>, 1> {
    __device__ __forceinline__ static BytePack<sizeof(__nv_bfloat16)> reduce(
        FuncSum<__nv_bfloat16> redOp,
        BytePack<sizeof(__nv_bfloat16)> a,
        BytePack<sizeof(__nv_bfloat16)> b
    ) {
        return toPack<__nv_bfloat16>(__hadd(fromPack<__nv_bfloat16>(a), fromPack<__nv_bfloat16>(b)));
    }
};

template <>
struct ApplyReduce<FuncSum<__nv_bfloat16>, 2> {
    __device__ __forceinline__ static BytePack<sizeof(__nv_bfloat162)> reduce(
        FuncSum<__nv_bfloat16> redOp,
        BytePack<sizeof(__nv_bfloat162)> a,
        BytePack<sizeof(__nv_bfloat162)> b
    ) {
        return toPack<__nv_bfloat162>(__hadd2(
            fromPack<__nv_bfloat162>(a), fromPack<__nv_bfloat162>(b)));
    }
};

template <typename RedOp, typename Pack>
__device__ __forceinline__ Pack applyReduce(RedOp redOp, Pack a, Pack b) {
    return fromPack<Pack>(
        ApplyReduce<RedOp, BytePackOf<Pack>::Size / sizeof(typename RedOp::EltType)>::reduce(
            redOp, toPack(a), toPack(b)
        )
    );
}

template <>
__device__ __forceinline__ BytePack<2> ld_volatile_global<2>(uintptr_t addr) {
    uint16_t tmp;
    asm volatile("ld.volatile.global.b16 %0, [%1];" : "=h"(tmp) : "l"(addr) : "memory");
    BytePack<2> ans;
    ans.native = tmp;
    return ans;
}

template <>
__device__ __forceinline__ void st_global<2>(uintptr_t addr, BytePack<2> value) {
    uint16_t tmp = value.native;
    asm volatile("st.global.b16 [%0], %1;" :: "l"(addr), "h"(tmp) : "memory");
}

template <>
__device__ __forceinline__ BytePack<4> ld_volatile_global<4>(uintptr_t addr) {
    uint32_t tmp;
    asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(tmp) : "l"(addr) : "memory");
    BytePack<4> ans;
    ans.native = tmp;
    return ans;
}

template <>
__device__ __forceinline__ void st_global<4>(uintptr_t addr, BytePack<4> value) {
    uint32_t tmp = value.native;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(addr), "r"(tmp) : "memory");
}

template <>
__device__ __forceinline__ BytePack<16> ld_volatile_global<16>(uintptr_t addr) {
    BytePack<16> ans;
    asm volatile("ld.volatile.global.v2.b64 {%0,%1}, [%2];"
                 : "=l"(ans.u64[0]), "=l"(ans.u64[1]) : "l"(addr) : "memory");
    return ans;
}

template <>
__device__ __forceinline__ void st_global<16>(uintptr_t addr, BytePack<16> value) {
    asm volatile("st.global.v2.b64 [%0], {%1,%2};"
                 :: "l"(addr), "l"(value.u64[0]), "l"(value.u64[1]) : "memory");
}
