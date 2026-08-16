# -*- coding: utf-8 -*-
"""
比特币完整工具箱（secp256k1 纯 Python 从零实现，无任何第三方依赖）

功能总览：
    1.  有限域与椭圆曲线运算（secp256k1）
    2.  哈希函数（SHA256 / double-SHA256 / RIPEMD160 / HASH160 / TaggedHash）
    3.  Base58 / Base58Check 编解码
    4.  Bech32 / Bech32m 编解码（BIP-173 / BIP-350）
    5.  私钥：随机生成 / hex / WIF 编解码（主网、测试网，压缩/未压缩）
    6.  公钥：压缩/未压缩序列化、解析、x-only
    7.  地址：P2PKH(1...) / P2SH(3...) / P2SH-P2WPKH / P2WPKH(bc1q) / P2WSH / P2TR(bc1p, BIP-341)
    8.  ECDSA：RFC6979 确定性签名 / DER 编码 / 验签 / 公钥恢复（compact 签名）
    9.  Schnorr 签名（BIP-340）
    10. 比特币消息签名（Bitcoin Signed Message，base64 compact）
    11. 交易：构造 / 序列化 / 解析 / txid，P2PKH、P2WPKH、P2SH-P2WPKH 签名（BIP-143），
        P2TR key-path 签名（BIP-341 sighash）
    12. HD 钱包（BIP-32）：种子派生主密钥、强化/普通派生、xprv/xpub 导入导出
    13. 助记词（BIP-39）：熵生成助记词、校验、PBKDF2 派生种子（词表文件 bip39_english.txt）

警告：本模块用于学习目的，未做侧信道防护。广播交易需自行将 serialize() 的 hex
      提交到比特币节点（如 bitcoin-cli sendrawtransaction）。
"""

import hashlib
import hmac as hmac_mod
import os
import secrets
import unicodedata

# ----------------------------------------------------------------------
# secp256k1 曲线参数: y^2 = x^3 + 7 (mod p)
# ----------------------------------------------------------------------
P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F  # 有限域素数
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141  # 群的阶
A = 0
B = 7
Gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
Gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (Gx, Gy)  # 生成点
INF = None    # 无穷远点（单位元）


# ----------------------------------------------------------------------
# 1. 有限域运算
# ----------------------------------------------------------------------
def mod_inv(a: int, m: int = P) -> int:
    """模逆：求 a^(-1) mod m。m 为素数时用费马小定理 a^(m-2) mod m。"""
    return pow(a % m, m - 2, m)


def mod_sqrt(a: int) -> int:
    """模平方根（p % 4 == 3，故 sqrt(a) = a^((p+1)/4)）。返回偶数根。"""
    r = pow(a, (P + 1) // 4, P)
    assert r * r % P == a % P, "不存在平方根"
    return r if r % 2 == 0 else P - r


# ----------------------------------------------------------------------
# 2. 椭圆曲线点运算
# ----------------------------------------------------------------------
def point_add(p1, p2):
    """椭圆曲线点加法。"""
    if p1 is INF:
        return p2
    if p2 is INF:
        return p1
    x1, y1 = p1
    x2, y2 = p2

    if x1 == x2 and (y1 + y2) % P == 0:
        return INF  # P + (-P) = 无穷远点

    if p1 == p2:
        # 点倍乘：斜率 = (3x^2 + a) / 2y
        slope = (3 * x1 * x1 + A) * mod_inv(2 * y1) % P
    else:
        # 普通加法：斜率 = (y2 - y1) / (x2 - x1)
        slope = (y2 - y1) * mod_inv(x2 - x1) % P

    x3 = (slope * slope - x1 - x2) % P
    y3 = (slope * (x1 - x3) - y1) % P
    return (x3, y3)


def point_neg(point):
    """点的逆元（x, -y）。"""
    if point is INF:
        return INF
    return (point[0], (-point[1]) % P)


def _scalar_mult_affine(k: int, point=G):
    """标量乘法参考实现：仿射坐标 double-and-add（慢，保留用于交叉验证）。"""
    if k % N == 0 or point is INF:
        return INF
    k %= N
    result = INF
    addend = point
    while k:
        if k & 1:
            result = point_add(result, addend)
        addend = point_add(addend, addend)  # 倍点
        k >>= 1
    return result


# --- Jacobian 坐标快速实现：全过程零模逆，仅最后转仿射时求一次逆 ---
def _jacobian_double(pj):
    if pj is INF or pj[1] == 0:
        return INF
    x, y, z = pj
    yy = y * y % P
    s = 4 * x * yy % P
    m = 3 * x * x % P  # a=0
    x3 = (m * m - 2 * s) % P
    y3 = (m * (s - x3) - 8 * yy * yy) % P
    return x3, y3, 2 * y * z % P


def _jacobian_add_mixed(pj, q):
    """Jacobian 点 + 仿射点。"""
    if pj is INF:
        return (q[0], q[1], 1)
    if q is INF:
        return pj
    x1, y1, z1 = pj
    x2, y2 = q
    z1z1 = z1 * z1 % P
    u2 = x2 * z1z1 % P
    s2 = y2 * z1 % P * z1z1 % P
    h = (u2 - x1) % P
    r = (s2 - y1) % P
    if h == 0:
        return _jacobian_double(pj) if r == 0 else INF
    hh = h * h % P
    hhh = h * hh % P
    x3 = (r * r - hhh - 2 * x1 * hh) % P
    y3 = (r * (x1 * hh - x3) - y1 * hhh) % P
    return x3, y3, z1 * h % P


def _jacobian_to_affine(pj):
    if pj is INF:
        return INF
    x, y, z = pj
    zi = mod_inv(z)
    zi2 = zi * zi % P
    return x * zi2 % P, y * zi2 % P * zi % P


_G_TABLE = None  # 固定基点预计算表（4-bit 窗口 × 64 窗），首次使用时惰性构建


def _build_g_table():
    global _G_TABLE
    if _G_TABLE is not None:
        return
    table = []
    base = G
    for _ in range(64):
        row = [INF]
        acc = INF
        for _ in range(15):
            acc = point_add(acc, base)
            row.append(acc)
        table.append(row)
        for _ in range(4):
            base = point_add(base, base)
    _G_TABLE = table


def scalar_mult(k: int, point=G):
    """标量乘法 k·point。

    point 为生成点 G 时走固定基点预计算表（最快）；
    其他点走 Jacobian 坐标 double-and-add。结果与 _scalar_mult_affine 完全一致。
    """
    if k % N == 0 or point is INF:
        return INF
    k %= N
    if point == G:
        _build_g_table()
        rj = INF
        for w in range(64):
            digit = (k >> (4 * w)) & 0xF
            if digit:
                rj = _jacobian_add_mixed(rj, _G_TABLE[w][digit])
        return _jacobian_to_affine(rj)
    rj = INF
    for bit in bin(k)[2:]:
        rj = _jacobian_double(rj)
        if bit == "1":
            rj = _jacobian_add_mixed(rj, point)
    return _jacobian_to_affine(rj)


def is_on_curve(point) -> bool:
    if point is INF:
        return True
    x, y = point
    return (y * y - x * x * x - B) % P == 0


def lift_x(x: int, odd: bool = False):
    """由 x 坐标恢复曲线点（BIP-340 的 x-only 公钥），返回指定 y 奇偶性的点。"""
    if not 0 <= x < P:
        raise ValueError("x 坐标超出范围")
    y_sq = (pow(x, 3, P) + B) % P
    y = mod_sqrt(y_sq)
    if (y & 1) != int(odd):
        y = P - y
    return (x, y)


def decompress_public_key(pubkey: bytes):
    """压缩/未压缩公钥 -> 曲线点。"""
    if len(pubkey) == 33 and pubkey[0] in (2, 3):
        return lift_x(int.from_bytes(pubkey[1:], "big"), odd=(pubkey[0] == 3))
    if len(pubkey) == 65 and pubkey[0] == 4:
        point = (int.from_bytes(pubkey[1:33], "big"), int.from_bytes(pubkey[33:], "big"))
        if not is_on_curve(point):
            raise ValueError("公钥不在曲线上")
        return point
    raise ValueError("无法识别的公钥格式")


# ----------------------------------------------------------------------
# 3. 哈希函数
# ----------------------------------------------------------------------
def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def hash256(data: bytes) -> bytes:
    """比特币双 SHA256。"""
    return sha256(sha256(data))


def _ripemd160_pure(msg: bytes) -> bytes:
    """纯 Python RIPEMD-160（hashlib 不可用时的后备）。"""
    r1 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
          7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
          3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
          1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
          4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13]
    r2 = [5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
          6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
          15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
          8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
          12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11]
    s1 = [11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
          7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
          11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
          11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
          9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6]
    s2 = [8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
          9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
          9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
          15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
          8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11]
    k1 = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
    k2 = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]

    def rol(x, n):
        return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF

    def f(j, x, y, z):
        if j < 16:
            return x ^ y ^ z
        if j < 32:
            return (x & y) | (~x & z)
        if j < 48:
            return (x | ~y) ^ z
        if j < 64:
            return (x & z) | (y & ~z)
        return x ^ (y | ~z)

    # 填充
    ml = len(msg) * 8
    msg += b"\x80"
    msg += b"\x00" * ((56 - len(msg) % 64) % 64)
    msg += ml.to_bytes(8, "little")

    h0, h1, h2, h3, h4 = 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0
    for off in range(0, len(msg), 64):
        block = msg[off:off + 64]
        x = [int.from_bytes(block[i * 4:i * 4 + 4], "little") for i in range(16)]
        al, bl, cl, dl, el = h0, h1, h2, h3, h4
        ar, br, cr, dr, er = h0, h1, h2, h3, h4
        for j in range(80):
            t = (rol((al + f(j, bl, cl, dl) + x[r1[j]] + k1[j // 16]) & 0xFFFFFFFF, s1[j]) + el) & 0xFFFFFFFF
            al, el, dl, cl, bl = el, dl, rol(cl, 10), bl, t
            t = (rol((ar + f(79 - j, br, cr, dr) + x[r2[j]] + k2[j // 16]) & 0xFFFFFFFF, s2[j]) + er) & 0xFFFFFFFF
            ar, er, dr, cr, br = er, dr, rol(cr, 10), br, t
        t = (h1 + cl + dr) & 0xFFFFFFFF
        h1 = (h2 + dl + er) & 0xFFFFFFFF
        h2 = (h3 + el + ar) & 0xFFFFFFFF
        h3 = (h4 + al + br) & 0xFFFFFFFF
        h4 = (h0 + bl + cr) & 0xFFFFFFFF
        h0 = t
    return b"".join(h.to_bytes(4, "little") for h in (h0, h1, h2, h3, h4))


def ripemd160(data: bytes) -> bytes:
    try:
        return hashlib.new("ripemd160", data).digest()
    except (ValueError, TypeError):
        return _ripemd160_pure(data)


def hash160(data: bytes) -> bytes:
    """RIPEMD160(SHA256(data))，比特币地址的核心哈希。"""
    return ripemd160(sha256(data))


def tagged_hash(tag: str, data: bytes) -> bytes:
    """BIP-340 TaggedHash: SHA256(SHA256(tag) || SHA256(tag) || data)。"""
    th = sha256(tag.encode())
    return sha256(th + th + data)


# ----------------------------------------------------------------------
# 4. Base58 / Base58Check
# ----------------------------------------------------------------------
_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def base58_encode(data: bytes) -> str:
    num = int.from_bytes(data, "big")
    s = ""
    while num:
        num, rem = divmod(num, 58)
        s = _B58_ALPHABET[rem] + s
    # 每个前导 0x00 编码为 '1'
    return "1" * (len(data) - len(data.lstrip(b"\x00"))) + s


def base58_decode(s: str) -> bytes:
    num = 0
    for ch in s:
        num = num * 58 + _B58_ALPHABET.index(ch)
    raw = num.to_bytes((num.bit_length() + 7) // 8, "big") if num else b""
    # 还原前导零（每个前导 '1' 代表一个 0x00）
    return b"\x00" * (len(s) - len(s.lstrip("1"))) + raw


def base58check_encode(payload: bytes) -> str:
    """payload + 4 字节双 SHA256 校验和，再 Base58 编码。"""
    return base58_encode(payload + hash256(payload)[:4])


def base58check_decode(s: str) -> bytes:
    raw = base58_decode(s)
    if len(raw) < 5:
        raise ValueError("Base58Check 数据过短")
    payload, checksum = raw[:-4], raw[-4:]
    if hash256(payload)[:4] != checksum:
        raise ValueError("Base58Check 校验和错误")
    return payload


# ----------------------------------------------------------------------
# 5. Bech32 / Bech32m（BIP-173 / BIP-350）
# ----------------------------------------------------------------------
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_CONST = 1
_BECH32M_CONST = 0x2BC830A3


def _bech32_polymod(values) -> int:
    gen = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    chk = 1
    for v in values:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            if (top >> i) & 1:
                chk ^= gen[i]
    return chk


def _bech32_hrp_expand(hrp: str):
    return [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]


def _bech32_verify_checksum(hrp: str, data):
    const = _bech32_polymod(_bech32_hrp_expand(hrp) + list(data))
    if const == _BECH32_CONST:
        return "bech32"
    if const == _BECH32M_CONST:
        return "bech32m"
    return None


def _bech32_create_checksum(hrp: str, data, spec: str):
    const = _BECH32_CONST if spec == "bech32" else _BECH32M_CONST
    polymod = _bech32_polymod(_bech32_hrp_expand(hrp) + list(data) + [0] * 6) ^ const
    return [(polymod >> (5 * (5 - i))) & 31 for i in range(6)]


def bech32_encode(hrp: str, data, spec: str = "bech32") -> str:
    if spec not in ("bech32", "bech32m"):
        raise ValueError("spec 必须是 bech32 或 bech32m")
    combined = list(data) + _bech32_create_checksum(hrp, data, spec)
    return hrp + "1" + "".join(_BECH32_CHARSET[d] for d in combined)


def bech32_decode(s: str):
    """返回 (hrp, data列表, spec)，失败抛异常。"""
    if any(ord(c) < 33 or ord(c) > 126 for c in s):
        raise ValueError("Bech32 含非法字符")
    if s.lower() != s and s.upper() != s:
        raise ValueError("Bech32 大小写混合")
    s = s.lower()
    pos = s.rfind("1")
    if pos < 1 or pos + 7 > len(s) or len(s) > 90:
        raise ValueError("Bech32 分隔符位置非法")
    hrp = s[:pos]
    try:
        data = [_BECH32_CHARSET.index(c) for c in s[pos + 1:]]
    except ValueError:
        raise ValueError("Bech32 数据含非法字符")
    spec = _bech32_verify_checksum(hrp, data)
    if spec is None:
        raise ValueError("Bech32 校验和错误")
    return hrp, data[:-6], spec


def convertbits(data, frombits: int, tobits: int, pad: bool = True):
    """通用位宽转换（8 位字节 <-> 5 位组）。"""
    acc = 0
    bits = 0
    ret = []
    maxv = (1 << tobits) - 1
    for value in data:
        if value < 0 or value >> frombits:
            raise ValueError("convertbits 输入值越界")
        acc = (acc << frombits) | value
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            ret.append((acc >> bits) & maxv)
    if pad:
        if bits:
            ret.append((acc << (tobits - bits)) & maxv)
    elif bits >= frombits or ((acc << (tobits - bits)) & maxv):
        raise ValueError("convertbits 填充位非法")
    return ret


def encode_segwit_address(hrp: str, witver: int, witprog: bytes) -> str:
    """SegWit 地址编码：v0 用 bech32，v1+ 用 bech32m。"""
    if not 0 <= witver <= 16:
        raise ValueError("witness 版本必须是 0..16")
    if not 2 <= len(witprog) <= 40:
        raise ValueError("witness program 长度必须是 2..40 字节")
    if witver == 0 and len(witprog) not in (20, 32):
        raise ValueError("v0 witness program 必须是 20 或 32 字节")
    spec = "bech32" if witver == 0 else "bech32m"
    return bech32_encode(hrp, [witver] + convertbits(witprog, 8, 5), spec)


def decode_segwit_address(addr: str):
    """返回 (hrp, witver, witprog bytes)。"""
    hrp, data, spec = bech32_decode(addr)
    if not data:
        raise ValueError("空的 witness 数据")
    witver = data[0]
    if witver > 16:
        raise ValueError("witness 版本越界")
    witprog = bytes(convertbits(data[1:], 5, 8, pad=False))
    if not 2 <= len(witprog) <= 40:
        raise ValueError("witness program 长度非法")
    if witver == 0:
        if spec != "bech32":
            raise ValueError("v0 地址必须使用 bech32")
        if len(witprog) not in (20, 32):
            raise ValueError("v0 witness program 必须是 20 或 32 字节")
    elif spec != "bech32m":
        raise ValueError("v1+ 地址必须使用 bech32m")
    return hrp, witver, witprog


# ----------------------------------------------------------------------
# 6. 私钥：生成 / 解析 / WIF
# ----------------------------------------------------------------------
def validate_private_key(d: int) -> int:
    if not 1 <= d < N:
        raise ValueError("私钥必须是 1 <= d < n 的整数")
    return d


def generate_private_key() -> int:
    """密码学安全随机私钥。"""
    return validate_private_key(secrets.randbelow(N - 1) + 1)


def private_key_to_wif(d: int, compressed: bool = True, testnet: bool = False) -> str:
    """私钥 -> WIF (Wallet Import Format)。"""
    validate_private_key(d)
    payload = bytes([0xEF if testnet else 0x80]) + d.to_bytes(32, "big")
    if compressed:
        payload += b"\x01"
    return base58check_encode(payload)


def wif_to_private_key(wif: str):
    """WIF -> (私钥整数, 是否压缩公钥, 是否测试网)。"""
    payload = base58check_decode(wif.strip())
    if payload[0] == 0x80:
        testnet = False
    elif payload[0] == 0xEF:
        testnet = True
    else:
        raise ValueError("未知的 WIF 版本前缀")
    body = payload[1:]
    compressed = False
    if len(body) == 33 and body[-1] == 1:
        compressed = True
        body = body[:-1]
    if len(body) != 32:
        raise ValueError("WIF 私钥长度非法")
    return validate_private_key(int.from_bytes(body, "big")), compressed, testnet


def parse_private_key(key) -> int:
    """支持 int / bytes / hex 字符串 / WIF 字符串，统一返回整数私钥。"""
    if isinstance(key, int):
        return validate_private_key(key)
    if isinstance(key, bytes):
        if len(key) != 32:
            raise ValueError("私钥字节串必须是 32 字节")
        return validate_private_key(int.from_bytes(key, "big"))

    key = key.strip()
    if all(c in "0123456789abcdefABCDEF" for c in key) and len(key) <= 64:
        return validate_private_key(int(key, 16))

    return wif_to_private_key(key)[0]


# ----------------------------------------------------------------------
# 7. 公钥
# ----------------------------------------------------------------------
def private_to_public_key(d: int, compressed: bool = True) -> bytes:
    """私钥（整数）-> 公钥字节串。"""
    validate_private_key(d)
    return point_to_public_key(scalar_mult(d), compressed)


def point_to_public_key(point, compressed: bool = True) -> bytes:
    """曲线点 -> 公钥字节串。"""
    if point is INF:
        raise ValueError("无穷远点无法序列化为公钥")
    x, y = point
    x_bytes = x.to_bytes(32, "big")
    if compressed:
        # 压缩格式：02（y 为偶数）或 03（y 为奇数）+ x
        return bytes([0x02 | (y & 1)]) + x_bytes
    # 未压缩格式：04 + x + y
    return b"\x04" + x_bytes + y.to_bytes(32, "big")


def private_to_xonly_pubkey(d: int):
    """BIP-340 x-only 公钥（32 字节 x 坐标）。"""
    return scalar_mult(validate_private_key(d))[0].to_bytes(32, "big")


# ----------------------------------------------------------------------
# 8. 地址
# ----------------------------------------------------------------------
def p2pkh_address(pubkey: bytes, testnet: bool = False) -> str:
    """P2PKH 传统地址（1... / m/n...）。"""
    return base58check_encode(bytes([0x6F if testnet else 0x00]) + hash160(pubkey))


def p2sh_address(script: bytes, testnet: bool = False) -> str:
    """P2SH 脚本地址（3... / 2...）。"""
    return base58check_encode(bytes([0xC4 if testnet else 0x05]) + hash160(script))


def p2sh_p2wpkh_address(pubkey: bytes, testnet: bool = False) -> str:
    """P2SH 封装的 P2WPKH 地址（3...，兼容性隔离见证）。"""
    redeem_script = b"\x00\x14" + hash160(pubkey)
    return p2sh_address(redeem_script, testnet)


def p2wpkh_address(pubkey: bytes, testnet: bool = False) -> str:
    """原生隔离见证 v0 地址（bc1q... / tb1q...）。"""
    return encode_segwit_address("tb" if testnet else "bc", 0, hash160(pubkey))


def p2wsh_address(witness_script: bytes, testnet: bool = False) -> str:
    """原生隔离见证脚本地址（bc1q...，32 字节程序）。"""
    return encode_segwit_address("tb" if testnet else "bc", 0, sha256(witness_script))


def taproot_tweak(internal_xonly: bytes, merkle_root: bytes = b""):
    """BIP-341: 返回 (输出点 Q, tweak 整数)。Q = P + H(P||merkle_root)·G。"""
    if len(internal_xonly) != 32:
        raise ValueError("internal key 必须是 32 字节 x-only 公钥")
    point = lift_x(int.from_bytes(internal_xonly, "big"), odd=False)
    tweak = int.from_bytes(tagged_hash("TapTweak", internal_xonly + merkle_root), "big")
    if tweak >= N:
        raise ValueError("tweak 越界（概率可忽略）")
    return point_add(point, scalar_mult(tweak)), tweak


def p2tr_address(pubkey: bytes = None, internal_xonly: bytes = None,
                 merkle_root: bytes = b"", testnet: bool = False) -> str:
    """P2TR Taproot 地址（bc1p... / tb1p...，BIP-341 key-path，可选脚本树）。"""
    if internal_xonly is None:
        if pubkey is None:
            raise ValueError("需提供 pubkey 或 internal_xonly")
        internal_xonly = decompress_public_key(pubkey)[0].to_bytes(32, "big")
    q, _ = taproot_tweak(internal_xonly, merkle_root)
    return encode_segwit_address("tb" if testnet else "bc", 1, q[0].to_bytes(32, "big"))


def taproot_tweaked_private_key(d: int, merkle_root: bytes = b"") -> int:
    """BIP-341: key-path 花费时使用的 tweaked 私钥（内部密钥为奇数 y 时先取反）。"""
    validate_private_key(d)
    point = scalar_mult(d)
    if point[1] & 1:
        d = N - d
    tweak = int.from_bytes(tagged_hash("TapTweak", point[0].to_bytes(32, "big") + merkle_root), "big")
    q = (d + tweak) % N
    if q == 0:
        raise ValueError("tweak 后私钥为 0（概率可忽略）")
    return q


def address_to_script_pubkey(address: str) -> bytes:
    """地址 -> 锁定脚本 scriptPubKey（用于构造交易输出）。"""
    if address[:1] in "123mn" or address[:1] == "2":
        payload = base58check_decode(address)
        ver, h = payload[0], payload[1:]
        if len(h) != 20:
            raise ValueError("地址哈希长度非法")
        if ver in (0x00, 0x6F):  # P2PKH
            return b"\x76\xa9\x14" + h + b"\x88\xac"
        if ver in (0x05, 0xC4):  # P2SH
            return b"\xa9\x14" + h + b"\x87"
        raise ValueError("未知的 Base58 地址版本")
    _, witver, witprog = decode_segwit_address(address)
    if witver == 0:
        return bytes([0x00, len(witprog)]) + witprog
    return bytes([0x50 + witver, len(witprog)]) + witprog  # OP_1..OP_16


def decode_address(address: str) -> dict:
    """解析地址，返回 {type, network, hash/program}。"""
    if address[:1] in "123mn" or address[:1] == "2":
        payload = base58check_decode(address)
        ver, h = payload[0], payload[1:]
        names = {0x00: ("p2pkh", "mainnet"), 0x6F: ("p2pkh", "testnet"),
                 0x05: ("p2sh", "mainnet"), 0xC4: ("p2sh", "testnet")}
        if ver not in names:
            raise ValueError("未知的 Base58 地址版本")
        t, net = names[ver]
        return {"type": t, "network": net, "hash": h.hex()}
    hrp, witver, witprog = decode_segwit_address(address)
    net = {"bc": "mainnet", "tb": "testnet", "bcrt": "regtest"}.get(hrp, hrp)
    if witver == 0:
        t = "p2wpkh" if len(witprog) == 20 else "p2wsh"
    elif witver == 1 and len(witprog) == 32:
        t = "p2tr"
    else:
        t = f"witness_v{witver}"
    return {"type": t, "network": net, "program": witprog.hex()}


# ----------------------------------------------------------------------
# 9. ECDSA（RFC6979 确定性签名 / DER / 验签 / 公钥恢复）
# ----------------------------------------------------------------------
def _rfc6979_nonce(d: int, msg_hash: bytes, extra: bytes = b"") -> int:
    """RFC6979 确定性随机数 k（HMAC-DRBG-SHA256）。"""
    x = d.to_bytes(32, "big")
    h1 = (int.from_bytes(msg_hash, "big") % N).to_bytes(32, "big")
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = hmac_mod.new(k, v + b"\x00" + x + h1 + extra, hashlib.sha256).digest()
    v = hmac_mod.new(k, v, hashlib.sha256).digest()
    k = hmac_mod.new(k, v + b"\x01" + x + h1 + extra, hashlib.sha256).digest()
    v = hmac_mod.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac_mod.new(k, v, hashlib.sha256).digest()
        candidate = int.from_bytes(v, "big")
        if 1 <= candidate < N:
            return candidate
        k = hmac_mod.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac_mod.new(k, v, hashlib.sha256).digest()


def ecdsa_sign(msg_hash: bytes, d: int, extra_entropy: bytes = b""):
    """ECDSA 签名，返回 (r, s)，强制低 s（BIP-62/146）。"""
    validate_private_key(d)
    z = int.from_bytes(msg_hash, "big") % N
    k = _rfc6979_nonce(d, msg_hash, extra_entropy)
    r = scalar_mult(k)[0] % N
    s = (mod_inv(k, N) * (z + r * d)) % N
    if s > N // 2:
        s = N - s
    return r, s


def ecdsa_verify(msg_hash: bytes, sig, pubkey) -> bool:
    """ECDSA 验签。sig 为 (r, s)，pubkey 为点或字节串。"""
    r, s = sig
    if not (1 <= r < N and 1 <= s < N):
        return False
    if isinstance(pubkey, (bytes, bytearray)):
        pubkey = decompress_public_key(bytes(pubkey))
    z = int.from_bytes(msg_hash, "big") % N
    w = mod_inv(s, N)
    point = point_add(scalar_mult(z * w % N), scalar_mult(r * w % N, pubkey))
    return point is not INF and point[0] % N == r


def der_encode_signature(r: int, s: int) -> bytes:
    """(r, s) -> DER 编码签名。"""
    def enc(x):
        b = x.to_bytes((x.bit_length() + 7) // 8 or 1, "big")
        return b"\x00" + b if b[0] & 0x80 else b
    rb, sb = enc(r), enc(s)
    return b"\x30" + bytes([4 + len(rb) + len(sb)]) + b"\x02" + bytes([len(rb)]) + rb \
        + b"\x02" + bytes([len(sb)]) + sb


def der_decode_signature(der: bytes):
    """DER 编码签名 -> (r, s)。"""
    if len(der) < 8 or der[0] != 0x30 or der[1] != len(der) - 2:
        raise ValueError("非法 DER 签名")
    if der[2] != 0x02:
        raise ValueError("非法 DER 签名")
    lr = der[3]
    r = int.from_bytes(der[4:4 + lr], "big")
    if der[4 + lr] != 0x02:
        raise ValueError("非法 DER 签名")
    ls = der[5 + lr]
    s = int.from_bytes(der[6 + lr:6 + lr + ls], "big")
    return r, s


def ecdsa_recover(msg_hash: bytes, sig, recid: int):
    """由签名和恢复 ID (0..3) 恢复公钥点。"""
    r, s = sig
    if not 0 <= recid <= 3:
        raise ValueError("recid 必须是 0..3")
    x = r + (recid >> 1) * N
    if x >= P:
        raise ValueError("recid 对应 x 越界")
    r_point = lift_x(x, odd=bool(recid & 1))
    if scalar_mult(N, r_point) is not INF:
        raise ValueError("R 点阶数非法")
    z = int.from_bytes(msg_hash, "big") % N
    r_inv = mod_inv(r, N)
    # Q = r^-1 (s·R - z·G)
    return point_add(scalar_mult(s * r_inv % N, r_point),
                     scalar_mult((-z * r_inv) % N))


def ecdsa_sign_compact(msg_hash: bytes, d: int, compressed: bool = True) -> bytes:
    """65 字节可恢复签名：header(1) || r(32) || s(32)。"""
    validate_private_key(d)
    z = int.from_bytes(msg_hash, "big") % N
    k = _rfc6979_nonce(d, msg_hash)
    r_point = scalar_mult(k)
    r = r_point[0] % N
    s = (mod_inv(k, N) * (z + r * d)) % N
    recid = (r_point[1] & 1) | (2 if r_point[0] >= N else 0)
    if s > N // 2:
        s = N - s
        recid ^= 1
    header = 27 + recid + (4 if compressed else 0)
    return bytes([header]) + r.to_bytes(32, "big") + s.to_bytes(32, "big")


def ecdsa_recover_compact(msg_hash: bytes, compact_sig: bytes):
    """65 字节 compact 签名 -> (公钥点, 是否压缩标志)。"""
    if len(compact_sig) != 65:
        raise ValueError("compact 签名必须是 65 字节")
    header = compact_sig[0]
    if not 27 <= header <= 34:
        raise ValueError("compact 签名 header 非法")
    compressed = header >= 31
    recid = header - 27 - (4 if compressed else 0)
    sig = (int.from_bytes(compact_sig[1:33], "big"), int.from_bytes(compact_sig[33:], "big"))
    return ecdsa_recover(msg_hash, sig, recid), compressed


# ----------------------------------------------------------------------
# 10. Schnorr 签名（BIP-340）
# ----------------------------------------------------------------------
def schnorr_sign(msg: bytes, d: int, aux_rand: bytes = None) -> bytes:
    """BIP-340 Schnorr 签名（64 字节 R.x || s）。msg 须为 32 字节。"""
    validate_private_key(d)
    if len(msg) != 32:
        raise ValueError("BIP-340 消息必须是 32 字节")
    if aux_rand is None:
        aux_rand = secrets.token_bytes(32)
    if len(aux_rand) != 32:
        raise ValueError("aux_rand 必须是 32 字节")
    p_point = scalar_mult(d)
    if p_point[1] & 1:  # 内部公钥必须为偶数 y
        d = N - d
    px = p_point[0].to_bytes(32, "big")
    t = bytes(a ^ b for a, b in zip(d.to_bytes(32, "big"), tagged_hash("BIP0340/aux", aux_rand)))
    k0 = int.from_bytes(tagged_hash("BIP0340/nonce", t + px + msg), "big") % N
    if k0 == 0:
        raise RuntimeError("Schnorr 随机数为 0（概率可忽略）")
    r_point = scalar_mult(k0)
    k = N - k0 if r_point[1] & 1 else k0
    rx = r_point[0].to_bytes(32, "big")
    e = int.from_bytes(tagged_hash("BIP0340/challenge", rx + px + msg), "big") % N
    return rx + ((k + e * d) % N).to_bytes(32, "big")


def schnorr_verify(msg: bytes, xonly_pubkey: bytes, sig: bytes) -> bool:
    """BIP-340 Schnorr 验签。"""
    if len(msg) != 32 or len(xonly_pubkey) != 32 or len(sig) != 64:
        return False
    px = int.from_bytes(xonly_pubkey, "big")
    r = int.from_bytes(sig[:32], "big")
    s = int.from_bytes(sig[32:], "big")
    if px >= P or r >= P or s >= N:
        return False
    try:
        p_point = lift_x(px, odd=False)
    except (ValueError, AssertionError):
        return False
    e = int.from_bytes(tagged_hash("BIP0340/challenge", sig[:32] + xonly_pubkey + msg), "big") % N
    r_point = point_add(scalar_mult(s), point_neg(scalar_mult(e, p_point)))
    return r_point is not INF and not (r_point[1] & 1) and r_point[0] == r


# ----------------------------------------------------------------------
# 11. 比特币消息签名（Bitcoin Signed Message）
# ----------------------------------------------------------------------
def _varint(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + n.to_bytes(2, "little")
    if n <= 0xFFFFFFFF:
        return b"\xfe" + n.to_bytes(4, "little")
    return b"\xff" + n.to_bytes(8, "little")


def message_magic_hash(message: str) -> bytes:
    """比特币消息签名魔数哈希：hash256(varint前缀 || 消息)。"""
    magic = b"\x18Bitcoin Signed Message:\n"
    msg = message.encode("utf-8")
    return hash256(magic + _varint(len(msg)) + msg)


def sign_message(message: str, d: int, compressed: bool = True) -> str:
    """签名任意文本消息，返回 base64 编码的 compact 签名。"""
    import base64
    return base64.b64encode(ecdsa_sign_compact(message_magic_hash(message), d, compressed)).decode()


def verify_message(address: str, message: str, signature_b64: str) -> bool:
    """验证消息签名（地址为签名者的 P2PKH 地址）。"""
    import base64
    try:
        sig = base64.b64decode(signature_b64)
        point, compressed = ecdsa_recover_compact(message_magic_hash(message), sig)
    except Exception:
        return False
    return p2pkh_address(point_to_public_key(point, compressed)) == address


# ----------------------------------------------------------------------
# 12. 交易：构造 / 序列化 / 解析 / 签名
# ----------------------------------------------------------------------
SIGHASH_ALL = 0x01
SIGHASH_DEFAULT = 0x00  # Taproot 默认


def _read_varint(buf: bytes, off: int):
    first = buf[off]
    if first < 0xFD:
        return first, off + 1
    if first == 0xFD:
        return int.from_bytes(buf[off + 1:off + 3], "little"), off + 3
    if first == 0xFE:
        return int.from_bytes(buf[off + 1:off + 5], "little"), off + 5
    return int.from_bytes(buf[off + 1:off + 9], "little"), off + 9


def _push_data(data: bytes) -> bytes:
    """脚本 push 操作前缀。"""
    n = len(data)
    if n < 0x4C:
        return bytes([n]) + data
    if n <= 0xFF:
        return b"\x4c" + bytes([n]) + data
    if n <= 0xFFFF:
        return b"\x4d" + n.to_bytes(2, "little") + data
    raise ValueError("push 数据过长")


class TxIn:
    """交易输入。prev_txid 为人类可读的大端 hex 字符串。"""

    def __init__(self, prev_txid: str, vout: int, script_sig: bytes = b"",
                 sequence: int = 0xFFFFFFFF):
        self.prev_hash = bytes.fromhex(prev_txid)[::-1]  # 内部小端
        self.vout = vout
        self.script_sig = script_sig
        self.sequence = sequence

    def serialize(self) -> bytes:
        return (self.prev_hash + self.vout.to_bytes(4, "little")
                + _varint(len(self.script_sig)) + self.script_sig
                + self.sequence.to_bytes(4, "little"))


class TxOut:
    """交易输出。amount 单位：聪（satoshi）。"""

    def __init__(self, amount: int, script_pubkey: bytes):
        self.amount = amount
        self.script_pubkey = script_pubkey

    @classmethod
    def to_address(cls, amount: int, address: str):
        return cls(amount, address_to_script_pubkey(address))

    def serialize(self) -> bytes:
        return (self.amount.to_bytes(8, "little")
                + _varint(len(self.script_pubkey)) + self.script_pubkey)


class Transaction:
    """比特币交易（支持隔离见证序列化与解析）。"""

    def __init__(self, version: int = 2, locktime: int = 0):
        self.version = version
        self.locktime = locktime
        self.inputs = []     # list[TxIn]
        self.outputs = []    # list[TxOut]
        self.witnesses = []  # list[list[bytes]]，与 inputs 一一对应

    # ---- 构造 ----
    def add_input(self, prev_txid: str, vout: int, sequence: int = 0xFFFFFFFF) -> int:
        self.inputs.append(TxIn(prev_txid, vout, sequence=sequence))
        self.witnesses.append([])
        return len(self.inputs) - 1

    def add_output(self, amount: int, address: str) -> int:
        self.outputs.append(TxOut.to_address(amount, address))
        return len(self.outputs) - 1

    # ---- 序列化 ----
    def has_witness(self) -> bool:
        return any(self.witnesses)

    def serialize(self, with_witness: bool = True) -> bytes:
        out = self.version.to_bytes(4, "little")
        use_wit = with_witness and self.has_witness()
        if use_wit:
            out += b"\x00\x01"
        out += _varint(len(self.inputs))
        for txin in self.inputs:
            out += txin.serialize()
        out += _varint(len(self.outputs))
        for txout in self.outputs:
            out += txout.serialize()
        if use_wit:
            for wit in self.witnesses:
                out += _varint(len(wit))
                for item in wit:
                    out += _varint(len(item)) + item
        return out + self.locktime.to_bytes(4, "little")

    @classmethod
    def parse(cls, raw) -> "Transaction":
        """解析序列化交易（hex 字符串或 bytes）。"""
        if isinstance(raw, str):
            raw = bytes.fromhex(raw)
        tx = cls(int.from_bytes(raw[0:4], "little"))
        off = 4
        has_wit = False
        if raw[off:off + 2] == b"\x00\x01":
            has_wit = True
            off += 2
        n_in, off = _read_varint(raw, off)
        for _ in range(n_in):
            prev = raw[off:off + 32][::-1].hex()
            vout = int.from_bytes(raw[off + 32:off + 36], "little")
            off += 36
            slen, off = _read_varint(raw, off)
            script = raw[off:off + slen]
            off += slen
            seq = int.from_bytes(raw[off:off + 4], "little")
            off += 4
            tx.inputs.append(TxIn(prev, vout, script, seq))
            tx.witnesses.append([])
        n_out, off = _read_varint(raw, off)
        for _ in range(n_out):
            amount = int.from_bytes(raw[off:off + 8], "little")
            off += 8
            slen, off = _read_varint(raw, off)
            tx.outputs.append(TxOut(amount, raw[off:off + slen]))
            off += slen
        if has_wit:
            for i in range(n_in):
                n_item, off = _read_varint(raw, off)
                for _ in range(n_item):
                    ilen, off = _read_varint(raw, off)
                    tx.witnesses[i].append(raw[off:off + ilen])
                    off += ilen
        tx.locktime = int.from_bytes(raw[off:off + 4], "little")
        return tx

    def txid(self) -> str:
        """交易 ID（不含 witness 的双 SHA256，大端 hex）。"""
        return hash256(self.serialize(with_witness=False))[::-1].hex()

    def wtxid(self) -> str:
        return hash256(self.serialize(with_witness=True))[::-1].hex()

    # ---- sighash ----
    def sighash_legacy(self, idx: int, script_pubkey: bytes, sighash_type: int = SIGHASH_ALL) -> bytes:
        """传统 sighash（P2PKH/P2SH 输入签名用），仅支持 SIGHASH_ALL。"""
        if sighash_type != SIGHASH_ALL:
            raise NotImplementedError("仅实现了 SIGHASH_ALL")
        data = self.version.to_bytes(4, "little") + _varint(len(self.inputs))
        for i, txin in enumerate(self.inputs):
            script = script_pubkey if i == idx else b""
            data += txin.prev_hash + txin.vout.to_bytes(4, "little")
            data += _varint(len(script)) + script + txin.sequence.to_bytes(4, "little")
        data += _varint(len(self.outputs))
        for txout in self.outputs:
            data += txout.serialize()
        data += self.locktime.to_bytes(4, "little") + sighash_type.to_bytes(4, "little")
        return hash256(data)

    def sighash_segwit_v0(self, idx: int, script_code: bytes, amount: int,
                          sighash_type: int = SIGHASH_ALL) -> bytes:
        """BIP-143 sighash（P2WPKH/P2WSH/P2SH-P2WPKH），仅支持 SIGHASH_ALL。"""
        if sighash_type != SIGHASH_ALL:
            raise NotImplementedError("仅实现了 SIGHASH_ALL")
        hash_prevouts = hash256(b"".join(
            t.prev_hash + t.vout.to_bytes(4, "little") for t in self.inputs))
        hash_sequence = hash256(b"".join(
            t.sequence.to_bytes(4, "little") for t in self.inputs))
        hash_outputs = hash256(b"".join(t.serialize() for t in self.outputs))
        txin = self.inputs[idx]
        preimage = (self.version.to_bytes(4, "little") + hash_prevouts + hash_sequence
                    + txin.prev_hash + txin.vout.to_bytes(4, "little")
                    + _varint(len(script_code)) + script_code
                    + amount.to_bytes(8, "little") + txin.sequence.to_bytes(4, "little")
                    + hash_outputs + self.locktime.to_bytes(4, "little")
                    + sighash_type.to_bytes(4, "little"))
        return hash256(preimage)

    def sighash_taproot(self, idx: int, amounts, script_pubkeys,
                        hash_type: int = SIGHASH_DEFAULT) -> bytes:
        """BIP-341 key-path sighash（hash_type 0x00 或 0x01，无 annex，ext_flag=0）。

        amounts / script_pubkeys 必须与所有输入一一对应（被花费 UTXO 的信息）。
        """
        if hash_type not in (SIGHASH_DEFAULT, SIGHASH_ALL):
            raise NotImplementedError("仅实现了 SIGHASH_DEFAULT / SIGHASH_ALL")
        if len(amounts) != len(self.inputs) or len(script_pubkeys) != len(self.inputs):
            raise ValueError("amounts/script_pubkeys 必须与输入数量一致")
        msg = bytes([hash_type])
        msg += self.version.to_bytes(4, "little") + self.locktime.to_bytes(4, "little")
        msg += hash256(b"".join(t.prev_hash + t.vout.to_bytes(4, "little") for t in self.inputs))
        msg += hash256(b"".join(a.to_bytes(8, "little") for a in amounts))
        msg += hash256(b"".join(_varint(len(s)) + s for s in script_pubkeys))
        msg += hash256(b"".join(t.sequence.to_bytes(4, "little") for t in self.inputs))
        msg += hash256(b"".join(t.serialize() for t in self.outputs))
        msg += b"\x00"  # spend_type = ext_flag*2 + annex_present = 0
        msg += idx.to_bytes(4, "little")
        return tagged_hash("TapSighash", b"\x00" + msg)

    # ---- 签名 ----
    def sign_p2pkh(self, idx: int, d: int, prev_script_pubkey: bytes,
                   sighash_type: int = SIGHASH_ALL):
        """签名 P2PKH 输入（prev_script_pubkey 为被花费 UTXO 的锁定脚本）。"""
        h = self.sighash_legacy(idx, prev_script_pubkey, sighash_type)
        r, s = ecdsa_sign(h, d)
        sig = der_encode_signature(r, s) + bytes([sighash_type])
        pubkey = private_to_public_key(d, compressed=True)
        self.inputs[idx].script_sig = _push_data(sig) + _push_data(pubkey)

    def sign_p2wpkh(self, idx: int, d: int, prev_amount: int,
                    sighash_type: int = SIGHASH_ALL):
        """签名原生 P2WPKH 输入（需被花费 UTXO 的金额，单位聪）。"""
        pubkey = private_to_public_key(d, compressed=True)
        script_code = b"\x76\xa9\x14" + hash160(pubkey) + b"\x88\xac"
        h = self.sighash_segwit_v0(idx, script_code, prev_amount, sighash_type)
        r, s = ecdsa_sign(h, d)
        sig = der_encode_signature(r, s) + bytes([sighash_type])
        self.witnesses[idx] = [sig, pubkey]

    def sign_p2sh_p2wpkh(self, idx: int, d: int, prev_amount: int,
                         sighash_type: int = SIGHASH_ALL):
        """签名 P2SH-P2WPKH 输入（scriptSig 中放 redeemScript，签名放 witness）。"""
        pubkey = private_to_public_key(d, compressed=True)
        redeem_script = b"\x00\x14" + hash160(pubkey)
        self.inputs[idx].script_sig = _push_data(redeem_script)
        script_code = b"\x76\xa9\x14" + hash160(pubkey) + b"\x88\xac"
        h = self.sighash_segwit_v0(idx, script_code, prev_amount, sighash_type)
        r, s = ecdsa_sign(h, d)
        sig = der_encode_signature(r, s) + bytes([sighash_type])
        self.witnesses[idx] = [sig, pubkey]

    def sign_p2tr(self, idx: int, d: int, prev_amounts, prev_script_pubkeys,
                  hash_type: int = SIGHASH_DEFAULT):
        """签名 P2TR key-path 输入。prev_amounts/prev_script_pubkeys 覆盖所有输入。"""
        h = self.sighash_taproot(idx, prev_amounts, prev_script_pubkeys, hash_type)
        tweaked = taproot_tweaked_private_key(d)
        sig = schnorr_sign(h, tweaked)
        if hash_type != SIGHASH_DEFAULT:
            sig += bytes([hash_type])
        self.witnesses[idx] = [sig]


# ----------------------------------------------------------------------
# 13. HD 钱包（BIP-32）
# ----------------------------------------------------------------------
HARDENED = 0x80000000

_XPRV_VERSION = {False: bytes.fromhex("0488ade4"), True: bytes.fromhex("04358394")}
_XPUB_VERSION = {False: bytes.fromhex("0488b21e"), True: bytes.fromhex("043587cf")}


class HDNode:
    """BIP-32 分层确定性钱包节点（私钥节点或可 neuter 的公钥节点）。"""

    def __init__(self, private_key: int = None, public_point=None, chain_code: bytes = b"",
                 depth: int = 0, parent_fingerprint: bytes = b"\x00" * 4,
                 child_number: int = 0, testnet: bool = False):
        if private_key is None and public_point is None:
            raise ValueError("必须提供私钥或公钥")
        if len(chain_code) != 32:
            raise ValueError("chain code 必须是 32 字节")
        self.private_key = private_key
        self.public_point = public_point if public_point is not None else scalar_mult(private_key)
        self.chain_code = chain_code
        self.depth = depth
        self.parent_fingerprint = parent_fingerprint
        self.child_number = child_number
        self.testnet = testnet

    # ---- 构造 ----
    @classmethod
    def from_seed(cls, seed: bytes, testnet: bool = False) -> "HDNode":
        """由种子（BIP-39 助记词派生的 64 字节）生成主密钥。"""
        if not 16 <= len(seed) <= 64:
            raise ValueError("种子长度建议 16..64 字节")
        i = hmac_mod.new(b"Bitcoin seed", seed, hashlib.sha512).digest()
        d = int.from_bytes(i[:32], "big")
        if d == 0 or d >= N:
            raise ValueError("无效的主密钥（概率可忽略）")
        return cls(private_key=d, chain_code=i[32:], testnet=testnet)

    @classmethod
    def from_base58(cls, xkey: str) -> "HDNode":
        """导入 xprv/xpub/tprv/tpub。"""
        payload = base58check_decode(xkey.strip())
        if len(payload) != 78:
            raise ValueError("扩展密钥长度非法")
        version, key_data = payload[:4], payload[45:]
        if version in _XPRV_VERSION.values():
            if key_data[0] != 0:
                raise ValueError("xprv 密钥数据非法")
            node = cls(private_key=int.from_bytes(key_data[1:], "big"), chain_code=payload[13:45])
        elif version in _XPUB_VERSION.values():
            node = cls(public_point=decompress_public_key(key_data), chain_code=payload[13:45])
        else:
            raise ValueError("未知的扩展密钥版本")
        node.testnet = version in (_XPRV_VERSION[True], _XPUB_VERSION[True])
        node.depth = payload[4]
        node.parent_fingerprint = payload[5:9]
        node.child_number = int.from_bytes(payload[9:13], "big")
        return node

    # ---- 派生 ----
    def public_key(self, compressed: bool = True) -> bytes:
        return point_to_public_key(self.public_point, compressed)

    def fingerprint(self) -> bytes:
        return hash160(self.public_key())[:4]

    def child(self, index: int) -> "HDNode":
        """派生子节点。index >= 0x80000000 为强化派生（需要私钥）。"""
        if not 0 <= index <= 0xFFFFFFFF:
            raise ValueError("index 越界")
        if index >= HARDENED:
            if self.private_key is None:
                raise ValueError("强化派生需要私钥节点")
            data = b"\x00" + self.private_key.to_bytes(32, "big") + index.to_bytes(4, "big")
        else:
            data = self.public_key() + index.to_bytes(4, "big")
        i = hmac_mod.new(self.chain_code, data, hashlib.sha512).digest()
        il, ir = int.from_bytes(i[:32], "big"), i[32:]
        if il >= N:
            raise ValueError("无效的子密钥（概率可忽略，换下一个 index）")
        if self.private_key is not None:
            child_priv = (il + self.private_key) % N
            if child_priv == 0:
                raise ValueError("无效的子密钥（概率可忽略，换下一个 index）")
            return HDNode(private_key=child_priv, chain_code=ir, depth=self.depth + 1,
                          parent_fingerprint=self.fingerprint(), child_number=index,
                          testnet=self.testnet)
        child_point = point_add(scalar_mult(il), self.public_point)
        if child_point is INF:
            raise ValueError("无效的子密钥（概率可忽略，换下一个 index）")
        return HDNode(public_point=child_point, chain_code=ir, depth=self.depth + 1,
                      parent_fingerprint=self.fingerprint(), child_number=index,
                      testnet=self.testnet)

    def derive(self, path: str) -> "HDNode":
        """按路径派生，如 "m/44'/0'/0'/0/0"（' 或 h/H 表示强化）。"""
        node = self
        parts = path.split("/")
        if parts[0] in ("m", "M"):
            parts = parts[1:]
        for part in parts:
            if part[-1:] in ("'", "h", "H"):
                node = node.child(int(part[:-1]) + HARDENED)
            else:
                node = node.child(int(part))
        return node

    def neutered(self) -> "HDNode":
        """去除私钥，得到仅公钥节点（可继续做普通派生）。"""
        return HDNode(public_point=self.public_point, chain_code=self.chain_code,
                      depth=self.depth, parent_fingerprint=self.parent_fingerprint,
                      child_number=self.child_number, testnet=self.testnet)

    # ---- 序列化 ----
    def to_base58(self, private: bool = None) -> str:
        """导出 xprv/xpub。private=None 时自动按节点是否含私钥决定。"""
        if private is None:
            private = self.private_key is not None
        if private and self.private_key is None:
            raise ValueError("公钥节点无法导出 xprv")
        version = (_XPRV_VERSION if private else _XPUB_VERSION)[self.testnet]
        key_data = (b"\x00" + self.private_key.to_bytes(32, "big")) if private else self.public_key()
        payload = (version + bytes([self.depth]) + self.parent_fingerprint
                   + self.child_number.to_bytes(4, "big") + self.chain_code + key_data)
        return base58check_encode(payload)

    # ---- 地址便捷方法 ----
    def p2pkh_address(self) -> str:
        return p2pkh_address(self.public_key(), self.testnet)

    def p2wpkh_address(self) -> str:
        return p2wpkh_address(self.public_key(), self.testnet)

    def p2tr_address(self) -> str:
        return p2tr_address(pubkey=self.public_key(), testnet=self.testnet)

    def wif(self, compressed: bool = True) -> str:
        if self.private_key is None:
            raise ValueError("公钥节点无私钥")
        return private_key_to_wif(self.private_key, compressed, self.testnet)


# ----------------------------------------------------------------------
# 14. 助记词（BIP-39）
# ----------------------------------------------------------------------
_WORDLIST_CACHE = None


def _load_wordlist():
    """加载 BIP-39 英文词表（bip39_english.txt，与本文件同目录）。"""
    global _WORDLIST_CACHE
    if _WORDLIST_CACHE is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bip39_english.txt")
        with open(path, "r", encoding="utf-8") as f:
            words = [w.strip() for w in f if w.strip()]
        if len(words) != 2048:
            raise ValueError("BIP-39 词表必须恰好 2048 个词")
        _WORDLIST_CACHE = words
    return _WORDLIST_CACHE


def entropy_to_mnemonic(entropy: bytes) -> str:
    """熵（16/20/24/28/32 字节）-> 助记词。"""
    if len(entropy) not in (16, 20, 24, 28, 32):
        raise ValueError("熵必须是 16/20/24/28/32 字节")
    words = _load_wordlist()
    bits = bin(int.from_bytes(entropy, "big"))[2:].zfill(len(entropy) * 8)
    checksum = bin(sha256(entropy)[0])[2:].zfill(8)[:len(entropy) * 8 // 32]
    full = bits + checksum
    return " ".join(words[int(full[i:i + 11], 2)] for i in range(0, len(full), 11))


def mnemonic_to_entropy(mnemonic: str) -> bytes:
    """助记词 -> 熵（并校验校验位）。"""
    words = _load_wordlist()
    index = {w: i for i, w in enumerate(words)}
    parts = unicodedata.normalize("NFKD", mnemonic.strip().lower()).split()
    if len(parts) not in (12, 15, 18, 21, 24):
        raise ValueError("助记词数量必须是 12/15/18/21/24")
    try:
        bits = "".join(bin(index[w])[2:].zfill(11) for w in parts)
    except KeyError as e:
        raise ValueError(f"助记词不在词表中: {e}")
    ent_len = len(bits) * 32 // 33
    entropy = int(bits[:ent_len], 2).to_bytes(ent_len // 8, "big")
    if entropy_to_mnemonic(entropy) != " ".join(parts):
        raise ValueError("助记词校验位错误")
    return entropy


def validate_mnemonic(mnemonic: str) -> bool:
    try:
        mnemonic_to_entropy(mnemonic)
        return True
    except ValueError:
        return False


def generate_mnemonic(strength: int = 128) -> str:
    """生成新助记词。strength 为熵位数（128->12 词，256->24 词）。"""
    if strength % 32 or not 128 <= strength <= 256:
        raise ValueError("strength 必须是 128..256 且为 32 的倍数")
    return entropy_to_mnemonic(secrets.token_bytes(strength // 8))


def mnemonic_to_seed(mnemonic: str, passphrase: str = "") -> bytes:
    """助记词 -> 64 字节种子（PBKDF2-HMAC-SHA512，2048 轮，可喂给 HDNode.from_seed）。"""
    m = unicodedata.normalize("NFKD", mnemonic)
    salt = unicodedata.normalize("NFKD", "mnemonic" + passphrase)
    return hashlib.pbkdf2_hmac("sha512", m.encode("utf-8"), salt.encode("utf-8"), 2048, dklen=64)


# ----------------------------------------------------------------------
# 测试（官方测试向量：BIP-32/39/143/173/340/341/350 + Bitcoin Wiki）
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # ==== 1. 私钥 -> 公钥 ====
    pub = private_to_public_key(1, compressed=False)
    assert pub.hex() == (
        "04"
        "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
        "483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8")
    assert private_to_public_key(1).hex() == \
        "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
    print("[OK] 1. 私钥 -> 压缩/未压缩公钥")

    # ==== 2. WIF ====
    assert private_key_to_wif(1, compressed=False) == "5HpHagT65TZzG1PH3CSu63k8DbpvD8s5ip4nEB3kEsreAnchuDf"
    assert private_key_to_wif(1, compressed=True) == "KwDiBf89QgGbjEhKnhXJuH7LrciVrZi3qYjgd9M7rFU73sVHnoWn"
    assert wif_to_private_key("KwDiBf89QgGbjEhKnhXJuH7LrciVrZi3qYjgd9M7rFU73sVHnoWn") == (1, True, False)
    assert parse_private_key("5HpHagT65TZzG1PH3CSu63k8DbpvD8s5ip4nEB3kEsreAnchuDf") == 1
    d_rand = generate_private_key()
    assert wif_to_private_key(private_key_to_wif(d_rand, True))[0] == d_rand
    print("[OK] 2. WIF 编解码（含 Bitcoin Wiki 向量）")

    # ==== 3. 地址 ====
    pub_u = private_to_public_key(1, compressed=False)
    pub_c = private_to_public_key(1, compressed=True)
    assert hash160(pub_c).hex() == "751e76e8199196d454941c45d1b3a323f1433bd6"
    assert p2pkh_address(pub_u) == "1EHNa6Q4Jz2uvNExL497mE43ikXhwF6kZm"   # 著名的"私钥 1"地址
    assert p2pkh_address(pub_c) == "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH"
    assert p2wpkh_address(pub_c) == "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"  # BIP-173 向量
    assert decode_address(p2tr_address(pub_c))["type"] == "p2tr"
    # BIP-341 key-path-only 向量
    assert p2tr_address(internal_xonly=bytes.fromhex(
        "d6889cb081036e0faefa3a35157ad71086b123b2b144b649798b494c300a961d")) == \
        "bc1p2wsldez5mud2yam29q22wgfh9439spgduvct83k3pm50fcxa5dps59h4z5"
    # 地址 -> scriptPubKey -> 回解
    info = decode_address("1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH")
    assert info["type"] == "p2pkh" and info["network"] == "mainnet"
    assert address_to_script_pubkey("1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH").hex() == \
        "76a914751e76e8199196d454941c45d1b3a323f1433bd688ac"
    assert address_to_script_pubkey("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4").hex() == \
        "0014751e76e8199196d454941c45d1b3a323f1433bd6"
    print("[OK] 3. P2PKH / P2WPKH / P2TR 地址（含 BIP-341 向量）")

    # ==== 4. Bech32 / Bech32m（BIP-173 / BIP-350 向量） ====
    valid_bech32 = ("A12UEL5L", "a12uel5l",
                    "an83characterlonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1tt5tgs",
                    "abcdef1qpzry9x8gf2tvdw0s3jn54khce6mua7lmqqqxw",
                    "11qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqc8247j",
                    "split1checkupstagehandshakeupstreamerranterredcaperred2y9e3w", "?1ezyfcl")
    for s in valid_bech32:
        hrp, data, spec = bech32_decode(s)
        assert spec == "bech32"
        assert bech32_encode(hrp, data, spec) == s.lower()  # 重编码 roundtrip
    valid_bech32m = ("A1LQFN3A", "a1lqfn3a",
                     "an83characterlonghumanreadablepartthatcontainsthetheexcludedcharactersbioandnumber11sg7hg6",
                     "abcdef1l7aum6echk45nj3s0wdvt2fg8x9yrzpqzd3ryx",
                     "11llllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllludsr8",
                     "split1checkupstagehandshakeupstreamerranterredcaperredlc445v", "?1v759aa")
    for s in valid_bech32m:
        hrp, data, spec = bech32_decode(s)
        assert spec == "bech32m"
        assert bech32_encode(hrp, data, spec) == s.lower()
    for bad in (" 1nwldj5", "\x7f1axkwrx",
                "an84characterslonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1569pvx",
                "pzry9x0s0muk", "1pzry9x0s0muk", "x1b4n0q5v", "li1dgmt3", "A1G7SGD8", "10a06t8", "1qzzfhee"):
        try:
            bech32_decode(bad)
            raise AssertionError(f"非法 Bech32 未被发现: {bad!r}")
        except ValueError:
            pass
    # BIP-350 segwit 地址 -> scriptPubKey 向量（含 v1/v2/v16 高版本）
    for addr, spk in (
        ("BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4", "0014751e76e8199196d454941c45d1b3a323f1433bd6"),
        ("tb1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3q0sl5k7",
         "00201863143c14c5166804bd19203356da136c985678cd4d27a1b8c6329604903262"),
        ("bc1pw508d6qejxtdg4y5r3zarvary0c5xw7kw508d6qejxtdg4y5r3zarvary0c5xw7kt5nd6y",
         "5128751e76e8199196d454941c45d1b3a323f1433bd6751e76e8199196d454941c45d1b3a323f1433bd6"),
        ("BC1SW50QGDZ25J", "6002751e"),
        ("bc1zw508d6qejxtdg4y5r3zarvaryvaxxpcs", "5210751e76e8199196d454941c45d1b3a323"),
        ("tb1pqqqqp399et2xygdj5xreqhjjvcmzhxw4aywxecjdzew6hylgvsesf3hn0c",
         "5120000000c4a5cad46221b2a187905e5266362b99d5e91c6ce24d165dab93e86433"),
        ("bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0",
         "512079be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"),
    ):
        assert address_to_script_pubkey(addr).hex() == spk
        # 非法：v1+ 用 bech32 / v0 用 bech32m
    for bad_addr in ("bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqh2y7hd",
                     "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kemeawh"):
        try:
            decode_segwit_address(bad_addr)
            raise AssertionError(f"非法 segwit 地址未被发现: {bad_addr}")
        except ValueError:
            pass
    print("[OK] 4. Bech32/Bech32m 编解码 + segwit 地址（BIP-173/350 向量）")

    # ==== 5. RIPEMD-160 纯 Python 后备 ====
    assert _ripemd160_pure(b"").hex() == "9c1185a5c5e9fc54612808977ee8f548b2258d31"
    for msg in (b"", b"abc", b"hello bitcoin" * 100):
        assert _ripemd160_pure(msg) == ripemd160(msg)
    print("[OK] 5. RIPEMD-160 纯 Python 实现与 hashlib 一致")

    # ==== 6. ECDSA ====
    msg_h = sha256(b"hello bitcoin")
    d_test = 0xE9873D79C6D87DC0FB6A5778633389F4453213303DA61F20BD67FC233AA33262
    r, s = ecdsa_sign(msg_h, d_test)
    assert s <= N // 2
    assert ecdsa_verify(msg_h, (r, s), private_to_public_key(d_test))
    assert not ecdsa_verify(sha256(b"evil"), (r, s), private_to_public_key(d_test))
    assert der_decode_signature(der_encode_signature(r, s)) == (r, s)
    for recid in range(4):
        try:
            q = ecdsa_recover(msg_h, (r, s), recid)
            if point_to_public_key(q, False) == private_to_public_key(d_test, False):
                break
        except ValueError:
            continue
    else:
        raise AssertionError("ECDSA 公钥恢复失败")
    sig65 = ecdsa_sign_compact(msg_h, d_test, compressed=True)
    q2, comp2 = ecdsa_recover_compact(msg_h, sig65)
    assert comp2 and point_to_public_key(q2) == private_to_public_key(d_test)
    print("[OK] 6. ECDSA 签名/验签/DER/公钥恢复")

    # ==== 7. Schnorr（BIP-340 官方向量 0-3） ====
    bip340 = [
        ("0000000000000000000000000000000000000000000000000000000000000003",
         "F9308A019258C31049344F85F89D5229B531C845836F99B08601F113BCE036F9",
         "0000000000000000000000000000000000000000000000000000000000000000",
         "0000000000000000000000000000000000000000000000000000000000000000",
         "E907831F80848D1069A5371B402410364BDF1C5F8307B0084C55F1CE2DCA821525F66A4A85EA8B71E482A74F382D2CE5EBEEE8FDB2172F477DF4900D310536C0"),
        ("B7E151628AED2A6ABF7158809CF4F3C762E7160F38B4DA56A784D9045190CFEF",
         "DFF1D77F2A671C5F36183726DB2341BE58FEAE1DA2DECED843240F7B502BA659",
         "0000000000000000000000000000000000000000000000000000000000000001",
         "243F6A8885A308D313198A2E03707344A4093822299F31D0082EFA98EC4E6C89",
         "6896BD60EEAE296DB48A229FF71DFE071BDE413E6D43F917DC8DCF8C78DE33418906D11AC976ABCCB20B091292BFF4EA897EFCB639EA871CFA95F6DE339E4B0A"),
        ("C90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B14E5C9",
         "DD308AFEC5777E13121FA72B9CC1B7CC0139715309B086C960E18FD969774EB8",
         "C87AA53824B4D7AE2EB035A2B5BBBCCC080E76CDC6D1692C4B0B62D798E6D906",
         "7E2D58D8B3BCDF1ABADEC7829054F90DDA9805AAB56C77333024B9D0A508B75C",
         "5831AAEED7B44BB74E5EAB94BA9D4294C49BCF2A60728D8B4C200F50DD313C1BAB745879A5AD954A72C45A91C3A51D3C7ADEA98D82F8481E0E1E03674A6F3FB7"),
        ("0B432B2677937381AEF05BB02A66ECD012773062CF3FA2549E44F58ED2401710",
         "25D1DFF95105F5253C4022F628A996AD3A0D95FBF21D468A1B33F8C160D8F517",
         "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
         "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
         "7EB0509757E246F19449885651611CB965ECC1A187DD51B64FDA1EDC9637D5EC97582B9CB13DB3933705B32BA982AF5AF25FD78881EBB32771FC5922EFC66EA3"),
    ]
    for sec, pubx, aux, m, sig in bip340:
        assert private_to_xonly_pubkey(int(sec, 16)).hex().upper() == pubx
        assert schnorr_sign(bytes.fromhex(m), int(sec, 16), bytes.fromhex(aux)).hex().upper() == sig
        assert schnorr_verify(bytes.fromhex(m), bytes.fromhex(pubx), bytes.fromhex(sig))
    assert not schnorr_verify(bytes.fromhex(bip340[0][3]), bytes.fromhex(bip340[0][1]),
                              bytes.fromhex(bip340[1][4]))  # 交叉验签必须失败
    print("[OK] 7. Schnorr 签名/验签（BIP-340 向量 0-3）")

    # ==== 8. 消息签名 ====
    addr1 = p2pkh_address(private_to_public_key(d_test))
    sig_b64 = sign_message("Hello Bitcoin!", d_test)
    assert verify_message(addr1, "Hello Bitcoin!", sig_b64)
    assert not verify_message(addr1, "Hello Bitcoin?", sig_b64)
    print("[OK] 8. 比特币消息签名与验证")

    # ==== 9. BIP-143 sighash 官方向量（P2SH-P2WPKH 示例） ====
    tx143 = Transaction.parse(
        "0100000001db6b1b20aa0fd7b23880be2ecbd4a98130974cf4748fb66092ac4d3ceb1a5477"
        "0100000000feffffff02b8b4eb0b000000001976a914a457b684d7f0d539a46a45bbc043f35b59d0d96388ac"
        "0008af2f000000001976a914fd270b1ee6abcaea97fea7ad0402e8bd8ad6d77c88ac92040000")
    script_code143 = bytes.fromhex("76a91479091972186c449eb1ded22b78e40d009bdf008988ac")
    h143 = tx143.sighash_segwit_v0(0, script_code143, 10 * 10**8)
    assert h143.hex() == "64f3b0f4dd2bb3aa1ce8566d220cc74dda9df97d8490cc81d89d735c92e59fb6"
    d143 = int("eb696a065ef48a2192da5b28b694f87544b30fae8327c4510137a922f32c6dcf", 16)
    tx143.sign_p2sh_p2wpkh(0, d143, 10 * 10**8)
    wsig = der_decode_signature(tx143.witnesses[0][0][:-1])
    assert ecdsa_verify(h143, wsig, private_to_public_key(d143))
    print("[OK] 9. BIP-143 sighash 官方向量 + P2SH-P2WPKH 签名验签")

    # ==== 10. 完整交易：构造 -> 签名 -> 序列化 -> 解析 -> 验签 ====
    d_a, d_b = generate_private_key(), generate_private_key()
    tx = Transaction()
    i0 = tx.add_input("aa" * 32, 0)                       # 假装是 P2PKH UTXO
    i1 = tx.add_input("bb" * 32, 1, sequence=0xFFFFFFFE)  # 假装是 P2WPKH UTXO
    tx.add_output(99000, p2wpkh_address(private_to_public_key(d_b)))
    spk_a = address_to_script_pubkey(p2pkh_address(private_to_public_key(d_a)))
    spk_b = address_to_script_pubkey(p2wpkh_address(private_to_public_key(d_b)))
    tx.sign_p2pkh(i0, d_a, spk_a)
    tx.sign_p2wpkh(i1, d_b, 200000)
    # 验签：P2PKH 输入
    items = tx.inputs[i0].script_sig
    sig_len = items[0]
    sig_der = items[1:1 + sig_len]
    assert tx.inputs[i0].script_sig[0] == sig_len
    assert ecdsa_verify(tx.sighash_legacy(i0, spk_a), der_decode_signature(sig_der[:-1]),
                        private_to_public_key(d_a))
    # 验签：P2WPKH 输入
    w = tx.witnesses[i1]
    sc = b"\x76\xa9\x14" + hash160(private_to_public_key(d_b)) + b"\x88\xac"
    assert ecdsa_verify(tx.sighash_segwit_v0(i1, sc, 200000),
                        der_decode_signature(w[0][:-1]), w[1])
    # 序列化/解析 roundtrip
    tx2 = Transaction.parse(tx.serialize().hex())
    assert tx2.serialize() == tx.serialize() and tx2.txid() == tx.txid()
    print(f"[OK] 10. 完整交易构造/签名/序列化/解析 (txid={tx.txid()[:16]}...)")

    # ==== 11. P2TR key-path 花费签名 ====
    d_t = generate_private_key()
    tx_t = Transaction()
    tx_t.add_input("cc" * 32, 0)
    tx_t.add_output(50000, p2tr_address(pub_c))
    spk_t = address_to_script_pubkey(p2tr_address(private_to_public_key(d_t)))
    tx_t.sign_p2tr(0, d_t, [60000], [spk_t])
    qx = spk_t[2:]  # 输出公钥 x-only
    assert schnorr_verify(tx_t.sighash_taproot(0, [60000], [spk_t]), qx, tx_t.witnesses[0][0])
    print("[OK] 11. P2TR key-path 签名（BIP-341 sighash + Schnorr 验签）")

    # ==== 12. BIP-32 官方测试向量 1 ====
    master = HDNode.from_seed(bytes.fromhex("000102030405060708090a0b0c0d0e0f"))
    assert master.to_base58(True) == \
        "xprv9s21ZrQH143K3QTDL4LXw2F7HEK3wJUD2nW2nRk4stbPy6cq3jPPqjiChkVvvNKmPGJxWUtg6LnF5kejMRNNU3TGtRBeJgk33yuGBxrMPHi"
    assert master.to_base58(False) == \
        "xpub661MyMwAqRbcFtXgS5sYJABqqG9YLmC4Q1Rdap9gSE8NqtwybGhePY2gZ29ESFjqJoCu1Rupje8YtGqsefD265TMg7usUDFdp6W1EGMcet8"
    m0h = master.derive("m/0'")
    assert m0h.to_base58(True) == \
        "xprv9uHRZZhk6KAJC1avXpDAp4MDc3sQKNxDiPvvkX8Br5ngLNv1TxvUxt4cV1rGL5hj6KCesnDYUhd7oWgT11eZG7XnxHrnYeSvkzY7d2bhkJ7"
    assert m0h.to_base58(False) == \
        "xpub68Gmy5EdvgibQVfPdqkBBCHxA5htiqg55crXYuXoQRKfDBFA1WEjWgP6LHhwBZeNK1VTsfTFUHCdrfp1bgwQ9xv5ski8PX9rL2dZXvgGDnw"
    # xprv 导入导出 roundtrip；xpub 普通派生与私钥派生一致
    assert HDNode.from_base58(m0h.to_base58(True)).to_base58(True) == m0h.to_base58(True)
    assert master.derive("m/0'/1").public_key() == m0h.neutered().child(1).public_key()
    try:
        m0h.neutered().derive("m/0'")
        raise AssertionError("公钥节点不应能做强化派生")
    except ValueError:
        pass
    print("[OK] 12. BIP-32 HD 钱包（官方测试向量 1 + xpub 派生一致性）")

    # ==== 13. BIP-39 助记词官方向量 ====
    m0 = entropy_to_mnemonic(bytes(16))
    assert m0 == "abandon abandon abandon abandon abandon abandon " \
                 "abandon abandon abandon abandon abandon about"
    assert mnemonic_to_entropy(m0) == bytes(16)
    assert validate_mnemonic(m0) and not validate_mnemonic(m0.replace("about", "abandon"))
    seed = mnemonic_to_seed(m0, passphrase="TREZOR")
    assert seed.hex() == (
        "c55257c360c07c72029aebc1b53c05ed0362ada38ead3e3e9efa3708e53495531f"
        "09a6987599d18264c1e1c92f2cf141630c7a3c4ab7c81b2f001698e7463b04")
    assert entropy_to_mnemonic(bytes.fromhex("7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f")) == \
        "legal winner thank year wave sausage worth useful legal winner thank yellow"
    new_m = generate_mnemonic(256)
    assert len(new_m.split()) == 24 and validate_mnemonic(new_m)
    print("[OK] 13. BIP-39 助记词（官方向量 + 校验位检测）")

    # ==== 14. 端到端：助记词 -> HD 钱包 -> BIP-84 地址 ====
    wallet = HDNode.from_seed(seed)
    acct = wallet.derive("m/84'/0'/0'/0/0")  # BIP-84 第一个收款地址
    assert decode_address(acct.p2wpkh_address())["type"] == "p2wpkh"
    print(f"[OK] 14. 端到端演示: BIP-39 -> BIP-32 -> BIP-84 地址 {acct.p2wpkh_address()}")

    # ==== 15. Jacobian/固定基点快速标量乘与仿射参考实现等价 ====
    import random as _rnd
    rng = _rnd.Random(12345)
    for _ in range(50):
        k = rng.randrange(1, N)
        assert scalar_mult(k) == _scalar_mult_affine(k)
        q = _scalar_mult_affine(rng.randrange(1, N))
        assert scalar_mult(k, q) == _scalar_mult_affine(k, q)
    for k in (1, 2, N // 2, N - 1):
        assert scalar_mult(k) == _scalar_mult_affine(k)
    print("[OK] 15. Jacobian/固定基点表标量乘与参考实现等价（50 随机 + 边界）")

    print("\n全部测试通过 [OK]")

    # my usage
