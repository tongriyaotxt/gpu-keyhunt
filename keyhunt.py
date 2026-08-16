# -*- coding: utf-8 -*-
"""
keyhunt.py — 可长期运行的随机私钥余额碰撞器（教学演示）

两种模式：
    本地数据库模式（默认）：下载全量"有余额地址"清单（blockchair dump，约 1.8GB gz，
        每日更新）-> 解析为排序二进制库 -> 多进程全速生成密钥并本地二分查找匹配，
        零 API 消耗；本地命中后调 Esplora API 确认实时余额，>0 才写入 CSV。
    API 模式（--api）：不下载数据库，逐地址联网查余额（blockstream.info +
        mempool.space 双源轮询，约 4 req/s，吞吐受限）。

两种模式均支持断点续跑（keyhunt_state.json）、Ctrl+C 优雅退出、命中记录 CSV。

随机方式：
    csprng      secrets CSPRNG（安全基线，对应老式单密钥/WIF 钱包）
    weak_time   random.Random(秒级时间戳) —— Randstorm 式弱熵漏洞演示
    sha256_stir sha256(计数器‖PID‖纳秒时间‖主机名‖启动盐) —— DIY 熵源演示
    brainwallet 常见词拼口令，sha256(口令) 当私钥 —— 脑钱包低熵演示
    bip44/49/84/86  主流 HD 钱包标准路径派生（BIP39 助记词 12/24 词随机，索引 0-19）
    bip39_pass  BIP39 助记词 + 常见弱口令（25th word）

==============================================================================
重要说明：256 位私钥空间下随机命中他人有余额地址的概率约 10^-75 量级，
实际上永远不会命中。本脚本的价值在于演示密钥派生全链路、弱熵随机源的危害，
以及长期工程化（本地数据库、多进程、断点续跑），而不是真的"捡钱"。
若当真命中（理论上），CSV 中的私钥即可控制对应资金，请妥善保管。
==============================================================================

用法：
    python keyhunt.py                    # 数据库模式长期运行（首次自动下载/建库）
    python keyhunt.py --api              # API 模式（不下载数据库）
    python keyhunt.py --workers 6        # 指定工作进程数
    python keyhunt.py --refresh-days 7   # 数据库超过 7 天自动重新下载
    python keyhunt.py --limit 100        # 本会话跑 100 个密钥后停止（测试用）
    python keyhunt.py --selftest         # 离线自检
"""

import argparse
import bisect
import csv
import gzip
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import random
import secrets
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

from btc_key import (
    N, scalar_mult, point_to_public_key, hash160,
    base58check_encode, base58check_decode, base58_decode,
    encode_segwit_address, decode_segwit_address,
    p2pkh_address, p2sh_p2wpkh_address, p2wpkh_address, p2tr_address,
    private_key_to_wif, decode_address, taproot_tweak,
    generate_mnemonic, mnemonic_to_seed, HDNode,
)

def disable_console_quickedit():
    """关闭 Windows 控制台 QuickEdit（选择/标记）模式。

    QuickEdit 开启时，用户在窗口里点一下鼠标，所有 print 都会阻塞，
    整个进程冻结（主进程 0 CPU、GPU 空转、状态停更），按 Esc 才恢复。
    长期运行的统计窗口必须关掉它。非 Windows 或无控制台时静默跳过。
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        ENABLE_QUICK_EDIT_MODE = 0x0040
        ENABLE_EXTENDED_FLAGS = 0x0080  # 改 quickedit 位必须带此标志
        for std in (-10, -11):  # STD_INPUT_HANDLE, STD_OUTPUT_HANDLE
            h = kernel32.GetStdHandle(std)
            mode = ctypes.c_uint32()
            if h and kernel32.GetConsoleMode(h, ctypes.byref(mode)):
                kernel32.SetConsoleMode(
                    h, (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS)
    except Exception:
        pass


CSV_HEADER = ["timestamp", "method", "extra",
              "privkey_hex", "wif_compressed", "wif_uncompressed",
              "pubkey_compressed", "pubkey_uncompressed",
              "address", "address_type",
              "balance_sat", "balance_btc", "tx_count"]

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyhunt_data")
DUMP_URL = "http://addresses.loyce.club/blockchair_bitcoin_addresses_and_balance_LATEST.tsv.gz"
DUMP_GZ = os.path.join(DATA_DIR, "dump.tsv.gz")
DB20 = os.path.join(DATA_DIR, "funded20.bin")   # 20 字节键（P2PKH/P2SH/v0 witness）
DB32 = os.path.join(DATA_DIR, "funded32.bin")   # 32 字节键（P2TR/P2WSH）
DB_META = os.path.join(DATA_DIR, "db_meta.json")
STATE_FILE = "keyhunt_state.json"

# 脑钱包演示用常见词表（低熵！）
_BRAIN_WORDS = (
    "password bitcoin wallet money satoshi hodl moon love qwerty admin "
    "hello world secret dragon master monkey shadow superman princess "
    "starwars football sunshine iloveyou trustno1 freedom whatever "
    "letmein welcome charlie hunter banana orange cookie summer winter "
    "pizza coffee lucky golden silver diamond crypto lambo blockchain "
    "satoshi nakamoto genesis halving lightning whale diamond hands"
).split()

# 常见弱口令（BIP39 passphrase / 25th word 演示）
_COMMON_PASSPHRASES = (
    "password", "123456", "12345678", "bitcoin", "hodl", "satoshi",
    "qwerty", "letmein", "iloveyou", "admin", "welcome", "abc123",
)


# ----------------------------------------------------------------------
# 随机私钥源：统一返回 (私钥int, 方法名, extra信息)
# ----------------------------------------------------------------------
class KeyGenerators:
    def __init__(self):
        self._counter = 0
        self._salt = secrets.token_bytes(16)  # 启动时固定随机盐
        self._hostname = socket.gethostname()
        self._pid = os.getpid()

    def csprng(self):
        """安全基线：密码学安全随机数。"""
        return secrets.randbelow(N - 1) + 1, "csprng", ""

    def weak_time(self):
        """弱随机演示：以秒级时间戳播种（256 位私钥实际只有 ~31 位熵，可暴力枚举）。"""
        seed = int(time.time())
        d = random.Random(seed).randrange(N - 1) + 1
        return d, "weak_time", f"seed={seed}"

    def sha256_stir(self):
        """DIY 熵演示：sha256(计数器‖PID‖纳秒时间‖主机名‖启动盐)。"""
        self._counter += 1
        raw = f"{self._counter}|{self._pid}|{time.time_ns()}|{self._hostname}".encode() + self._salt
        return int.from_bytes(hashlib.sha256(raw).digest(), "big") % (N - 1) + 1, \
            "sha256_stir", f"counter={self._counter}"

    def brainwallet(self):
        """脑钱包演示：常见词拼低熵口令，sha256(口令) 当私钥。"""
        rng = random.Random(time.time_ns())
        phrase = " ".join(rng.choice(_BRAIN_WORDS) for _ in range(rng.choice((2, 3))))
        d = int.from_bytes(hashlib.sha256(phrase.encode()).digest(), "big") % (N - 1) + 1
        return d, "brainwallet", f"passphrase={phrase}"

    # ---- 主流 HD 钱包标准（BIP39 + BIP32 派生路径） ----
    def _hd(self, purpose: int, passphrase: str = ""):
        """BIP39 助记词（12/24 词随机）-> m/purpose'/0'/0'/0/i（i 为 gap-limit 内随机索引）。"""
        m = generate_mnemonic(secrets.choice((128, 256)))
        idx = secrets.randbelow(20)  # 钱包默认扫描前 20 个收款地址
        path = f"m/{purpose}'/0'/0'/0/{idx}"
        node = HDNode.from_seed(mnemonic_to_seed(m, passphrase)).derive(path)
        extra = f"mnemonic={m} path={path}" + (f" passphrase={passphrase}" if passphrase else "")
        return node.private_key, extra

    def bip44(self):
        d, extra = self._hd(44)
        return d, "bip44", extra

    def bip49(self):
        d, extra = self._hd(49)
        return d, "bip49", extra

    def bip84(self):
        d, extra = self._hd(84)
        return d, "bip84", extra

    def bip86(self):
        d, extra = self._hd(86)
        return d, "bip86", extra

    def bip39_pass(self):
        """BIP39 + 常见弱口令（25th word）：口令彻底改变钱包，弱口令=公开。"""
        passphrase = secrets.choice(_COMMON_PASSPHRASES)
        d, extra = self._hd(secrets.choice((44, 49, 84, 86)), passphrase)
        return d, "bip39_pass", extra


ALL_METHODS = ("csprng", "weak_time", "sha256_stir", "brainwallet",
               "bip44", "bip49", "bip84", "bip86", "bip39_pass")


# ----------------------------------------------------------------------
# 密钥 -> 5 种地址的数据库键（每密钥仅 2 次标量乘）
# 键规则：P2PKH/P2SH/v0 witness -> 20 字节；P2TR -> 32 字节
# ----------------------------------------------------------------------
def derive_address_keys(d: int):
    """返回 (压缩公钥hex, 未压缩公钥hex, [(地址类型, 键bytes), ...] x5)。"""
    point = scalar_mult(d)
    pub_c = point_to_public_key(point, compressed=True)
    pub_u = point_to_public_key(point, compressed=False)
    h_c = hash160(pub_c)
    h_u = hash160(pub_u)
    p2tr_x = taproot_tweak(pub_c[1:])[0][0].to_bytes(32, "big")  # x-only 内部密钥 tweak
    keys = [
        ("p2pkh_uncompressed", h_u),
        ("p2pkh_compressed", h_c),
        ("p2sh_p2wpkh", hash160(b"\x00\x14" + h_c)),
        ("p2wpkh", h_c),
        ("p2tr", p2tr_x),
    ]
    return pub_c.hex(), pub_u.hex(), keys


def point_to_xonly(pub_c: bytes) -> bytes:
    return pub_c[1:]


def address_from_key(addr_type: str, key: bytes) -> str:
    """数据库键 -> 地址字符串（命中时调用）。"""
    if addr_type == "p2pkh_uncompressed" or addr_type == "p2pkh_compressed":
        return base58check_encode(b"\x00" + key)
    if addr_type == "p2sh_p2wpkh":
        return base58check_encode(b"\x05" + key)
    if addr_type == "p2wpkh":
        return encode_segwit_address("bc", 0, key)
    if addr_type == "p2tr":
        return encode_segwit_address("bc", 1, key)
    raise ValueError(addr_type)


# ----------------------------------------------------------------------
# 全量"有余额地址"本地数据库
# ----------------------------------------------------------------------
_B58_REV = {c: i for i, c in enumerate("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz")}
_BECH32_REV = bytes.maketrans(b"qpzry9x8gf2tvdw0s3jn54khce6mua7l", bytes(range(32)))


def _parse_base58_key(s: str):
    """1.../3... 地址 -> (20, hash160)。仅抽样校验 checksum，信任 dump 完整性。"""
    num = 0
    for ch in s:
        num = num * 58 + _B58_REV[ch]
    raw = num.to_bytes((num.bit_length() + 7) // 8, "big")
    raw = b"\x00" * (len(s) - len(s.lstrip("1"))) + raw
    if len(raw) != 25 or raw[0] not in (0x00, 0x05):
        raise ValueError("非主网 base58 地址")
    return 20, raw[1:21]


def _parse_bech32_key(s: str):
    """bc1... 地址 -> (20|32, witness program)。跳过 polymod 校验（建库速度）。"""
    raw = s.encode().translate(_BECH32_REV)  # 非字符集字节会映射到错误值，靠分隔符兜底
    pos = s.rfind("1")
    if pos < 1 or not s.startswith("bc1"):
        raise ValueError("非主网 bech32 地址")
    vals = []
    for b in s[pos + 1:-6].encode().translate(_BECH32_REV):
        if b > 31:
            raise ValueError("bech32 非法字符")
        vals.append(b)
    witver = vals[0]
    # convertbits 5 -> 8（不补零）
    acc = 0
    bits = 0
    prog = bytearray()
    for v in vals[1:]:
        acc = (acc << 5) | v
        bits += 5
        while bits >= 8:
            bits -= 8
            prog.append((acc >> bits) & 0xFF)
    if witver == 0 and len(prog) == 20:
        return 20, bytes(prog)
    if witver == 1 and len(prog) == 32:
        return 32, bytes(prog)
    raise ValueError("不支持的 witness 版本/长度")


def parse_dump_line(line: str):
    """dump 行 'address\\tbalance' -> (width, key)。无法识别返回 None。"""
    addr = line.split("\t", 1)[0].strip()
    try:
        if addr[:1] in ("1", "3"):
            return _parse_base58_key(addr)
        if addr.startswith("bc1"):
            return _parse_bech32_key(addr.lower())
    except (ValueError, KeyError):
        return None
    return None


class _KeyView:
    """mmap 上的定宽键视图，供 bisect 二分查找。"""

    def __init__(self, mm: mmap.mmap, width: int):
        self.mm = mm
        self.width = width

    def __len__(self):
        return self.mm.size() // self.width

    def __getitem__(self, i):
        off = i * self.width
        return self.mm[off:off + self.width]


class FundedDB:
    """排序二进制键库：funded20.bin / funded32.bin + db_meta.json。"""

    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = data_dir
        self.db20 = os.path.join(data_dir, "funded20.bin")
        self.db32 = os.path.join(data_dir, "funded32.bin")
        self.meta_path = os.path.join(data_dir, "db_meta.json")
        self._files = []
        self._views = {}

    # ---- 状态 ----
    def exists(self) -> bool:
        return (os.path.exists(self.db20) and os.path.exists(self.db32)
                and os.path.exists(self.meta_path))

    def meta(self) -> dict:
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def age_days(self) -> float:
        built = self.meta().get("built_ts")
        return (time.time() - built) / 86400 if built else float("inf")

    def needs_refresh(self, days: float) -> bool:
        return not self.exists() or self.age_days() > days

    # ---- 打开（父子进程各自 mmap，操作系统共享物理页） ----
    def open(self):
        self.close()
        for width, path in ((20, self.db20), (32, self.db32)):
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._files.append((f, mm))
            self._views[width] = _KeyView(mm, width)

    def close(self):
        for f, mm in getattr(self, "_files", []):
            try:
                mm.close()
                f.close()
            except Exception:
                pass
        self._files = []
        self._views = {}

    def __contains__(self, key: bytes) -> bool:
        view = self._views.get(len(key))
        if view is None:
            return False
        i = bisect.bisect_left(view, key)
        return i < len(view) and view[i] == key

    def counts(self):
        return {w: len(v) for w, v in self._views.items()}

    # ---- 构建（一次性，约几十分钟，带进度显示） ----
    def build(self, gz_path: str, max_lines: int = 0):
        """流式解析 dump.gz -> 按首字节分桶 -> 桶内排序 -> 顺序写盘。内存约 1.5GB。"""
        os.makedirs(self.data_dir, exist_ok=True)
        buckets = {20: [bytearray() for _ in range(256)],
                   32: [bytearray() for _ in range(256)]}
        total = 0
        skipped = 0
        t0 = time.time()
        print("[OK] 开始解析地址库（约几千万行，可能需要 30-90 分钟，仅一次性）...")
        with gzip.open(gz_path, "rt", encoding="ascii", errors="replace") as f:
            for line in f:
                total += 1
                if max_lines and total > max_lines:
                    break
                item = parse_dump_line(line)
                if item is None:
                    skipped += 1
                else:
                    width, key = item
                    buckets[width][key[0]] += key
                if total % 2_000_000 == 0:
                    rate = total / (time.time() - t0)
                    print(f"      已解析 {total / 1e6:.0f}M 行 | {rate / 1e3:.0f}k 行/s | 跳过 {skipped}")
        counts = {}
        for width in (20, 32):
            out_path = self.db20 if width == 20 else self.db32
            n = 0
            with open(out_path, "wb") as out:
                for first in range(256):
                    blob = buckets[width][first]
                    if not blob:
                        continue
                    items = [bytes(blob[i:i + width]) for i in range(0, len(blob), width)]
                    items.sort()
                    out.write(b"".join(items))
                    n += len(items)
            counts[width] = n
            print(f"[OK] {width}B 键写入 {n:,} 条 -> {out_path}")
        meta = {"built_ts": time.time(),
                "built": datetime.now().isoformat(timespec="seconds"),
                "source": DUMP_URL, "lines": total, "skipped": skipped,
                "count20": counts[20], "count32": counts[32]}
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[OK] 地址库构建完成: {counts[20] + counts[32]:,} 条 | "
              f"耗时 {(time.time() - t0) / 60:.1f} 分钟 | 跳过 {skipped}")
        return meta


def download_dump(url: str = DUMP_URL, dest: str = DUMP_GZ):
    """断点续传下载地址库 gz（断线自动重连续传，最多 20 次）。返回最终文件路径。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    done = os.path.getsize(part) if os.path.exists(part) else 0
    total = 0
    t0 = time.time()
    for attempt in range(20):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "keyhunt-edu/1.0"})
            if done:
                req.add_header("Range", f"bytes={done}-")
            with urllib.request.urlopen(req, timeout=60) as resp:
                if done and resp.status != 206:  # 服务器不支持续传，重下
                    done = 0
                total = done + int(resp.headers.get("Content-Length") or 0)
                if attempt == 0:
                    print(f"[OK] 下载地址库: {url}")
                    print(f"     总大小 {total / 1e9:.2f} GB，已完成 {done / 1e9:.2f} GB")
                mode = "ab" if done else "wb"
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - t0 >= 10:
                            t0 = time.time()
                            print(f"     {done / 1e9:.2f} / {total / 1e9:.2f} GB"
                                  f" ({done * 100 // max(total, 1)}%)")
            break  # 下载完成
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"[WARN] 下载中断（{type(e).__name__}: {e}），10 秒后从 {done / 1e9:.2f} GB 续传"
                  f"（第 {attempt + 1}/20 次）")
            time.sleep(10)
    else:
        raise RuntimeError("下载失败次数过多")
    os.replace(part, dest)
    print(f"[OK] 下载完成 -> {dest}（{done / 1e9:.2f} GB）")
    return dest


def ensure_database(refresh_days: float, max_lines: int = 0) -> FundedDB:
    """确保本地库存在且新鲜，必要时下载并构建。"""
    db = FundedDB()
    if db.needs_refresh(refresh_days):
        if db.exists():
            print(f"[OK] 地址库已超过 {refresh_days} 天（{db.age_days():.1f} 天），重新下载...")
        gz = download_dump()
        db.build(gz, max_lines=max_lines)
    db.open()
    c = db.counts()
    print(f"[OK] 地址库就绪: {c.get(20, 0) + c.get(32, 0):,} 条有余额地址"
          f"（库龄 {db.age_days():.1f} 天）")
    return db


# ----------------------------------------------------------------------
# Esplora 双源余额查询（限流 + 故障切换）
# ----------------------------------------------------------------------
class BalanceChecker:
    BASES = ("https://blockstream.info/api", "https://mempool.space/api")

    def __init__(self, min_interval: float = 0.5):
        self.min_interval = min_interval          # 每个 host 的最小请求间隔
        self._last = {b: 0.0 for b in self.BASES}
        self._next = 0                            # 轮询游标
        self.query_count = 0
        self.error_count = 0

    def _throttle(self, base: str):
        wait = self.min_interval - (time.time() - self._last[base])
        if wait > 0:
            time.sleep(wait)
        self._last[base] = time.time()

    def _get_json(self, base: str, addr: str):
        self._throttle(base)
        req = urllib.request.Request(
            f"{base}/address/{addr}",
            headers={"User-Agent": "keyhunt-edu/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode())

    def query(self, addr: str):
        """返回 dict(balance_sat, tx_count)。所有源失败则抛异常。"""
        last_err = None
        for attempt in range(4):
            base = self.BASES[self._next % len(self.BASES)]
            self._next += 1
            try:
                data = self._get_json(base, addr)
                self.query_count += 1
                chain, mempool = data["chain_stats"], data["mempool_stats"]
                balance = (chain["funded_txo_sum"] - chain["spent_txo_sum"]
                           + mempool["funded_txo_sum"] - mempool["spent_txo_sum"])
                return {"balance_sat": balance,
                        "tx_count": chain["tx_count"] + mempool["tx_count"]}
            except (urllib.error.URLError, urllib.error.HTTPError,
                    TimeoutError, json.JSONDecodeError, KeyError, OSError) as e:
                last_err = e
                self.error_count += 1
                time.sleep(min(2 ** attempt, 8))  # 指数退避后换源重试
        raise RuntimeError(f"所有余额源均失败: {last_err}")


# ----------------------------------------------------------------------
# 命中记录（CSV 追加）
# ----------------------------------------------------------------------
class HitRecorder:
    def __init__(self, path: str):
        self.path = path
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEADER)

    def record(self, row: dict):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row[k] for k in CSV_HEADER])


def make_hit_row(hit: dict, info: dict) -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "method": hit["method"], "extra": hit["extra"],
        "privkey_hex": hit["privkey_hex"],
        "wif_compressed": hit["wif_compressed"],
        "wif_uncompressed": hit["wif_uncompressed"],
        "pubkey_compressed": hit["pubkey_compressed"],
        "pubkey_uncompressed": hit["pubkey_uncompressed"],
        "address": hit["address"], "address_type": hit["address_type"],
        "balance_sat": info["balance_sat"],
        "balance_btc": f"{info['balance_sat'] / 1e8:.8f}",
        "tx_count": info["tx_count"],
    }


# ----------------------------------------------------------------------
# 断点续跑状态
# ----------------------------------------------------------------------
def load_state(path: str = STATE_FILE) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                state = json.load(f)
            # _saved_keys/_hits_done 是单次会话的游标；不丢弃的话，重启后
            # 首次保存会把上一会话的量从累计值里减掉（total_keys 被清零级回退）
            state.pop("_saved_keys", None)
            state.pop("_hits_done", None)
            return state
        except (json.JSONDecodeError, OSError):
            pass
    return {"total_keys": 0, "per_method": {}, "hits": 0, "seconds": 0.0}


def save_state(state: dict, path: str = STATE_FILE):
    state["updated"] = datetime.now().isoformat(timespec="seconds")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ----------------------------------------------------------------------
# 数据库模式：多进程 worker
# ----------------------------------------------------------------------
def worker_main(worker_id: int, methods, db_dir: str, queue, stop_event):
    """子进程：生成密钥 -> 派生 5 地址键 -> 本地二分匹配 -> 命中上报。"""
    db = FundedDB(db_dir)
    db.open()
    gens = KeyGenerators()
    gen_fns = {m: getattr(gens, m) for m in methods}
    keys_since = 0
    per_method = {m: 0 for m in methods}
    last_report = time.time()
    while not stop_event.is_set():
        method = secrets.choice(methods)
        d, method, extra = gen_fns[method]()
        pub_c, pub_u, keys = derive_address_keys(d)
        for addr_type, key in keys:
            if key in db:
                queue.put(("hit", {
                    "method": method, "extra": extra,
                    "privkey_hex": f"{d:064x}",
                    "wif_compressed": private_key_to_wif(d, True),
                    "wif_uncompressed": private_key_to_wif(d, False),
                    "pubkey_compressed": pub_c, "pubkey_uncompressed": pub_u,
                    "address": address_from_key(addr_type, key),
                    "address_type": addr_type,
                }))
        keys_since += 1
        per_method[method] += 1
        now = time.time()
        if keys_since >= 100 or now - last_report >= 5:
            try:
                queue.put_nowait(("progress", keys_since, per_method))
            except Exception:
                pass
            keys_since = 0
            per_method = {m: 0 for m in methods}
            last_report = now
    if keys_since:
        try:
            queue.put_nowait(("progress", keys_since, per_method))
        except Exception:
            pass


def run_db_mode(args, methods):
    db = ensure_database(args.refresh_days, max_lines=args.max_lines)
    db.close()  # 父进程不需要常驻 mmap（命中确认走 API），worker 各自打开
    state = load_state(args.state)
    recorder = HitRecorder(args.out)
    checker = BalanceChecker(min_interval=0.2)  # 仅命中确认用，量极小

    queue = mp.Queue(maxsize=10000)
    stop_event = mp.Event()
    n_workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    workers = []
    for wid in range(n_workers):
        p = mp.Process(target=worker_main,
                       args=(wid, methods, DATA_DIR, queue, stop_event), daemon=True)
        p.start()
        workers.append(p)

    print(f"[OK] 数据库模式启动 | worker {n_workers} 个 | 方法: {methods}")
    print(f"[OK] 历史累计密钥 {state['total_keys']:,} 个 | 命中 {state['hits']} 次")
    print("[OK] 提示: 随机命中概率约 10^-75，本实验用于教学演示。Ctrl+C 停止。")

    session_keys = 0
    session_hits = 0
    stale_hits = 0
    t_start = time.time()
    last_report = time.time()
    seconds_mark = t_start

    def drain(max_msgs=1000):
        """批量收取进度/命中消息。必须有上限，否则高吞吐时队列永不空闲，
        父进程会一直阻塞在这里，limit 与统计永远得不到执行。"""
        nonlocal session_keys
        got_hit = None
        for _ in range(max_msgs):
            try:
                msg = queue.get(timeout=0.05)
            except Exception:
                break
            if msg[0] == "progress":
                session_keys += msg[1]
                for m, c in msg[2].items():
                    state["per_method"][m] = state["per_method"].get(m, 0) + c
            elif msg[0] == "hit" and got_hit is None:
                got_hit = msg[1]  # 多余命中留在队列下轮处理
        return got_hit

    try:
        while True:
            if args.limit and session_keys >= args.limit:
                break
            hit = drain()
            if hit:
                # 本地库命中 -> API 确认实时余额（库可能有几天滞后）
                try:
                    info = checker.query(hit["address"])
                except RuntimeError as e:
                    print(f"[WARN] 命中确认查询失败: {e}，稍后重试")
                    time.sleep(30)
                    continue
                if info["balance_sat"] > 0:
                    session_hits += 1
                    state["hits"] += 1
                    recorder.record(make_hit_row(hit, info))
                    print(f"[HIT] 余额 {info['balance_sat'] / 1e8:.8f} BTC @ {hit['address']}"
                          f" ({hit['address_type']}) | method={hit['method']} | 已写入 {args.out}")
                else:
                    stale_hits += 1
                    print(f"[OK] 库命中但实时余额为 0（dump 后已花光）: {hit['address']}，不记录")

            now = time.time()
            if now - last_report >= args.report_interval:
                last_report = now
                state["total_keys"] += session_keys - state.pop("_saved_keys", 0)
                state["_saved_keys"] = session_keys
                state["seconds"] += now - seconds_mark
                seconds_mark = now
                save_state(state, args.state)
                el = now - t_start
                rate = session_keys / el if el else 0
                print(f"[STATS] 本会话 {session_keys:,} 密钥 ({rate:.1f}/s, "
                      f"{rate * 5:,.0f} 地址/s) | 累计 {state['total_keys']:,}"
                      f" | 库命中 {session_hits + stale_hits} (有效 {session_hits})"
                      f" | 运行 {el / 3600:.2f} 小时", flush=True)
    except KeyboardInterrupt:
        print("\n[OK] 收到 Ctrl+C，正在停止 worker...")
    finally:
        stop_event.set()
        for p in workers:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        drain()  # 收尸前最后收集一次进度
        state["total_keys"] += session_keys - state.pop("_saved_keys", 0)
        state["seconds"] += time.time() - seconds_mark
        save_state(state, args.state)

    el = time.time() - t_start
    print(f"[OK] 汇总: 本会话 {session_keys:,} 密钥 ({session_keys / max(el, 1):.1f}/s)"
          f" | 历史累计 {state['total_keys']:,} | 有效命中 {state['hits']} 次（见 {args.out}）")


# ----------------------------------------------------------------------
# API 模式：单进程逐地址联网查询（兼容无数据库场景）
# ----------------------------------------------------------------------
def run_api_mode(args, methods):
    state = load_state(args.state)
    recorder = HitRecorder(args.out)
    gens = KeyGenerators()
    checker = BalanceChecker(args.interval)

    session_keys = 0
    t_start = time.time()
    last_report = t_start
    seconds_mark = t_start
    print(f"[OK] API 模式启动 | 方法: {methods} | 输出: {args.out}")
    print(f"[OK] 历史累计密钥 {state['total_keys']:,} 个 | 命中 {state['hits']} 次")
    print("[OK] 提示: 随机命中概率约 10^-75，本实验用于教学演示。Ctrl+C 停止。")

    try:
        while True:
            if args.limit and session_keys >= args.limit:
                break
            method = secrets.choice(methods)
            d, method, extra = getattr(gens, method)()
            pub_c, pub_u, keys = derive_address_keys(d)
            for addr_type, key in keys:
                addr = address_from_key(addr_type, key)
                while True:
                    try:
                        info = checker.query(addr)
                        break
                    except RuntimeError as e:
                        print(f"[WARN] {e}，30 秒后重试...")
                        time.sleep(30)
                if info["balance_sat"] > 0:
                    state["hits"] += 1
                    hit = {"method": method, "extra": extra,
                           "privkey_hex": f"{d:064x}",
                           "wif_compressed": private_key_to_wif(d, True),
                           "wif_uncompressed": private_key_to_wif(d, False),
                           "pubkey_compressed": pub_c, "pubkey_uncompressed": pub_u,
                           "address": addr, "address_type": addr_type}
                    recorder.record(make_hit_row(hit, info))
                    print(f"[HIT] 余额 {info['balance_sat'] / 1e8:.8f} BTC @ {addr}"
                          f" ({addr_type}) | method={method} | 已写入 {args.out}")
            session_keys += 1
            state["per_method"][method] = state["per_method"].get(method, 0) + 1

            now = time.time()
            if now - last_report >= args.report_interval:
                last_report = now
                state["total_keys"] += session_keys - state.pop("_saved_keys", 0)
                state["_saved_keys"] = session_keys
                state["seconds"] += now - seconds_mark
                seconds_mark = now
                save_state(state, args.state)
                el = now - t_start
                print(f"[STATS] 本会话 {session_keys:,} 密钥 ({session_keys / el:.2f}/s)"
                      f" | 查询 {checker.query_count} 次(错误 {checker.error_count})"
                      f" | 累计 {state['total_keys']:,} | 命中 {state['hits']}", flush=True)
    except KeyboardInterrupt:
        print("\n[OK] 收到 Ctrl+C，正在退出...")
    finally:
        state["total_keys"] += session_keys - state.pop("_saved_keys", 0)
        state["seconds"] += time.time() - seconds_mark
        save_state(state, args.state)

    el = time.time() - t_start
    print(f"[OK] 汇总: 本会话 {session_keys:,} 密钥 | 查询 {checker.query_count} 次"
          f" | 历史累计 {state['total_keys']:,} | 命中 {state['hits']} 次（见 {args.out}）")


# ----------------------------------------------------------------------
# 离线自检
# ----------------------------------------------------------------------
def selftest():
    import tempfile

    # 1. 私钥 1 -> 5 种地址键 -> 地址字符串（前 3 个为外部已知向量）
    pub_c, pub_u, keys = derive_address_keys(1)
    got = {t: (k, address_from_key(t, k)) for t, k in keys}
    assert got["p2pkh_uncompressed"][1] == "1EHNa6Q4Jz2uvNExL497mE43ikXhwF6kZm"
    assert got["p2pkh_compressed"][1] == "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH"
    assert got["p2wpkh"][1] == "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"
    assert got["p2sh_p2wpkh"][1].startswith("3")
    assert got["p2tr"][1].startswith("bc1p")
    assert len({a for _, a in got.values()}) == 5
    print("[OK] 自检 1: 私钥 1 -> 5 种地址键/地址正确")

    # 2. dump 行解析（已知地址 -> 与完整校验解码交叉核对）
    samples = [
        ("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa\t5000000000", 20),
        ("3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy\t12345", 20),
        ("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4\t100", 20),
        ("bc1p2wsldez5mud2yam29q22wgfh9439spgduvct83k3pm50fcxa5dps59h4z5\t1", 32),
    ]
    for line, width in samples:
        addr = line.split("\t")[0]
        parsed = parse_dump_line(line)
        assert parsed and parsed[0] == width, f"解析失败: {addr}"
        # 与 btc_key 的完整校验解码结果比对
        if addr[0] in "13":
            assert parsed[1] == base58check_decode(addr)[1:], f"base58 键不一致: {addr}"
        else:
            assert parsed[1] == decode_segwit_address(addr)[2], f"bech32 键不一致: {addr}"
    assert parse_dump_line("not_an_address\t1") is None
    assert parse_dump_line("1BoatSLRHtKNngkdXEeobR76b53LETtpyT\tbad") is not None  # 余额列不解析
    print("[OK] 自检 2: dump 行解析（base58/bech32 快速解码与完整解码一致）")

    # 3. FundedDB 二分查找（合成库）
    tmpdir = tempfile.mkdtemp(prefix="keyhunt_test_")
    db = FundedDB(tmpdir)
    keys20 = sorted(bytes([i]) + hashlib.sha256(bytes([i, 1])).digest()[:19] for i in range(50))
    keys32 = sorted(bytes([i]) + hashlib.sha256(bytes([i, 2])).digest()[:31] for i in range(10))
    with open(db.db20, "wb") as f:
        f.write(b"".join(keys20))
    with open(db.db32, "wb") as f:
        f.write(b"".join(keys32))
    db.open()
    for k in keys20 + keys32:
        assert k in db
    for i in range(100):
        assert secrets.token_bytes(20) not in db
        assert secrets.token_bytes(32) not in db
    assert secrets.token_bytes(21) not in db  # 未知宽度
    db.close()
    print("[OK] 自检 3: FundedDB mmap 二分查找（50x20B + 10x32B，命中/未命中均正确）")

    # 4. 每种随机源各生成若干私钥，全部合法且能派生地址键
    gens = KeyGenerators()
    for name in ALL_METHODS:
        for _ in range(2):
            d, method, extra = getattr(gens, name)()
            assert 1 <= d < N and method == name
            derive_address_keys(d)
        print(f"[OK] 自检 4: 随机源 {name:12s} 正常 (示例 extra: {extra[:56]})")

    # 5. 主流 HD 标准官方向量（助记词 abandon...about，无口令）
    m_test = "abandon abandon abandon abandon abandon abandon " \
             "abandon abandon abandon abandon abandon about"
    seed_test = mnemonic_to_seed(m_test)
    vectors = [
        (44, "m/44'/0'/0'/0/0", "p2pkh_compressed", "1LqBGSKuX5yYUonjxT5qGfpUsXKYYWeabA"),
        (49, "m/49'/0'/0'/0/0", "p2sh_p2wpkh", "37VucYSaXLCAsxYyAPfbSi9eh4iEcbShgf"),
        (84, "m/84'/0'/0'/0/0", "p2wpkh", "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu"),
        (86, "m/86'/0'/0'/0/0", "p2tr", "bc1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr"),
    ]
    for purpose, path, addr_type, expected in vectors:
        d = HDNode.from_seed(seed_test).derive(path).private_key
        _, _, va = derive_address_keys(d)
        assert address_from_key(addr_type, dict(va)[addr_type]) == expected, f"BIP{purpose} 向量失败"
    print("[OK] 自检 5: BIP-44/49/84/86 官方向量全部通过")

    # 6. 状态保存/加载 + CSV 格式
    st = {"total_keys": 123, "per_method": {"csprng": 100}, "hits": 0, "seconds": 1.0}
    sp = os.path.join(tmpdir, "state.json")
    save_state(st, sp)
    assert load_state(sp)["total_keys"] == 123
    cp = os.path.join(tmpdir, "hits.csv")
    rec = HitRecorder(cp)
    rec.record({k: "x" for k in CSV_HEADER})
    with open(cp, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == CSV_HEADER and len(rows) == 2 and len(rows[1]) == len(CSV_HEADER)
    print("[OK] 自检 6: 断点续跑状态与 CSV 格式正确")

    print("\n自检全部通过 [OK]")


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
def main():
    disable_console_quickedit()
    ap = argparse.ArgumentParser(description="可长期运行的随机私钥余额碰撞器（教学演示）")
    ap.add_argument("--api", action="store_true",
                    help="API 模式：不下载数据库，逐地址联网查余额")
    ap.add_argument("--methods", default=",".join(ALL_METHODS),
                    help=f"逗号分隔的随机方式，可选: {','.join(ALL_METHODS)}")
    ap.add_argument("--workers", type=int, default=0,
                    help="数据库模式工作进程数（默认 CPU 核数-1）")
    ap.add_argument("--refresh-days", type=float, default=7,
                    help="地址库超过 N 天自动重新下载（默认 7）")
    ap.add_argument("--interval", type=float, default=0.5,
                    help="API 模式每源最小请求间隔秒数（默认 0.5）")
    ap.add_argument("--limit", type=int, default=0,
                    help="本会话生成 N 个密钥后停止（默认 0=无限）")
    ap.add_argument("--report-interval", type=float, default=60,
                    help="统计打印间隔秒数（默认 60，实时观察可用 10）")
    ap.add_argument("--max-lines", type=int, default=0,
                    help="建库时最多解析 N 行（默认 0=全部，调试用）")
    ap.add_argument("--out", default="keyhunt_hits.csv", help="命中记录 CSV 文件")
    ap.add_argument("--state", default=STATE_FILE, help="断点续跑状态文件")
    ap.add_argument("--selftest", action="store_true", help="离线自检（不联网）")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = set(methods) - set(ALL_METHODS)
    if bad:
        ap.error(f"未知随机方式: {bad}，可选: {ALL_METHODS}")

    if args.api:
        run_api_mode(args, methods)
    else:
        run_db_mode(args, methods)


if __name__ == "__main__":
    main()
