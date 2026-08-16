# -*- coding: utf-8 -*-
"""
key_spaces.py — 史上所有私钥生成方式的密钥空间提供者（供 GPU/CPU 碰撞器采样）

涵盖历史上真实出现过的私钥生成方法（多为已被掏空过的弱熵空间）：

    uniform     全 256 位空间均匀随机（安全基线）
    small_int   小整数顺序扫描 d=1,2,3,...（史上最著名，早已被扫空，教学演示）
    puzzle      比特币谜题交易区间 [2^(i-1), 2^i) 内随机（2015 年谜题，未解区间
                是真实合法赏金目标，如 #67 #71... 每个几 BTC）
    time_mt     "Milk Sad" 漏洞（2023，Libbitcoin bx/Trust Wallet 等）：
                MT19937 以 32 位时间戳播种 → getrandbits(256)。秒级时间戳空间
                仅 ~2e9，可完全枚举
    time_sha    Randstorm 式（2011-2016 浏览器钱包弱熵）：sha256(毫秒时间戳串)
    brainwallet 脑钱包（2013-2015 大规模被盗）：sha256(字典词 × 变异模板)，
                字典来自 wordlists/*.txt（回退内置 50 词），确定性顺序枚举
    php_mt      PHP mt_rand 弱熵（2009-2016 支付处理器/站点）：MT19937 以
                时间戳播种，取 8 个 31 位输出拼 248 位（PHP 输出路径与
                Python 不同，常见扫描器覆盖不到）
    pattern     模式密钥：0x0101...、0xdeadbeef 重复、连续数字串、生日等人类手工密钥
    file        从文件读取候选私钥（hex，每行一个）——自定义字典

确定性空间（small_int/time_mt/time_sha/brainwallet/php_mt/pattern）支持
游标持久化：get_cursor()/set_cursor()，重启续扫不重扫。

设计（本项目的原创组合策略）：
    WeightedMixer 按权重把多个空间混入同一批采样，一次 GPU launch 覆盖所有空间。
    注意：HD 钱包（BIP39→BIP44/49/84/86）对碰撞概率无贡献——其密钥本身就是
    均匀随机，已被 uniform 空间覆盖，故不在此处重复（CPU 版 keyhunt.py 保留
    用于教学演示）。

每个提供者的 next_bases(n) 返回 shape=(n, 4) 的 uint64 数组（256 位密钥的
4 个小端 64 位 limb）和每个样本的来源标注（用于命中时回溯）。
"""

import hashlib
import os
import random
import secrets

import numpy as np

from btc_key import N

_MASK64 = (1 << 64) - 1


def keys_to_limbs(keys) -> np.ndarray:
    """int 列表 -> (n, 4) uint64 小端 limb 数组。"""
    arr = np.empty((len(keys), 4), dtype=np.uint64)
    for i, k in enumerate(keys):
        arr[i, 0] = k & _MASK64
        arr[i, 1] = (k >> 64) & _MASK64
        arr[i, 2] = (k >> 128) & _MASK64
        arr[i, 3] = (k >> 192) & _MASK64
    return arr


class Space:
    """密钥空间基类。next_keys(n) -> (keys:int列表, tags:str列表)。"""
    name = "base"

    def next_keys(self, n: int):
        raise NotImplementedError

    def next_bases(self, n: int):
        keys, tags = self.next_keys(n)
        return keys_to_limbs(keys), tags

    # ---- 游标（确定性空间续扫用；随机空间返回 None） ----
    def get_cursor(self):
        return None

    def set_cursor(self, c):
        pass

    def rewind(self, n: int):
        """回退 n 个已生成但未消费的密钥（顺序枚举空间用）。

        用于"已预取但 GPU 未 launch"批次的游标回退：崩溃/退出后重启
        至多重复扫一批、不漏扫。下溢时各 set_cursor 钳位到下界
        （重复扫，仍不漏）。随机空间（get_cursor 为 None）自动忽略。"""
        c = self.get_cursor()
        if c is not None:
            self.set_cursor(c - n)


class UniformSpace(Space):
    """全空间均匀随机（安全基线）。"""
    name = "uniform"

    def next_keys(self, n):
        return [secrets.randbelow(N - 1) + 1 for _ in range(n)], [self.name] * n


class SmallIntSpace(Space):
    """小整数顺序扫描（d = 1, 2, 3, ...）。"""
    name = "small_int"

    def __init__(self, start: int = 1):
        self._next = start

    def next_keys(self, n):
        keys = list(range(self._next, self._next + n))
        self._next += n
        return keys, [f"{self.name}#{k}" for k in keys]

    def get_cursor(self):
        return self._next

    def set_cursor(self, c):
        self._next = int(c)


class PuzzleSpace(Space):
    """比特币谜题区间 [2^(i-1), 2^i) 内随机。默认覆盖未解区间 67..160。"""

    def __init__(self, bits=(67, 71, 72, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120)):
        self.bits = list(bits)
        self.name = "puzzle"

    def next_keys(self, n):
        keys, tags = [], []
        for _ in range(n):
            i = secrets.choice(self.bits)
            k = (1 << (i - 1)) + secrets.randbelow(1 << (i - 1))
            keys.append(k)
            tags.append(f"{self.name}#{i}")
        return keys, tags


class TimeMTSpace(Space):
    """Milk Sad 漏洞空间：MT19937(32 位时间种子) -> getrandbits(256)。

    默认扫描 2009-01-01 至今的秒级时间戳（可枚举空间 ~5e8）。
    """

    def __init__(self, start_ts: int = 1230768000, end_ts: int = 0, random_order: bool = False):
        self.start = start_ts
        self.end = end_ts or int(__import__("time").time())
        self.random_order = random_order
        self._next = start_ts
        self.name = "time_mt"

    def next_keys(self, n):
        keys, tags = [], []
        for _ in range(n):
            if self.random_order:
                ts = secrets.randbelow(self.end - self.start) + self.start
            else:
                if self._next >= self.end:
                    self._next = self.start  # 扫完一轮回到起点
                ts = self._next
                self._next += 1
            keys.append(random.Random(ts).getrandbits(256) % (N - 1) + 1)
            tags.append(f"{self.name}@{ts}")
        return keys, tags

    def get_cursor(self):
        return None if self.random_order else self._next

    def set_cursor(self, c):
        if not self.random_order:
            self._next = max(self.start, int(c))


class TimeShaSpace(Space):
    """Randstorm 式：sha256(毫秒时间戳十进制串) 当私钥。顺序枚举（游标持久化）。"""

    def __init__(self, start_ts_ms: int = 1293840000000, end_ts_ms: int = 0):
        self.start = start_ts_ms  # 2011-01-01
        self.end = end_ts_ms or int(__import__("time").time() * 1000)
        self._next = start_ts_ms
        self.name = "time_sha"

    def next_keys(self, n):
        keys, tags = [], []
        for _ in range(n):
            if self._next >= self.end:
                self._next = self.start
            ts = self._next
            self._next += 1
            k = int.from_bytes(hashlib.sha256(str(ts).encode()).digest(), "big") % (N - 1) + 1
            keys.append(k)
            tags.append(f"{self.name}@{ts}")
        return keys, tags

    def get_cursor(self):
        return self._next

    def set_cursor(self, c):
        self._next = max(self.start, int(c))


# 脑钱包常见口令（历史上被盗的重灾区）
_BRAIN_PHRASES = (
    "password 123456 12345678 qwerty abc123 letmein iloveyou admin welcome "
    "monkey dragon master shadow sunshine princess football baseball superman "
    "bitcoin satoshi nakamoto hodl blockchain wallet money crypto ethereum "
    "hello world freedom trustno1 whatever starwars ninja hunter mustang "
    "correct horse battery staple how much wood would a woodchuck chuck "
    "to be or not to be the quick brown fox jumps over the lazy dog "
    "may the force be with you one does not simply walk into mordor"
).split()


# 词表目录：放入任意 .txt（每行一个口令），自动合并加载
_WORDLIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wordlists")


def _load_dict_words() -> list:
    words = []
    if os.path.isdir(_WORDLIST_DIR):
        for fn in sorted(os.listdir(_WORDLIST_DIR)):
            if not fn.endswith(".txt"):
                continue
            with open(os.path.join(_WORDLIST_DIR, fn), "r",
                      encoding="utf-8", errors="ignore") as f:
                words.extend(w for w in (line.strip() for line in f) if w)
    return words or list(_BRAIN_PHRASES)


_LEET = str.maketrans("aeiostAEIOST", "431057431057")
# 后缀变异：0-99 两位内数字 + 年份 1970-2030
_MUT_SUFFIXES = tuple(str(i) for i in range(100)) + \
    tuple(str(y) for y in range(1970, 2031))


def _variants(word: str):
    """每个词的确定性变异序列（共 165 个）。"""
    yield word
    yield word.capitalize()
    yield word.upper()
    yield word.translate(_LEET)
    for suf in _MUT_SUFFIXES:
        yield word + suf


_N_VARIANTS = 4 + len(_MUT_SUFFIXES)


class BrainwalletSpace(Space):
    """脑钱包：sha256(字典词 × 变异模板)。确定性顺序枚举 + 游标持久化。

    字典来自 wordlists/*.txt（无则回退内置常见词）。游标 = 扁平候选索引
    （idx // N_VARIANTS 定位词，idx % N_VARIANTS 定位变异）。
    """

    name = "brainwallet"

    def __init__(self):
        self._words = _load_dict_words()
        self._idx = 0
        self._cache_word = None
        self._cache_vars = ()

    @property
    def total(self):
        return len(self._words) * _N_VARIANTS

    def _phrase(self, idx: int) -> str:
        wi, vi = divmod(idx, _N_VARIANTS)
        wi %= len(self._words)
        if wi != self._cache_word:
            self._cache_vars = tuple(_variants(self._words[wi]))
            self._cache_word = wi
        return self._cache_vars[vi]

    def next_keys(self, n):
        keys, tags = [], []
        for _ in range(n):
            phrase = self._phrase(self._idx)
            self._idx += 1
            keys.append(int.from_bytes(hashlib.sha256(phrase.encode()).digest(), "big") % (N - 1) + 1)
            tags.append(f"{self.name}:{phrase}")
        return keys, tags

    def get_cursor(self):
        return self._idx

    def set_cursor(self, c):
        self._idx = max(0, int(c))
        self._cache_word = None


class PatternSpace(Space):
    """人类手工模式密钥：重复字节、经典 hex 串、连续数字等。"""

    name = "pattern"

    @staticmethod
    def _patterns():
        pats = []
        for b in (0x01, 0x11, 0x22, 0x42, 0x69, 0xAA, 0xFF):  # 重复字节
            pats.append(int.from_bytes(bytes([b]) * 32, "big"))
        for s in ("deadbeef", "cafebabe", "feedface", "12345678", "abcdef12"):  # 经典 hex 重复
            pats.append(int(s * (64 // len(s)), 16))
        for s in ("1234567890" * 3, "0123456789" * 3, "9876543210" * 3):  # 连续数字
            pats.append(int.from_bytes(hashlib.sha256(s.encode()).digest(), "big"))
            pats.append(int(s[:38]))  # 直接当十进制整数
        for year in range(1970, 2010):  # 生日 YYYYMMDD
            for md in ("0101", "0618", "1010", "1231"):
                pats.append(int(f"{year}{md}"))
        return [p % (N - 1) + 1 for p in pats]

    def __init__(self):
        self._pats = self._patterns()
        self._idx = 0

    def next_keys(self, n):
        keys, tags = [], []
        for _ in range(n):
            keys.append(self._pats[self._idx % len(self._pats)])
            tags.append(f"{self.name}#{self._idx % len(self._pats)}")
            self._idx += 1
        return keys, tags

    def get_cursor(self):
        return self._idx

    def set_cursor(self, c):
        self._idx = max(0, int(c))


# ----------------------------------------------------------------------
# PHP mt_rand 兼容引擎（猜想七：支付处理器/站点的 PHP 弱熵空间）
# ----------------------------------------------------------------------
class PhpMt19937:
    """PHP 7.1+ mt_rand 兼容：标准 MT19937 init_genrand 播种 + 31 位输出。

    与 Python random 的差别：Python seed(int) 走 init_by_array 且输出 32 位；
    PHP 走 init_genrand 且 mt_rand() 输出 31 位（>>1）。参考值：种子 5489 的
    前 5 个 32 位输出为 3499211612/581869302/3890346734/3586334585/545404204
    （MT 作者官方测试向量）。
    """

    _N, _M = 624, 397

    def __init__(self, seed: int):
        s = [0] * self._N
        s[0] = seed & 0xFFFFFFFF
        for i in range(1, self._N):
            s[i] = (1812433253 * (s[i - 1] ^ (s[i - 1] >> 30)) + i) & 0xFFFFFFFF
        self._s = s
        self._i = self._N

    def _twist(self):
        s = self._s
        for kk in range(self._N - self._M):
            y = (s[kk] & 0x80000000) | (s[kk + 1] & 0x7FFFFFFF)
            s[kk] = s[kk + self._M] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
        for kk in range(self._N - self._M, self._N - 1):
            y = (s[kk] & 0x80000000) | (s[kk + 1] & 0x7FFFFFFF)
            s[kk] = s[kk + (self._M - self._N)] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
        y = (s[self._N - 1] & 0x80000000) | (s[0] & 0x7FFFFFFF)
        s[self._N - 1] = s[self._M - 1] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
        self._i = 0

    def next32(self) -> int:
        if self._i >= self._N:
            self._twist()
        y = self._s[self._i]
        self._i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF

    def mt_rand(self) -> int:
        """PHP mt_rand()：31 位输出。"""
        return self.next32() >> 1


def _php_mt_batch_first8(seeds: np.ndarray) -> np.ndarray:
    """跨种子向量化的 MT19937：每种子取前 8 个 mt_rand 输出。返回 (n,8) uint32。"""
    n = len(seeds)
    s = np.empty((n, 624), dtype=np.uint64)
    s[:, 0] = seeds.astype(np.uint64) & 0xFFFFFFFF
    for i in range(1, 624):
        prev = s[:, i - 1]
        s[:, i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF
    up, lo = np.uint64(0x80000000), np.uint64(0x7FFFFFFF)
    mag = np.uint64(0x9908B0DF)
    for kk in range(227):
        y = (s[:, kk] & up) | (s[:, kk + 1] & lo)
        s[:, kk] = s[:, kk + 397] ^ (y >> 1) ^ np.where(y & 1, mag, 0)
    for kk in range(227, 623):
        y = (s[:, kk] & up) | (s[:, kk + 1] & lo)
        s[:, kk] = s[:, kk - 227] ^ (y >> 1) ^ np.where(y & 1, mag, 0)
    y = (s[:, 623] & up) | (s[:, 0] & lo)
    s[:, 623] = s[:, 396] ^ (y >> 1) ^ np.where(y & 1, mag, 0)
    out = s[:, :8].copy()
    out ^= out >> 11
    out ^= (out << 7) & 0x9D2C5680
    out ^= (out << 15) & 0xEFC60000
    out ^= out >> 18
    return (out & 0xFFFFFFFF).astype(np.uint64) >> 1


class PhpMtSpace(Space):
    """PHP mt_rand 空间：seed=秒级时间戳，8 个 31 位输出拼 248 位候选私钥。

    顺序枚举（游标 = 下一个时间戳），向量化批量生成。
    """

    name = "php_mt"

    def __init__(self, start_ts: int = 1230768000, end_ts: int = 0):
        self.start = start_ts
        self.end = end_ts or int(__import__("time").time())
        self._next = start_ts

    def next_keys(self, n):
        keys, tags = [], []
        done = 0
        while done < n:
            chunk = min(4096, n - done)
            if self._next + chunk > self.end:
                self._next = self.start
            ts0 = self._next
            seeds = np.arange(ts0, ts0 + chunk, dtype=np.uint64)
            outs = _php_mt_batch_first8(seeds)
            self._next = ts0 + chunk
            for j in range(chunk):
                k = 0
                for i in range(8):
                    k |= int(outs[j, i]) << (31 * i)
                keys.append(k % (N - 1) + 1)
                tags.append(f"{self.name}@{ts0 + j}")
            done += chunk
        return keys, tags

    def get_cursor(self):
        return self._next

    def set_cursor(self, c):
        self._next = max(self.start, int(c))


class FileSpace(Space):
    """从文件读取候选私钥（hex，每行一个），读完循环。"""
    name = "file"

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            self._keys = [int(line.strip(), 16) % (N - 1) + 1
                          for line in f if line.strip()]
        if not self._keys:
            raise ValueError(f"{path} 为空")
        self._idx = 0

    def next_keys(self, n):
        keys, tags = [], []
        for _ in range(n):
            keys.append(self._keys[self._idx % len(self._keys)])
            tags.append(f"{self.name}#{self._idx % len(self._keys)}")
            self._idx += 1
        return keys, tags


ALL_SPACES = ("uniform", "small_int", "puzzle", "time_mt", "time_sha",
              "brainwallet", "php_mt", "pattern")

# 默认权重：uniform 只留基线（10^-75 演示用）；算力压给确定性穷举的弱熵空间
# 2026-08-14：time_mt 移出默认混合——它用 Python MT 模拟 Milk Sad，与真实
# bx 3.x 的 C++ mt19937(init_genrand)+高8位取字节语义不符，扫不到真实密钥；
# 精确 Milk Sad 模型在 vulnscan.py --space bx（HD 钱包链，不属于原始私钥空间）。
DEFAULT_WEIGHTS = {
    "uniform": 5,
    "puzzle": 5,
    "time_sha": 10,
    "brainwallet": 42,
    "small_int": 10,
    "php_mt": 5,
    "pattern": 3,
}


def build_spaces(spec: str = "", file_path: str = ""):
    """按 'name:weight,name:weight' 构建加权混合器。spec 为空用默认。"""
    registry = {
        "uniform": UniformSpace,
        "small_int": SmallIntSpace,
        "puzzle": PuzzleSpace,
        "time_mt": TimeMTSpace,
        "time_sha": TimeShaSpace,
        "brainwallet": BrainwalletSpace,
        "php_mt": PhpMtSpace,
        "pattern": PatternSpace,
    }
    if file_path:
        registry["file"] = lambda: FileSpace(file_path)
    if not spec:
        spec = ",".join(f"{k}:{v}" for k, v in DEFAULT_WEIGHTS.items())
    spaces, weights = [], []
    for part in spec.split(","):
        name, _, w = part.partition(":")
        name = name.strip()
        if name not in registry:
            raise ValueError(f"未知空间: {name}，可选: {list(registry)}")
        spaces.append(registry[name]())
        weights.append(float(w) if w else 1.0)
    return spaces, weights


class WeightedMixer:
    """按权重从多个空间混合采样一批基准私钥。"""

    def __init__(self, spaces, weights, rng: np.random.Generator = None):
        total = sum(weights)
        self.probs = np.array([w / total for w in weights])
        self.spaces = spaces
        self.rng = rng or np.random.default_rng()

    def next_batch(self, n: int):
        """返回 (bases:(n,4) uint64, tags:str列表)。"""
        counts = self.rng.multinomial(n, self.probs)
        keys, tags = [], []
        for space, c in zip(self.spaces, counts):
            if c:
                k, t = space.next_keys(int(c))
                keys.extend(k)
                tags.extend(t)
        return keys_to_limbs(keys), tags


# ----------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # 1. 各空间基本合法性
    for cls in (UniformSpace, SmallIntSpace, PuzzleSpace, TimeMTSpace,
                TimeShaSpace, BrainwalletSpace, PhpMtSpace, PatternSpace):
        sp = cls() if cls is not SmallIntSpace else cls(1)
        keys, tags = sp.next_keys(5)
        assert all(1 <= k < N for k in keys), cls.__name__
        print(f"[OK] {sp.name:12s} 示例: {keys[0]:066x}"[:80] + f" | {tags[0][:40]}")

    # 2. SmallInt 顺序性
    sp = SmallIntSpace(1)
    keys, _ = sp.next_keys(3)
    assert keys == [1, 2, 3]

    # 3. Puzzle 区间合法性
    sp = PuzzleSpace(bits=(67,))
    keys, _ = sp.next_keys(100)
    assert all((1 << 66) <= k < (1 << 67) for k in keys)

    # 4. Milk Sad 可复现性：相同时间种子 -> 相同密钥
    ts = 1500000000
    k1 = random.Random(ts).getrandbits(256) % (N - 1) + 1
    k2 = random.Random(ts).getrandbits(256) % (N - 1) + 1
    assert k1 == k2

    # 5. PHP MT 引擎参考向量（MT 作者官方测试向量，种子 5489）
    mt = PhpMt19937(5489)
    ref = (3499211612, 581869302, 3890346734, 3586334585, 545404204)
    got = tuple(mt.next32() for _ in range(5))
    assert got == ref, got
    # 向量化批量版与标量引擎逐种子一致
    seeds = np.array([0, 1, 5489, 1230768000, 1500000000], dtype=np.uint64)
    batch = _php_mt_batch_first8(seeds)
    for j, sd in enumerate(seeds):
        m = PhpMt19937(int(sd))
        assert [m.mt_rand() for _ in range(8)] == [int(x) for x in batch[j]], sd
    print("[OK] PHP MT 引擎参考向量 + 向量化一致性通过")

    # 6. 游标保存/恢复连续性：不重不漏
    for cls in (SmallIntSpace, TimeMTSpace, TimeShaSpace, BrainwalletSpace,
                PhpMtSpace, PatternSpace):
        a = cls() if cls is not SmallIntSpace else cls(1)
        ka, _ = a.next_keys(7)
        cur = a.get_cursor()
        assert cur is not None, cls.__name__
        kb, _ = a.next_keys(5)
        b = cls() if cls is not SmallIntSpace else cls(1)
        b.set_cursor(cur)
        kb2, _ = b.next_keys(5)
        assert kb == kb2, f"{cls.__name__} 游标恢复不连续"
        # rewind 回退未消费批次：ka2 应等于 ka（恰好回退 7 个）
        a.rewind(5)
        ka2, _ = a.next_keys(5)
        assert ka2 == kb, f"{cls.__name__} rewind 回退后不连续"
    print("[OK] 全部确定性空间游标保存/恢复/回退连续（不重不漏）")

    # 7. brainwallet 字典确定性
    b1, b2 = BrainwalletSpace(), BrainwalletSpace()
    assert b1.next_keys(10)[0] == b2.next_keys(10)[0]
    print(f"[OK] brainwallet 字典 {len(b1._words)} 词 x {_N_VARIANTS} 变异 "
          f"= {b1.total:,} 候选/轮")

    # 8. WeightedMixer 分布大致符合权重
    spaces, weights = build_spaces("uniform:80,small_int:20")
    mixer = WeightedMixer(spaces, weights)
    bases, tags = mixer.next_batch(10000)
    assert bases.shape == (10000, 4) and bases.dtype == np.uint64
    small_ratio = sum(1 for t in tags if t.startswith("small_int")) / len(tags)
    assert 0.15 < small_ratio < 0.25, small_ratio
    # limbs 还原验证
    k0 = sum(int(bases[0, i]) << (64 * i) for i in range(4))
    assert 1 <= k0 < N
    print(f"[OK] WeightedMixer: small_int 占比 {small_ratio:.2f}（期望 ~0.20）")

    print("\nkey_spaces 自检全部通过 [OK]")
