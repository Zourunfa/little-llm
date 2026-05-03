"""
优化的 BPE（Byte Pair Encoding）分词器
类比：一个比 string.split() 更智能的文本切割函数
就像 webpack 的 code splitting —— 不是按固定规则切，而是按"频率"智能切
"""
import regex as re                                      # 正则表达式库（比 Python 内置的 re 更强大，支持 Unicode）
from typing import Iterable, Iterator, Dict, List, Tuple   # 类型注解，类似 TypeScript
import json                                             # JSON 读写，类比 JS 原生的 JSON

class Tokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]], special_tokens: List[str] | None = None):
        """
        vocab: 词表字典，{token_id: bytes}，类比 TypeScript 的 Record<number, Uint8Array>
        merges: 合并规则列表，[(byte_a, byte_b), ...]，按优先级排列
        special_tokens: 特殊 token（如结束符 <|endoftext|>），类比 HTML 的 <!-- 特殊注释 -->
        """
        self.vocab = vocab                              # 词表：ID → 字节的映射
        # 优化1：把合并规则列表转为字典，实现 O(1) 查找
        # 类比：把 Array.findIndex() 优化为 Map.get()
        self.ranks = {pair: i for i, pair in enumerate(merges)}   # {(b'a', b'b'): 0, ...}
        self.special_tokens = special_tokens or []

        # 优化2：预构建反向词表（字节 → ID），用于编码时查 ID
        self.reverted_vocab = {v: k for k, v in self.vocab.items()}   # {bytes: token_id}

        # 优化3：缓存！同一个 byte 序列只做一次 BPE 合并
        # 类比：React 的 useMemo —— 相同输入直接返回缓存结果
        self.cache: Dict[bytes, List[int]] = {}         # {bytes: [token_id1, token_id2, ...]}

        # ---- 处理特殊 token ----
        self.special_token_to_id: Dict[str, int] = {}
        if self.special_tokens:
            for tok in self.special_tokens:
                tok_bytes = tok.encode("utf-8")         # 字符串 → 字节，类比 JS 的 TextEncoder.encode()
                found_ids = [i for i, b in self.vocab.items() if b == tok_bytes]   # 查词表里有没有
                if found_ids:
                    self.special_token_to_id[tok] = found_ids[0]   # 已存在，记录 ID
                else:
                    new_id = max(self.vocab.keys()) + 1 if self.vocab else 0   # 不存在，分配新 ID
                    self.vocab[new_id] = tok_bytes       # 加入词表
                    self.special_token_to_id[tok] = new_id
                    self.reverted_vocab[tok_bytes] = new_id

        # 预编译正则表达式：GPT-2 的分词模式
        # 类比前端 URL 路由的正则匹配，把文本切成 "词" 的片段
        self.pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        # 如果有特殊 token，额外编译一个用于分割特殊 token 的正则
        if self.special_tokens:
            specials_pat = "(" + "|".join(re.escape(tok) for tok in self.special_tokens) + ")"
            self.specials_regex = re.compile(specials_pat)   # 类比：用 | 分隔的多模式匹配
        else:
            self.specials_regex = None

    # ---- 从文件加载分词器（工厂方法） ----
    # 类比：React 的 ReactDOM.createRoot() —— 创建实例的静态方法
    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: List[str] | None = None):
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            vocab_json = json.load(f)                   # 读取 JSON 词表
        # 把 JSON 字符串值转为 bytes 对象
        # encode("latin1") 是因为词表文件里的值已经是 byte 的 latin1 编码表示
        vocab = {int(k): v.encode("latin1") for k, v in vocab_json.items()}

        with open(merges_filepath, 'r', encoding='utf-8') as f:
            merges_json = json.load(f)                  # 读取合并规则
        merges = [(p[0].encode("latin1"), p[1].encode("latin1")) for p in merges_json]

        return cls(vocab, merges, special_tokens)       # 调用构造函数创建实例

    # ---- BPE 核心算法 ----
    # 类比：递归地合并相邻的、最频繁出现的字符对
    # 比如 "hello" → ['h','e','l','l','o'] → ['h','e','ll','o'] → ['he','ll','o']
    def _bpe(self, token_bytes: bytes) -> List[int]:
        """对单个 pre-token 进行 BPE 合并"""
        # 查缓存：如果这个 byte 序列之前处理过，直接返回结果
        # 类比：if (cache.has(key)) return cache.get(key)
        if token_bytes in self.cache:
            return self.cache[token_bytes]

        # 把字节序列拆成单个字节的列表
        # 类比 JS：[...buffer] 或 Array.from(uint8Array)
        word = [bytes([b]) for b in token_bytes]

        # 循环合并，直到没有可合并的对
        while len(word) > 1:
            # 找出所有相邻对
            # 类比：for (let i = 0; i < arr.length - 1; i++) pairs.push([arr[i], arr[i+1]])
            pairs = [(word[i], word[i+1]) for i in range(len(word)-1)]

            # 找优先级最高的对（ranks 里数字最小的）
            # min(..., key=lambda p: ranks.get(p, inf)) 类比 JS 的 arr.sort((a,b) => ...)[0]
            best_pair = min(pairs, key=lambda p: self.ranks.get(p, float('inf')))

            # 如果最高优先级的对不在规则里（inf），说明没有可合并的了，退出
            if best_pair not in self.ranks:
                break

            # 执行合并：把所有相邻的 (p1, p2) 替换为 (p1+p2)
            # 类比 JS 的 Array.reduce 或手动遍历合并
            new_word = []
            i = 0
            p1, p2 = best_pair
            while i < len(word):
                if i < len(word) - 1 and word[i] == p1 and word[i+1] == p2:
                    new_word.append(p1 + p2)            # 合并：b'h' + b'e' = b'he'
                    i += 2                               # 跳过已合并的两个元素
                else:
                    new_word.append(word[i])             # 不匹配的元素原样保留
                    i += 1
            word = new_word                              # 用合并后的结果替换原数组

        # 把最终的 byte 片段转为 token ID
        # 类比：word.map(chunk => lookupTable[chunk])
        ids = [self.reverted_vocab[tok] for tok in word]
        self.cache[token_bytes] = ids                    # 存入缓存
        return ids

    # ---- 编码：文本 → token ID 列表 ----
    # 类比：JSON.stringify() 的逆过程，把人类可读的文本变成机器可处理的数字
    def encode(self, text: str) -> List[int]:
        token_ids = []

        # 先按特殊 token 分割文本
        # 类比：用特殊字符 split 字符串
        if self.specials_regex:
            segments = self.specials_regex.split(text)   # 按 <|endoftext|> 分割
        else:
            segments = [text]

        for seg in segments:
            if not seg: continue                         # 跳过空字符串
            if seg in self.special_token_to_id:          # 如果是特殊 token，直接取 ID
                token_ids.append(self.special_token_to_id[seg])
            else:
                # 用正则预分词：把文本切成更小的片段（pre-token）
                # 类比：用 CSS 选择器找到匹配的 DOM 节点
                for m in self.pat.finditer(seg):
                    pre_token_bytes = m.group(0).encode("utf-8")   # 匹配到的文本 → 字节
                    token_ids.extend(self._bpe(pre_token_bytes))   # 对每个片段做 BPE 合并

        return token_ids

    # ---- 解码：token ID 列表 → 文本 ----
    # 类比：JSON.parse()，把机器的数字变回人类可读的文本
    def decode(self, ids: List[int]) -> str:
        # 把每个 ID 对应的字节拼接成一个长的字节流
        # 类比 JS：ids.map(id => vocab[id]).join('')
        byte_stream = b"".join(self.vocab[idx] for idx in ids)
        # 把字节流转为 UTF-8 字符串（errors="replace" 遇到非法字节用占位符替代）
        return byte_stream.decode('utf-8', errors="replace")
