import torch                                          # 类比：import 类似于 JS 的 import。torch 相当于前端的 numpy/lodash，是 Python 的张量计算库
from torch import nn                                   # nn = neural network 模块，类似于前端的 React 组件基类，提供了 Module、Parameter 等
import math                                            # Python 内置数学库，类似 JS 的 Math 对象

# ============================================================================
# 【Linear】自定义线性层 —— 类比：一个带权重的 Array.map() + 加权求和
# 相当于手写 React 的 setState，而不是用 useState
# ============================================================================
class Linear(nn.Module):                               # nn.Module 类比 React.Component，所有神经网络组件都要继承它
    def __init__(self, in_features, out_features, device=None, dtype=None):  # 构造函数，类似 React 的 constructor
        super().__init__()                             # 调用父类构造函数，类似 super(props)
        self.in_features = in_features                 # 输入维度，类似函数参数的个数
        self.out_features = out_features               # 输出维度，类似函数返回值的个数
        # 创建权重矩阵：(out_features, in_features) 的二维数组
        # 类比 JS：new Array(out_features).fill(new Array(in_features))
        # 为什么是 (out, in) 而不是 (in, out)？因为 PyTorch 用行优先内存布局
        # 就像前端 CSS 的 writing-mode：虽然文字是横着写的，但 DOM 节点是纵向排列的
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))

        # Xavier 初始化：用截断正态分布填充权重
        # sigma = sqrt(2 / (输入维度 + 输出维度))，类比：给 CSS 属性设初始值
        # a=-3*sigma, b=3*sigma 表示截断范围，超过 3σ 的值会被裁掉，防止极端值
        sigma = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=sigma, a=-3*sigma, b=3*sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # forward 类比 React 的 render()，定义数据如何流过这个组件
        # x 形状：(batch, seq_len, in_features)，类比：一个二维数组的数组
        # self.weight.T 是权重矩阵的转置（行列互换），类似 JS 的 matrix[0].map((_, i) => matrix.map(r => r[i]))
        # @ 是矩阵乘法运算符，类似 JS 里手写两个二维数组相乘
        # 结果形状：(batch, seq_len, out_features)
        return x @ self.weight.T                        # 本质：y = x · W^T，这就是 nn.Linear 底层做的事

# ============================================================================
# 【Embedding】词嵌入层 —— 类比：一个 lookup table / 对象映射
# 类似 CSS Modules：class 名 → 样式对象。这里是 token ID → 浮点数组
# ============================================================================
class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.vocab_size = num_embeddings                # 词表大小，类似 enum 的成员数量。比如 10000 个 token
        self.d_model = embedding_dim                    # 嵌入维度，每个 token 变成多少个浮点数。比如 512
        # 创建一个 (vocab_size, d_model) 的二维数组作为查找表
        # 类比 JS：const table = new Array(10000).fill(null).map(() => new Array(512))
        self.weight = nn.Parameter(torch.empty(self.vocab_size, self.d_model, device=device, dtype=dtype))
        # 用截断正态分布初始化，std=1.0（比 Linear 的初始化更简单）
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids 形状：(batch, seq_len)，里面是整数，比如 [[104, 432, 87], ...]
        # self.weight[token_ids] 就是查表操作，类似 JS 的 array[index]
        # 类比：const result = tokenIds.map(id => this.weight[id])
        # 返回形状：(batch, seq_len, d_model)
        return self.weight[token_ids]

# ============================================================================
# 【RMSNorm】均方根归一化 —— 类比：normalize.css
# 把数值统一到合理的范围，防止经过多层计算后数值爆炸或消失
# 就像 normalize.css 把所有浏览器的默认 margin/padding 统一掉
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model                         # 要归一化的维度
        self.eps = eps                                  # 极小值，防止除以 0。类比：JS 里除法前检查 divisor > 0
        # gain 是一个可学习的缩放系数，初始化为全 1
        # 类比 CSS 的 transform: scale()，训练过程中模型会自动学习该缩放多少
        # 形状：(d_model,)，对应每个维度一个独立的缩放值
        self.gain = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状：(B=batch大小, T=序列长度, C=d_model维度) ← 这三个字母在 Transformer 代码里到处出现
        in_dtype = x.dtype                              # 记住输入的数据类型，后面要还原
        x = x.to(torch.float32)                         # 转成 float32 做计算，防止半精度(float16)下溢
        # 计算每个向量的均方根(RMS)：sqrt(mean(x²))
        # dim=-1 表示沿最后一个维度（d_model）计算
        # keepdim=True 保持维度，类比 JS 里 reduce 后不 flat，保持嵌套结构
        # 结果形状：(B, T, 1) ← 最后一个维度被"压缩"成 1
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        x = x / rms                                     # 归一化：每个元素除以 RMS，让数值回到合理范围
        x = x.to(in_dtype)                              # 还原回原来的数据类型
        # self.gain 形状 (C,) 自动广播到 (B, T, C)，逐元素相乘
        # 广播类比：JS 里 [1,2,3].map(x => x * 2)，标量自动"扩展"到数组每个元素
        return self.gain * x

# ============================================================================
# 【silu】SiLU 激活函数 —— 类比：Array.filter() + 门的混合
# SiLU(x) = x * sigmoid(x)，让负值趋近于 0，正值保持不变
# 比 ReLU (max(0, x)) 更平滑，梯度不会突然变成 0
# ============================================================================
def silu(x: torch.Tensor) -> torch.Tensor:
    # sigmoid(x) = 1 / (1 + exp(-x))，把任意值压缩到 (0, 1) 区间
    # 类比 JS：概率化，把 -∞~+∞ 的分数映射到 0%~100%
    return x * torch.sigmoid(x)                         # 逐元素相乘：x 乘以自己的"通过率"

# ============================================================================
# 【SwiGLU】前馈网络 —— 类比：Array.map().filter().reduce() 管道
# 这是 Transformer Block 里的"自身数据处理"部分
# 类似 RxJS 的管道操作：输入数据 → 变换 → 过滤 → 合并 → 输出
# ============================================================================
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model                         # 输入/输出维度，比如 512
        self.d_ff = d_ff                                # 中间隐藏维度，比如 1344（≈512×8/3，比输入更宽）
        # 三个线性层，类比管道的三个处理步骤：
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)   # 步骤1：门控投影，512 → 1344
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)   # 步骤2：值投影，512 → 1344
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)   # 步骤3：输出投影，1344 → 512（回到原维度）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状：(B, T, C=512)
        x1 = self.w1(x)                                 # 门控信号：(B, T, 1344)
        x3 = self.w3(x)                                 # 值信号：(B, T, 1344)
        # SiLU 门控 + Hadamard 积（逐元素相乘）
        # 类比：silu(x1) 是一个 0~1 的"通过率"，x3 是实际的值
        # silu(x1) * x3 相当于：值 × 通过率 = 门控后的值
        # 类似 CSS opacity：元素存在，但通过 opacity 控制显示程度
        x = silu(x1) * x3                               # 逐元素相乘，形状还是 (B, T, 1344)
        x = self.w2(x)                                  # 投影回原始维度：(B, T, 512)
        return x

# ============================================================================
# 【RoPE_llama】旋转位置编码（预计算缓存版）—— 类比：CSS position: relative
# 给每个 token 标注"你在第几个位置"，让模型知道词的顺序
# 这个版本在初始化时就预计算好所有位置的旋转角度，类似组件挂载时就把样式算好
# ============================================================================
class RoPE_llama(nn.Module):
    """Rotary Position Embeddings (RoPE) for queries/keys.

    Inputs:
      x: (..., seq_len, d_k)        ← ... 表示前面可能有的 batch/head 维度
      token_positions: (..., seq_len) 或 (seq_len,)  ← 每个 token 的位置编号
    Outputs:
      Same shape as x: (..., seq_len, d_k)
    """
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """
        - theta: 基频参数 Θ，默认 10000。控制旋转的"快慢"，类比 CSS animation-duration
        - d_k: 查询/键向量的维度（必须是偶数，因为要两两配对旋转）
        - max_seq_len: 预计算的最大序列长度
        """
        super().__init__()
        assert d_k % 2 == 0, "RoPE requires d_k to be even."   # 断言：维度必须是偶数
        self.theta = float(theta)
        self.d_k = int(d_k)
        self.max_seq_len = int(max_seq_len)
        self.device = device

        # 计算逆频率：1 / Θ^(2k/d_k)，k = 0, 1, ..., d_k/2-1
        # 类比：给旋转动画的不同轴设置不同的角速度
        p = torch.arange(0, d_k // 2, dtype=torch.float64, device=device)    # [0, 1, 2, ..., d_k/2-1]
        inv_freq = 1.0 / (self.theta ** (2.0 * p / d_k))                     # 每对元素的旋转频率

        # 转为 float32（MPS 兼容性修复：Apple GPU 不支持 float64 的某些操作）
        inv_freq = inv_freq.to(torch.float32)

        # 预计算所有位置的旋转角度
        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)   # [0, 1, 2, ..., max_seq_len-1]
        # einsum("i,j->ij") 相当于外积：每个位置 × 每个频率 = 角度矩阵
        # 类比 JS：positions.map(p => invFreq.map(f => p * f))
        angles = torch.einsum("i,j->ij", positions, inv_freq)    # 形状：(max_seq_len, d_k/2)

        # 预计算 cos 和 sin 并缓存
        # register_buffer 类比 React 的 useRef：存储不需要梯度更新的数据
        # persistent=False 表示不保存到 checkpoint 文件（因为随时可以重新计算）
        self.register_buffer("cos_cached", angles.cos(), persistent=False)   # 形状：(max_seq_len, d_k/2)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)   # 形状：(max_seq_len, d_k/2)

    @staticmethod                                         # 静态方法，类比 JS 的 static 方法，不依赖实例状态
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """
        核心旋转操作：把向量中的每对元素 (x_even, x_odd) 当作 2D 向量做旋转
        类比 CSS transform: rotate(angle)
        旋转公式：
          x_even' = x_even * cos - x_odd * sin
          x_odd'  = x_even * sin + x_odd * cos
        """
        # ... 是 Python 的 Ellipsis，表示"保留前面所有维度"
        # 0::2 表示从索引 0 开始每隔 2 取一个（偶数位），类比 JS 的 array.filter((_, i) => i % 2 === 0)
        x_even = x[..., 0::2]                            # 取偶数位的元素，形状：(…, seq_len, d_k/2)
        x_odd  = x[..., 1::2]                            # 取奇数位的元素，类比 filter((_, i) => i % 2 === 1)

        # 二维旋转公式
        out_even = x_even * cos - x_odd * sin            # 旋转后的偶数位
        out_odd  = x_even * sin + x_odd * cos            # 旋转后的奇数位

        # 交错放回去：偶数位放回偶数索引，奇数位放回奇数索引
        # 类比：把两个 filter 后的数组重新合并
        out = torch.empty_like(x)                        # 创建一个和 x 形状/类型相同的空数组
        out[..., 0::2] = out_even                        # 偶数位归位
        out[..., 1::2] = out_odd                         # 奇数位归位
        return out

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """从缓存中取出对应位置的 cos/sin，然后调用 _apply_rope"""
        assert x.size(-1) == self.d_k, f"Expected last dim d_k={self.d_k}, got {x.size(-1)}"
        seq_len = x.size(-2)                             # 序列长度

        # 如果没传位置信息，就默认用 [0, 1, 2, ..., seq_len-1]
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        else:
            token_positions = token_positions.to(device=x.device, dtype=torch.long)

        # 安全检查：位置不能超过预计算的范围
        max_pos = int(token_positions.max().item()) if token_positions.numel() > 0 else 0
        if max_pos >= self.max_seq_len:
            raise ValueError(f"token_positions has max={max_pos}, but max_seq_len={self.max_seq_len}")

        # 从缓存中按位置索引取出 cos/sin
        # index_select(0, ...) 类比 JS：array.filter((_, i) => indices.includes(i))
        # reshape 把一维结果恢复回原始的 batch 形状
        cos = self.cos_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)
        sin = self.sin_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)

        # 校验序列维度对齐
        if cos.shape[-2] != seq_len:
            raise ValueError(f"token_positions seq dim {cos.shape[-2]} != x seq_len {seq_len}")

        # 对齐数据类型
        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)

        return self._apply_rope(x, cos, sin)            # 执行旋转

# ============================================================================
# 【RoPE】旋转位置编码（惰性扩展版）—— 类比：懒加载的 CSS position
# 初始化时不预计算，运行时按需扩展缓存。类比 React.lazy() —— 用到时再加载
# 这是模型实际使用的版本
# ============================================================================
class RoPE(nn.Module):
    """Lazy / Auto-expand RoPE. 按需扩展缓存，不需要提前知道最大序列长度。"""
    def __init__(self, theta: float, d_k: int, device=None):
        super().__init__()
        assert d_k % 2 == 0, "RoPE requires d_k to be even."
        self.theta = float(theta)
        self.d_k = int(d_k)
        self.device = device

        # 计算逆频率（和 RoPE_llama 相同）
        p = torch.arange(0, d_k // 2, dtype=torch.float64, device=device)
        inv_freq = 1.0 / (self.theta ** (2.0 * p / d_k))

        # register_buffer：存储不需要梯度更新的常量，类比 React useRef
        self.register_buffer("inv_freq", inv_freq.to(torch.float32), persistent=False)  # 频率基，(d_k/2,)

        # 惰性缓存：初始为空，运行时按需填充
        # 类比：const cache = []，用到时再 push
        self.register_buffer("cos_cached", torch.empty(0, d_k // 2, dtype=torch.float32, device=device), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0, d_k // 2, dtype=torch.float32, device=device), persistent=False)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """旋转操作，和 RoPE_llama 完全一样"""
        x_even = x[..., 0::2]                            # 偶数位
        x_odd  = x[..., 1::2]                            # 奇数位
        out_even = x_even * cos - x_odd * sin            # 旋转偶数
        out_odd  = x_even * sin + x_odd * cos            # 旋转奇数
        out = torch.empty_like(x)
        out[..., 0::2] = out_even                        # 放回偶数位
        out[..., 1::2] = out_odd                         # 放回奇数位
        return out

    @torch.no_grad()                                     # 不计算梯度（缓存扩展不是模型参数，不需要参与反向传播）
    def _maybe_extend_cache(self, needed_len: int, device: torch.device):
        """检查缓存是否够用，不够就扩展。类比：缓存不够就 lazy-load 更多数据"""
        cur_len = int(self.cos_cached.size(0))           # 当前缓存了多少个位置
        if needed_len <= cur_len:                         # 如果够用，直接返回
            return

        # 计算新增部分的角度：[cur_len, needed_len)
        new_positions = torch.arange(cur_len, needed_len, dtype=torch.float32, device=device)
        inv_freq = self.inv_freq.to(device=device)       # 确保频率基在正确的设备上
        angles = torch.einsum("i,j->ij", new_positions, inv_freq)   # 外积算角度

        new_cos = angles.cos().to(dtype=torch.float32)   # 新增的 cos 值
        new_sin = angles.sin().to(dtype=torch.float32)   # 新增的 sin 值

        # 处理设备不一致的情况（比如模型在 CPU 创建但数据在 GPU 上）
        if self.cos_cached.device != device:
            self.cos_cached = self.cos_cached.to(device=device)
            self.sin_cached = self.sin_cached.to(device=device)

        # 拼接新旧缓存，类比 JS：cache.push(...newItems)
        if cur_len == 0:                                 # 第一次，直接赋值
            self.cos_cached = new_cos
            self.sin_cached = new_sin
        else:                                            # 后续，追加到已有缓存后面
            self.cos_cached = torch.cat([self.cos_cached, new_cos], dim=0)
            self.sin_cached = torch.cat([self.sin_cached, new_sin], dim=0)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None) -> torch.Tensor:
        assert x.size(-1) == self.d_k, f"Expected last dim d_k={self.d_k}, got {x.size(-1)}"
        seq_len = x.size(-2)

        # 处理位置信息（和 RoPE_llama 相同）
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        else:
            token_positions = token_positions.to(device=x.device, dtype=torch.long)

        max_pos = int(token_positions.max().item()) if token_positions.numel() > 0 else 0
        needed_len = max_pos + 1                         # 需要覆盖到最大位置 + 1
        self._maybe_extend_cache(needed_len=needed_len, device=x.device)   # 按需扩展缓存

        # 从缓存中取出对应位置的 cos/sin（和 RoPE_llama 相同）
        cos = self.cos_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)
        sin = self.sin_cached.index_select(0, token_positions.reshape(-1)).reshape(*token_positions.shape, -1)

        if cos.shape[-2] != seq_len:
            raise ValueError(f"token_positions seq dim {cos.shape[-2]} != x seq_len {seq_len}")

        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)

        return self._apply_rope(x, cos, sin)

# ============================================================================
# 【softmax】归一化指数函数 —— 类比：把分数变成百分比（加起来 = 100%）
# 比如 [2, 1, 0.1] → [0.66, 0.24, 0.10]，总和 = 1.0
# ============================================================================
def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # 减去最大值（数值稳定性技巧）：防止 exp(大数) 溢出为 Infinity
    # 类比 JS：先算出最大值，所有值都减去它，避免 Infinity
    # 比如 [1000, 1001, 1002] → [-2, -1, 0]，exp 后不会溢出
    x_normalized = x - x.max(dim=dim, keepdim=True).values
    x_exp = x_normalized.exp()                           # e^x，逐元素计算
    return x_exp / x_exp.sum(dim=dim, keepdim=True)      # 归一化：每个除以总和

# ============================================================================
# 【scaled_dot_product_attention】缩放点积注意力
# —— 类比：每个组件读取其他组件的 state，给相关度打分，加权混合
# 这是 Transformer 的核心！相当于 React 的 Context + useSelector
# ============================================================================
def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """
    参数：
     - q (Query)：  "我要找什么"，形状 (..., seq_len_q, d_k)
     - k (Key)：    "我有什么特征"，形状 (..., seq_len_k, d_k)
     - v (Value)：  "我的实际内容"，形状 (..., seq_len_v, d_v)
     - mask：       因果遮蔽，形状 (seq_len, seq_len)，类似权限控制

    类比数据库查询：
     - Query = 搜索关键词
     - Key = 数据库每条记录的标签
     - Value = 数据库每条记录的实际内容
     - q·k = 关键词和标签的匹配度
    """
    # 第1步：计算注意力分数 = Q · K^T / sqrt(d_k)
    # q @ k.transpose(-2, -1) 是矩阵乘法，类比 SQL 的 JOIN
    # 除以 sqrt(d_k) 是缩放，防止分数太大导致 softmax 梯度消失
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))

    # 第2步：因果遮蔽 —— 把"不该看到的位置"的分数设为 -∞
    # mask == 0 的位置（即未来位置）填充 -∞，softmax 后变成 0
    # 类比：权限控制，某些资源不允许访问
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # 第3步：softmax 归一化 → 注意力权重（概率分布，加起来 = 1）
    attn_weights = softmax(scores, dim=-1)

    # 第4步：用注意力权重对 Value 做加权求和
    # 类比：把多个数据源的信息按相关度混合
    return attn_weights @ v

# ============================================================================
# 【scaled_dot_product_attention_einsum】用 einsum 写的注意力（参考实现）
# einsum 更直观地表达"对哪个维度求和"，类似 SQL 的 GROUP BY
# ============================================================================
def scaled_dot_product_attention_einsum(q, k, v, mask=None):
    # '...nd, ...md -> ...nm' 意思是：
    # 输入1 最后两维是 (n, d)，输入2 最后两维是 (m, d)
    # 输出最后两维是 (n, m)，对 d 维度求和
    # 类比：SELECT SUM(q.d * k.d) GROUP BY n, m
    scores = torch.einsum('...nd, ...md -> ...nm', q, k) / math.sqrt(k.size(-1))

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn_weights = softmax(scores, dim=-1)

    # '...nm, ...mv -> ...nv' 意思是：对 m 维度求和，保留 n 和 v
    return torch.einsum('...nm, ...mv -> ...nv', attn_weights, v)

# ============================================================================
# 【CausalSelfAttention】因果自注意力（不带 RoPE 的参考版本）
# "自"注意力 = Query、Key、Value 都来自同一个输入（自己看自己）
# "因果" = 只看过去，不看未来
# ============================================================================
class CausalSelfAttention(nn.Module):
    """不带 RoPE 的版本，仅供学习参考"""
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.d_model = d_model                         # 模型维度
        self.n_head = n_head                           # 注意力头数，类比：16 个不同的 selector 并行查询

        # 一次性投影出 Q、K、V，比分别投影更高效
        # 类比：一次 SQL 查询取出三列，而不是查三次
        self.qkv_proj = Linear(self.d_model, 3 * self.d_model)   # (d_model) → (3 × d_model)
        self.out_proj = Linear(self.d_model, self.d_model)        # 输出投影：合并多头后做一次变换

    def forward(self, x: torch.Tensor):
        B, T, C = x.size()                              # B=batch大小, T=序列长度, C=d_model

        qkv = self.qkv_proj(x)                          # 投影：(B, T, 3C)
        q, k, v = qkv.split(self.d_model, dim=-1)       # 切成三份，每份 (B, T, C)

        # reshape 成多头格式：(B, T, C) → (B, T, n_head, head_dim) → (B, n_head, T, head_dim)
        # 类比：把一个长数组拆成 n_head 个短数组，每个头独立处理
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # 创建因果遮蔽：下三角矩阵
        # tril = lower triangle，类似 CSS 的 overflow: hidden（只显示上半部分）
        # [[1,0,0], [1,1,0], [1,1,1]] ← 1=可以看到，0=不能看到
        attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))

        attn_output = scaled_dot_product_attention(q, k, v, mask=attn_mask)   # 计算注意力
        # transpose + contiguous + view = 拼接多头的结果
        # 类比：Array.flatMap() 把 16 个头的结果合并回一个
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        y = self.out_proj(attn_output)                  # 最终的输出投影
        return y

# ============================================================================
# 【CausalSelfAttention_RoPE】带 RoPE 的因果自注意力 —— 实际使用的版本
# ============================================================================
class CausalSelfAttention_RoPE(nn.Module):
    """带旋转位置编码的多头因果自注意力"""
    def __init__(self, d_model: int, n_head: int, theta: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head               # 每个头的维度，比如 512/16=32

        self.qkv_proj = Linear(self.d_model, 3 * self.d_model)   # Q/K/V 一次投影
        self.out_proj = Linear(self.d_model, self.d_model)        # 输出投影

        # 创建 RoPE 实例，注意 d_k = head_dim（每个头独立做位置编码）
        self.rope = RoPE(theta=theta, d_k=self.head_dim)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None):
        B, T, C = x.size()

        qkv = self.qkv_proj(x)                          # (B, T, 3C)
        q, k, v = qkv.split(self.d_model, dim=-1)       # 各 (B, T, C)

        # 重塑为多头格式
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # (B, H, T, D)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # 准备位置信息，确保形状正确
        if token_positions is None:
            token_positions = torch.arange(T, device=x.device).unsqueeze(0)   # (1, T)
        elif token_positions.ndim == 1:
            token_positions = token_positions.unsqueeze(0)                     # (T,) → (1, T)

        # 对 Q 和 K 施加旋转位置编码（V 不需要！）
        q = self.rope(q, token_positions)                # (B, H, T, D) — 旋转后的 Query
        k = self.rope(k, token_positions)                # (B, H, T, D) — 旋转后的 Key

        # 因果遮蔽
        attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))

        attn_output = scaled_dot_product_attention(q, k, v, mask=attn_mask)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)   # 合并多头
        y = self.out_proj(attn_output)
        return y

# ============================================================================
# 【Block】Transformer 块 —— 类比：一个 React 组件的 render 函数
# 每个组件做两件事：1. 组件间通信（Attention） 2. 自身数据处理（SwiGLU）
# ============================================================================
class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, theta: float = 10000.0):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)               # 注意力前的归一化
        self.attn = CausalSelfAttention_RoPE(d_model, n_head, theta)   # 注意力层
        self.ffn_norm = RMSNorm(d_model)                # 前馈前的归一化
        self.ffn = SwiGLU(d_model, d_ff)                # 前馈网络

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # Pre-Norm 残差连接：x = x + sublayer(norm(x))
        # 类比 React：const newState = { ...prevState, ...attention(normalize(prevState)) }
        # 残差连接（x + ...）保证原始信息不会丢失，类似 CSS 的 z-index 叠加
        x = x + self.attn(self.attn_norm(x), token_positions=token_positions)   # 第1步：组件间通信
        x = x + self.ffn(self.ffn_norm(x))              # 第2步：自身数据处理
        return x

# ============================================================================
# 【Transformer】完整的 Transformer 模型 —— 类比：组件树
# 多层 Block 嵌套，就像 <App><Layout><Page><Component /></Page></Layout></App>
# ============================================================================
class Transformer(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, theta: float, vocab_size: int, context_length: int, num_layers: int):
        super().__init__()
        # nn.ModuleList 类比 React 的 children 数组：{this.props.children.map(...)}
        self.layers = nn.ModuleList([
            Block(d_model, n_head, d_ff, theta)         # 每一层是一个 Block 组件
            for _ in range(num_layers)                   # 堆叠 num_layers 层（默认 4 层）
        ])
        self.norm = RMSNorm(d_model)                    # 最终归一化
        self.context_length = context_length             # 最大序列长度
        self.embedding = Embedding(vocab_size, d_model)  # 词嵌入层：token ID → 向量
        self.lm_head = Linear(d_model, vocab_size)       # 语言模型头：向量 → 词表打分

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        B, T = x.shape                                   # B=batch, T=序列长度
        assert T <= self.context_length, f"Cannot forward sequence of length {T}, context length is only {self.context_length}"

        x = self.embedding(x)                            # token ID → 嵌入向量，(B, T) → (B, T, d_model)
        for layer in self.layers:                         # 逐层处理，类比组件树的冒泡
            x = layer(x, token_positions=token_positions)
        x = self.norm(x)                                 # 最终归一化
        logits = self.lm_head(x)                         # 映射回词表空间：(B, T, d_model) → (B, T, vocab_size)
        return logits                                    # logits 类比：每个位置对词表所有 token 的"投票分数"
