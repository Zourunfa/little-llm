import torch                                          # PyTorch 张量库
import numpy as np                                     # 数值计算库，类似 JS 的数学工具库
import math                                            # Python 内置数学库
import os                                              # 操作系统接口，类似 Node.js 的 fs/path 模块
from typing import Optional, Callable, Iterable, BinaryIO, IO   # 类型注解，类似 TypeScript 的类型声明

# ============================================================================
# 【cross_entropy】交叉熵损失函数
# 类比：测试断言的打分系统——预测对了分数低（好），错了分数高（差）
# 就像 Jest 的 expect(received).toBe(expected)，但不是 pass/fail，而是一个连续的分数
# ============================================================================
def cross_entropy(o_i, y_i):
    """
    o_i: 模型预测的 logits（原始分数），形状 (..., vocab_size)
         类比：每个候选答案的"投票分数"
    y_i: 正确答案的索引，形状 (...)
         类比：expected 的那个选项编号
    """
    # 【数值稳定性】减去最大值，防止 exp(大数) 溢出为 Infinity
    # 类比 JS：arr.map(x => x - Math.max(...arr))
    # keepdim=True 保持维度，就像 JS 的 reduce 不做 flat
    o_i = o_i - o_i.max(dim=-1, keepdim=True).values

    # gather：从 o_i 的最后一维中，按 y_i 的索引取出对应的分数
    # 类比 JS：const correctScore = predictions.map((row, i) => row[answer[i]])
    # unsqueeze(-1) 给 y_i 加一个维度，让形状对齐；squeeze(-1) 算完再减掉
    o_y = o_i.gather(dim=-1, index=y_i.unsqueeze(-1)).squeeze(-1)

    # logsumexp = log(Σ exp(o))，即所有分数的指数求和再取对数
    # 这就是 softmax 的分母部分
    logsumexp = torch.log(torch.exp(o_i).sum(dim=-1))

    # 交叉熵 = -正确答案的分数 + 所有分数的归一化项
    # 直觉：如果正确答案分数很高（相比其他答案），CE 就很低（好）
    ce = -o_y + logsumexp                                # 形状：(...)
    ce = ce.mean()                                       # 对所有样本求平均，得到一个标量
    return ce

# ============================================================================
# 【AdamW】优化器 —— 类比：智能的热重载系统（自动帮你调代码）
# 比普通 Adam 好的地方：权重衰减和梯度更新是"解耦"的（分开做的）
# 就像 CSS 调试时，布局调整和颜色调整互不影响
# ============================================================================
class AdamW(torch.optim.AdamW):                         # 继承 PyTorch 的 AdamW 基类
    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        # params: 模型的所有可训练参数（权重），类比 React 的 state
        # lr: 学习率（learning rate），类比每次修改代码的幅度大小
        # betas: 动量参数，控制"历史调整方向"的权重
        # eps: 极小值，防止除以 0
        # weight_decay: 权重衰减系数，防止参数值过大（L2 正则化）
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    @torch.no_grad()                                     # 不计算梯度——参数更新本身不需要求导
    def step(self, closure: Optional[Callable] = None):  # closure 类比回调函数
        loss = None
        if closure is not None:                          # 如果传了闭包，先执行它（有些优化器需要）
            with torch.enable_grad():
                loss = closure()

        # param_groups: 参数组，可以有不同组用不同配置
        # 类比：前端可能有多个组件，每个组件有自己的 state 配置
        for group in self.param_groups:
            alpha = group['lr']                          # 学习率
            beta1, beta2 = group['betas']                # 动量参数
            eps = group['eps']                           # 极小值
            lambda_ = group['weight_decay']              # 权重衰减

            # 遍历组内的每个参数张量
            # 类比：遍历 state 里的每个字段
            for theta in group['params']:
                if theta.grad is None:                    # 如果这个参数没有梯度（没被用到），跳过
                    continue

                grad = theta.grad.data                   # 梯度：告诉我们"该往哪个方向调"
                state = self.state[theta]                # 优化器为每个参数维护的状态

                # 首次遇到这个参数时，初始化状态
                if len(state) == 0:
                    state['step'] = 0                    # 步数计数器
                    state['m'] = torch.zeros_like(theta.data)   # 一阶矩（梯度的移动平均），类比"速度"
                    state['v'] = torch.zeros_like(theta.data)   # 二阶矩（梯度平方的移动平均），类比"加速度"

                m, v = state['m'], state['v']
                state['step'] += 1
                t = state['step']                        # 当前步数

                # ---- 更新一阶矩（动量） ----
                # m = β₁ × m + (1 - β₁) × grad
                # 类比：平滑移动平均。不只是看当前梯度，还要看历史趋势
                # mul_ 是原地乘法（带下划线 = in-place），类比 JS 的 arr *= val
                m.mul_(beta1).add_(grad, alpha=1 - beta1)

                # ---- 更新二阶矩（梯度平方的移动平均） ----
                # v = β₂ × v + (1 - β₂) × grad²
                # 类比：记录梯度大小的历史趋势（不考虑方向）
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # ---- 偏差校正 ----
                # 因为 m 和 v 初始为 0，前几步会偏向 0
                # 除以 (1 - β^t) 来补偿这个偏差
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                alpha_t = alpha * math.sqrt(bias_correction2) / bias_correction1

                # ---- 参数更新 ----
                # θ = θ - α_t × m / (√v + ε)
                # 类比：沿着梯度方向走一步，步长由学习率和历史梯度共同决定
                denom = v.sqrt().add_(eps)               # √v + ε，防止除以 0
                theta.addcdiv_(m, denom, value=-alpha_t) # θ -= α_t × (m / denom)

                # ---- 权重衰减（AdamW 的核心：解耦的） ----
                # θ = θ × (1 - α × λ)
                # 类比：每次更新后稍微缩小参数值，防止某个参数过大
                # 和 Adam 不同：Adam 把衰减混入梯度里，AdamW 独立做
                if lambda_ != 0:
                    theta.mul_(1 - alpha * lambda_)

        return loss

# ============================================================================
# 【lr_cosine_schedule】余弦学习率调度
# 类比：渐进式重构策略——开始大胆改，慢慢变小，最后微调
#
# lr 曲线：
#     ╱‾‾‾╲
#    ╱     ╲
#   ╱       ╲___________
#  ╱
# 0  T_w         T_c
# ============================================================================
def lr_cosine_schedule(t, alpha_max, alpha_min, T_w, T_c):
    """
    t: 当前步数，类比当前迭代次数
    alpha_max: 最大学习率，类比"大胆改代码"
    alpha_min: 最小学习率，类比"小心翼翼微调"
    T_w: 预热步数（warmup），类比"先试探性地改几步"
    T_c: 余弦退火总步数，类比"从大胆到微调的总周期"
    """
    if t < T_w:
        # 阶段1：线性预热
        # 学习率从 0 线性增长到 alpha_max
        # 类比：刚入职的前几天，先熟悉代码，别一上来就大改
        alpha_t = alpha_max * t / T_w
    elif t >= T_w and t <= T_c:
        # 阶段2：余弦退火
        # 学习率按余弦曲线从 alpha_max 平滑降到 alpha_min
        # 余弦曲线类比：像 CSS 的 ease-in-out，开始慢、中间快、结束慢
        temp = math.pi * (t - T_w) / (T_c - T_w)       # 角度从 0 到 π
        alpha_t = alpha_min + 1/2 * (1 + math.cos(temp)) * (alpha_max - alpha_min)
    elif t > T_c:
        # 阶段3：保持最小学习率
        # 类比：项目后期只做微小的 bug fix
        alpha_t = alpha_min

    return alpha_t

# ============================================================================
# 【gradient_clipping】梯度裁剪
# 类比：PR review 时说"这次改动太多了，先改小一点"
# 防止某一步梯度爆炸（改动太猛），导致训练崩溃
# ============================================================================
def gradient_clipping(params: Iterable[torch.nn.Parameter], max_norm: float, eps: float=1e-6):
    # 收集所有有梯度的参数，展平后拼接成一个长向量
    # 类比：把所有 git diff 的改动收集到一个列表里
    grads = [p.grad.detach().flatten() for p in params if p.grad is not None]
    if len(grads) == 0:                                 # 没有梯度就返回
        return

    g = torch.cat(grads)                                # 拼接所有梯度，类比：git diff --stat 的总量

    g_norm = torch.linalg.norm(g)                       # 计算 L2 范数（向量的"长度"）
                                                        # 类比：所有改动加起来的"总幅度"

    if g_norm >= max_norm:                              # 如果总幅度超过阈值
        clip_coef = max_norm / (g_norm + eps)           # 计算缩放系数：让范数恰好等于 max_norm
        for p in params:
            if p.grad is not None:
                p.grad.detach().mul_(clip_coef)         # 原地缩放所有梯度
                                                         # 类比：等比缩小所有改动，保持方向不变

    return g_norm                                       # 返回梯度范数，方便日志监控

# ============================================================================
# 【get_batch】获取一个训练批次
# 类比：从数据库里随机取 batch_size 条数据
# 使用 np.memmap（内存映射），类似前端的虚拟列表（只渲染可见区域的 DOM）
# ============================================================================
def get_batch(data, batch_size, context_length, device):
    """
    data: 整个训练数据（np.memmap 格式，按需从磁盘加载）
    batch_size: 一次取多少条数据，类比 SQL 的 LIMIT
    context_length: 每条数据的长度，类比 SQL 查询的每行字段数
    device: 计算设备（CPU/GPU/MPS）
    """
    # 随机生成 batch_size 个起始位置
    # 类比：从总数据中随机抽 batch_size 个下标
    ix = torch.randint(0, len(data) - context_length, (batch_size,))

    # 从每个起始位置切 context_length 长度的数据
    # x = data[i:i+T]，y = data[i+1:i+T+1]（y 比 x 往后偏移一位）
    # 类比：x = "The cat sa"，y = "he cat sat"（错开一位，用于预测下一个词）
    # np.memmap 的神奇之处：只有被切片访问到的部分才会从磁盘加载到内存
    x_list = [data[i : i + context_length].astype(np.int64) for i in ix]
    y_list = [data[i + 1 : i + context_length + 1].astype(np.int64) for i in ix]

    # 把列表堆叠成张量并放到计算设备上
    # np.stack 类比 JS 的 [[1,2],[3,4]] → 2D array
    # .to(device) 类比：把数据从内存搬到 GPU 显存
    x = torch.from_numpy(np.stack(x_list)).to(device)
    y = torch.from_numpy(np.stack(y_list)).to(device)

    return x.to(device), y.to(device)

# ============================================================================
# 【save_checkpoint / load_checkpoint】保存/加载检查点
# 类比：git commit / git checkout —— 保存代码快照，随时可以回滚
# ============================================================================
def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int,
                    out: str | os.PathLike | BinaryIO | IO[bytes]):
    # 收集所有需要保存的状态
    obj = {
        'model': model.state_dict(),                    # 模型参数，类比：所有组件的 state 快照
        'optimizer': optimizer.state_dict(),             # 优化器状态（动量等），类比：调试器的状态
        'iteration': iteration,                          # 当前训练到第几步
    }
    torch.save(obj, out)                                # 序列化保存，类比 JSON.stringify + fs.writeFile

def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes],
                    model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    obj = torch.load(src)                               # 反序列化，类比 JSON.parse + fs.readFile
    model.load_state_dict(obj['model'])                  # 恢复模型参数，类比：还原所有组件的 state
    optimizer.load_state_dict(obj['optimizer'])           # 恢复优化器状态
    return obj['iteration']                              # 返回当时训练到第几步
