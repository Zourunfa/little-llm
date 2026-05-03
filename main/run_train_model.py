"""主脚本：在用户提供的数据上训练 Transformer 语言模型。
类比：这就是 package.json 的 scripts.start —— 项目的启动入口
"""

import os                                              # 文件系统操作，类似 Node.js 的 fs
import time                                            # 计时器，类似 JS 的 performance.now()
import math                                            # 数学函数
import argparse                                        # 命令行参数解析，类似前端 CLI 工具的 yargs/commander
import torch                                           # PyTorch
import numpy as np                                     # 数值计算
import csv                                             # CSV 文件读写
import wandb                                           # Weights & Biases：训练过程可视化工具，类似前端的热力图/性能监控

from tokenizer_optimized import Tokenizer              # 导入分词器，类比：import { tokenizer } from './tokenizer'
from train_model import (                               # 导入训练工具函数
    cross_entropy, AdamW, lr_cosine_schedule,
    gradient_clipping, get_batch, save_checkpoint, load_checkpoint
)
from model import Transformer as Model                  # 导入模型，用别名 Model
from model import softmax                               # 导入 softmax 函数

# ---- 设备选择（类比：检测浏览器支持哪些 API） ----
device = "cpu"                                          # 默认用 CPU
if torch.cuda.is_available():                           # 检测 NVIDIA GPU
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():   # 检测 Apple Silicon GPU
    device = "mps"
print(f"using device: {device}")

# ============================================================================
# 【parse_args】解析命令行参数
# 类比：前端 CLI 工具的配置项，类似 vite.config.js 的参数
# ============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train a model on user-provided data")

    # ---- 数据路径参数 ----
    parser.add_argument('--train_data', type=str, required=True)    # 训练数据文件路径
    parser.add_argument('--val_data', type=str, required=True)      # 验证数据文件路径
    parser.add_argument('--tokenizer_vocab', type=str, required=True)   # 分词器词表文件
    parser.add_argument('--tokenizer_merges', type=str, required=True)  # 分词器合并规则文件
    parser.add_argument('--out_dir', type=str, default='out')       # 输出目录

    # ---- 训练超参数 ----
    parser.add_argument('--batch_size', type=int, default=32)       # 每次训练取多少条数据
    parser.add_argument('--max_iters', type=int, default=5000)      # 总共训练多少步
    parser.add_argument('--eval_interval', type=int, default=500)   # 每多少步评估一次
    parser.add_argument('--eval_iters', type=int, default=200)      # 每次评估算多少步的平均 loss
    parser.add_argument('--log_interval', type=int, default=10)     # 每多少步打印一次日志

    # ---- 模型架构参数 ----
    parser.add_argument('--vocab_size', type=int, required=True)    # 词表大小，必须和分词器匹配
    parser.add_argument('--context_length', type=int, default=256)  # 上下文窗口长度
    parser.add_argument('--n_head', type=int, default=8)            # 注意力头数
    parser.add_argument('--theta', type=float, default=10000)       # RoPE 的基频
    parser.add_argument('--n_layers', type=int, default=6)          # Transformer 层数
    parser.add_argument('--d_model', type=int, default=512)         # 隐藏维度
    parser.add_argument('--d_ff', type=int, default=1344)           # 前馈网络中间维度

    # ---- 优化器参数 ----
    parser.add_argument('--weight_decay', type=float, default=1e-1) # 权重衰减
    parser.add_argument('--max_norm', type=float, default=1.0)      # 梯度裁剪阈值

    # ---- 学习率调度参数 ----
    parser.add_argument('--max_lr', type=float, default=6e-4)       # 最大学习率
    parser.add_argument('--min_lr', type=float, default=6e-5)       # 最小学习率
    parser.add_argument('--warmup_iters', type=int, default=500)    # 预热步数
    parser.add_argument('--lr_decay_iters', type=int, default=5000) # 衰减总步数

    # ---- 其他 ----
    parser.add_argument('--use_wandb', action='store_true')         # 是否使用 WandB 日志
    parser.add_argument('--resume', type=str, default=None)         # 从哪个检查点恢复

    return parser.parse_args()

# ============================================================================
# 【init_tokenizer】初始化分词器
# 类比：加载 i18n 的翻译文件
# ============================================================================
def init_tokenizer(vocab_file, merge_file, special_tokens=["<|endoftext|>"]):
    global tokenizer                                    # global 类比 JS 的 window.tokenizer
    tokenizer = Tokenizer.from_files(vocab_file, merge_file, special_tokens)

# ============================================================================
# 【estimate_loss】评估损失
# 类比：跑一次完整的测试套件，算平均分
# ============================================================================
@torch.no_grad()                                        # 不计算梯度（评估阶段不需要反向传播）
def estimate_loss(model, data, batch_size, context_length, device, eval_iters):
    model.eval()                                        # 切换到评估模式，类比 React 的 production build
    losses = torch.zeros(eval_iters)                    # 预分配数组，类比 new Array(n)
    for k in range(eval_iters):                         # 多次采样取平均（更稳定）
        X, Y = get_batch(data, batch_size, context_length, device)
        logits = model(X)                               # 前向传播：模型预测
        loss = cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1))   # 计算损失
        losses[k] = loss.item()                         # .item() 把张量转成 Python 数字
    model.train()                                       # 切回训练模式
    return losses.mean()                                # 返回平均损失

# ============================================================================
# 【generate】文本生成函数
# 类比：VS Code Copilot 的自动补全——给一段上下文，逐字生成后面的内容
# ============================================================================
@torch.no_grad()
def generate(model, tokenizer, context, max_new_tokens, temperature=1.0, top_p=0.9, eos_id=None, context_length=256, device=None):
    model.eval()

    # 把输入文本编码成 token ID 序列
    # unsqueeze(0) 加一个 batch 维度，因为模型期望输入是 (batch, seq_len)
    # 类比 JS：把字符串变成 [tokenId1, tokenId2, ...] 再包一层 [[...]]
    idx = torch.tensor(tokenizer.encode(context), dtype=torch.long, device=device).unsqueeze(0)
    generated_tokens = []

    # 逐个 token 生成，类比 JS 的 for 循环拼接字符串
    for _ in range(max_new_tokens):
        # 如果序列超过模型的最大上下文长度，截掉开头部分（只保留最后 context_length 个 token）
        # 类比：聊天窗口太长时，只保留最近的消息
        idx_cond = idx if idx.size(1) <= context_length else idx[:, -context_length:]

        logits = model(idx_cond)                        # 前向传播：(1, T) → (1, T, vocab_size)
        logits = logits[:, -1, :]                       # 只取最后一个位置的预测，(1, vocab_size)

        # ---- 温度缩放 ----
        # logits / temperature
        # temperature < 1：放大差异，输出更确定（类似搜索引擎的精确模式）
        # temperature > 1：缩小差异，输出更随机（类似头脑风暴模式）
        logits = logits / max(temperature, 1e-5)

        # ---- Top-p（核采样）过滤 ----
        # 类比：搜索引擎只返回前 90% 相关的结果，忽略后面不相关的
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)   # 按分数降序排列
            cumulative_probs = torch.cumsum(softmax(sorted_logits, dim=-1), dim=-1)        # 计算累积概率

            # 标记累积概率超过 top_p 的位置（这些 token 概率太低，要移除）
            # 右移一位：保证至少保留概率最高的那个 token
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0       # 第一个（概率最高的）永远保留

            # 把被移除的 token 的分数设为 -∞（softmax 后变成 0）
            for b in range(logits.size(0)):
                indices_to_remove = sorted_indices[b][sorted_indices_to_remove[b]]
                logits[b, indices_to_remove] = -float('Inf')

        # softmax 得到概率分布，然后按概率随机采样一个 token
        # multinomial 类比：从一个加权抽奖箱里抽一个球
        probs = softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)   # 随机采样，(1, 1)
        generated_tokens.append(idx_next.item())              # 记录生成的 token

        # 把新 token 拼接到序列末尾
        # 类比：chatMessages.push(newMessage)
        idx = torch.cat((idx, idx_next), dim=1)

        # 如果生成了结束符（EOS），提前停止
        # 类比：读到句号就停止生成
        if eos_id is not None and (idx_next.item() == eos_id):
            break

    # 解码回文本，返回 (完整句子, 仅新生成的部分)
    return tokenizer.decode(idx[0].tolist()), tokenizer.decode(generated_tokens)

# ============================================================================
# 【main】主函数 —— 整个训练的入口
# 类比：React 的 ReactDOM.render(<App />, root)
# ============================================================================
def main():
    args = parse_args()                                 # 解析命令行参数
    os.makedirs(args.out_dir, exist_ok=True)            # 创建输出目录，exist_ok=True 表示已存在不报错

    # 打印训练配置（类比：启动时打印环境变量）
    print("="*20 + " Training Configurations " + "="*20)
    for arg in vars(args):                              # vars(args) 把参数对象转成字典
        print(f"{arg:20}: {getattr(args, arg)}")        # getattr 类似 JS 的 obj[key]
    print("="*65)

    # 创建 CSV 日志文件，记录训练指标
    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    with open(metrics_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["iter", "train_loss", "val_loss", "lr"])   # CSV 表头

    # 初始化分词器
    if tokenizer is None:
        init_tokenizer(args.tokenizer_vocab, args.tokenizer_merges)

    # ---- 加载训练数据 ----
    # np.memmap：内存映射文件，不一次性加载全部数据到内存
    # 类比：前端的虚拟滚动/懒加载——只渲染可见区域的数据
    # dtype=np.uint16：每个 token ID 用 16 位无符号整数存储（最大 65535）
    train_data = np.memmap(args.train_data, dtype=np.uint16, mode='r')
    val_data = np.memmap(args.val_data, dtype=np.uint16, mode='r')

    # ---- 创建模型和优化器 ----
    model = Model(
        d_model=args.d_model, n_head=args.n_head, d_ff=args.d_ff,
        theta=args.theta, vocab_size=args.vocab_size,
        context_length=args.context_length, num_layers=args.n_layers,
    ).to(device)                                        # .to(device) 把模型搬到 GPU 上

    optimizer = AdamW(model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay)

    # ---- 检查点恢复（类比：git checkout 某个 commit） ----
    start_iter = 0
    if args.resume:
        start_iter = load_checkpoint(args.resume, model, optimizer)
        print(f"Resuming from iteration {start_iter}")

    # ---- 初始化 WandB（可选的训练可视化工具） ----
    if args.use_wandb:
        wandb.init(project="training-260114-orig", config=args)

    # ============================================================================
    # 主训练循环 —— 类比：开发 → 测试 → 修复 → 再测试（循环 4200 次）
    # ============================================================================
    X, Y = get_batch(train_data, args.batch_size, args.context_length, device)   # 获取第一个 batch
    t0 = time.time()                                    # 记录开始时间

    for it in range(start_iter, args.max_iters):

        # ---- 1. 更新学习率（余弦调度） ----
        lr = lr_cosine_schedule(it, args.max_lr, args.min_lr, args.warmup_iters, args.lr_decay_iters)
        for param_group in optimizer.param_groups:      # 手动覆盖优化器的学习率
            param_group['lr'] = lr

        # ---- 2. 周期性评估（类比：每 100 次 commit 跑一次完整测试套件） ----
        last_step = (it == args.max_iters - 1)          # 是否是最后一步
        if (it % args.eval_interval == 0) or last_step:
            train_loss = estimate_loss(model, train_data, args.batch_size, args.context_length, device, args.eval_iters)
            val_loss = estimate_loss(model, val_data, args.batch_size, args.context_length, device, args.eval_iters)
            print(f"Iter {it}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, lr {lr:.2e}")

            if args.use_wandb:                           # 记录到 WandB
                wandb.log({"iter": it, "train/loss": train_loss, "val/loss": val_loss, "lr": lr})

            with open(metrics_path, 'a', newline='') as f:   # 写入 CSV
                writer = csv.writer(f)
                writer.writerow([it,
                    train_loss.item() if torch.is_tensor(train_loss) else train_loss,
                    val_loss.item() if torch.is_tensor(val_loss) else val_loss,
                    lr])

        # ---- 3. 周期性生成文本 & 保存检查点（类比：定期截图发到群里） ----
        if (it % (args.eval_interval * 10) == 0 and it > 0) or last_step:
            context = "Hello, I'm a language model, "
            full_sentence, new_tokens = generate(
                model, tokenizer=tokenizer, context=context,
                max_new_tokens=100, temperature=1.0, top_p=0.9,
                eos_id=tokenizer.special_token_to_id.get("<|endoftext|>"),
                context_length=args.context_length, device=device
            )
            print(f"[Generated at iter {it}]: {full_sentence}")

            ckpt_path = os.path.join(args.out_dir, f"ckpt_iter_{it}.pt")
            save_checkpoint(model, optimizer, it, ckpt_path)   # 保存快照（git commit）

        # ---- 4. 核心训练步骤（类比：看效果 → 和设计稿对比 → 修代码 → 提交） ----
        logits = model(X)                               # 前向传播：模型预测（在浏览器看效果）
        loss = cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1))   # 计算 loss（和设计稿对比）
        optimizer.zero_grad(set_to_none=True)           # 清空梯度（set_to_none=True 更省内存）
        loss.backward()                                 # 反向传播：计算梯度（分析哪里不对）
        grad_norm = gradient_clipping(model.parameters(), args.max_norm)     # 梯度裁剪（别改太猛）
        optimizer.step()                                # 更新参数（提交修改）

        # ---- 5. 预取下一个 batch ----
        X, Y = get_batch(train_data, args.batch_size, args.context_length, device)

        # ---- 6. 打印训练进度 ----
        if it % args.log_interval == 0:
            t1 = time.time()
            dt = t1 - t0                                # 这一步花了多少时间
            t0 = t1                                     # 重置计时器
            print(f"iter {it}: loss {loss.item():.4f}, time {dt*1000:.2f}ms, grad_norm {grad_norm:.4f}")

# ---- 启动入口 ----
if __name__ == "__main__":                              # 类比 JS 的 if (require.main === module)
    main()
