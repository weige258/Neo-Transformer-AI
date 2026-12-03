"""极简训练与生成入口

对外接口（train_dataset.py / train_web.py / chat.py / test.py 依赖）：
    model, optimizer, save_checkpoint, train(ask, think, answer, history_context), generation(...)
"""

from __future__ import annotations

import gc
import math
import os
import re
import threading
import unicodedata
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from config import CONFIG
from model import MainModel
from record import record_loss
from tokenizer import TextTokenizer

# ── 终端颜色（生成时思维链蓝色、回答绿色）──
if os.name == "nt":
    os.system("")  # 启用 Windows 控制台的 ANSI 转义序列
BLUE = "\033[94m"
GREEN = "\033[92m"
RESET = "\033[0m"

# ── 运行环境 ──
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
autocast_device = "cuda" if device.type == "cuda" else "cpu"
use_amp = bool(CONFIG.get("use_amp", True)) and device.type == "cuda"
amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

loss_func = torch.nn.CrossEntropyLoss()

# ── 真实显存不足异常类型（旧版 torch 无 OutOfMemoryError 时退回 RuntimeError）
_CUDA_OOM: type = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)

# ── 显存硬上限（防止 WDDM 把显存溢出到系统内存）──
# Windows 下分配器允许「超额」分配：6GB 卡实测 reserved 能涨到 6.09GB，
# 多出的部分落到系统内存（共享显存），任务管理器表现为「内存 96%、GPU 占用 0%」。
# 随后 cudaMalloc 在驱动层失败，抛出的是「CUDA error: out of memory」这种
# 异步粘性错误——它不是 OutOfMemoryError，窗口收缩与重试逻辑完全失效，
# 每个样本都瞬间 OOM，训练进入无限空转。
# 设定分数上限后，超限会在 PyTorch 层变成可恢复的 OutOfMemoryError（实测
# empty_cache 后 reserved 归零、上下文仍可用），既能被 OOM 处理逻辑接住，
# 也不会再吃掉系统内存。
_GPU_MEM_FRACTION = float(CONFIG.get("gpu_mem_fraction", 0.85))
if device.type == "cuda" and _GPU_MEM_FRACTION > 0:
    try:
        torch.cuda.set_per_process_memory_fraction(_GPU_MEM_FRACTION)
    except Exception:
        pass


def gpu_mem_cap_bytes() -> int:
    """本进程可用的显存上限（字节）；非 CUDA 环境返回 0"""
    if device.type != "cuda" or _GPU_MEM_FRACTION <= 0:
        return 0
    try:
        return int(torch.cuda.mem_get_info()[1] * _GPU_MEM_FRACTION)
    except Exception:
        return 0


def is_oom_error(exc: BaseException) -> bool:
    """判断是否显存不足错误（含驱动层抛出的普通 RuntimeError）

    驱动层分配失败的消息形如「CUDA error: out of memory」，类型只是
    RuntimeError，不会被 except _CUDA_OOM 捕获，因此必须按消息一并识别，
    否则窗口收缩与重试不会触发，样本会被反复丢弃。
    """
    if isinstance(exc, _CUDA_OOM):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "outofmemory" in text


def release_memory() -> None:
    """释放主机内存与显存分配器缓存，供 OOM 恢复使用"""
    gc.collect()
    if device.type == "cuda":
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

# ── 协作式中断（供 Ctrl+C / 外部调用方请求停止）──
# 单次 train() 可能包含多个分块、耗时数秒，若只在主循环顶部检查退出标志，
# 用户按下 Ctrl+C 后要等整个样本训完才生效。这里提供一个可由信号处理器
# 置位的标志，train() / generation() 在安全点检查它即可立即退出。
_ABORT_EVENT = threading.Event()


def request_abort() -> None:
    """请求中断当前训练/生成（在下一个安全点生效）"""
    _ABORT_EVENT.set()


def clear_abort() -> None:
    """清除中断请求，用于恢复训练"""
    _ABORT_EVENT.clear()


def abort_requested() -> bool:
    """是否已请求中断"""
    return _ABORT_EVENT.is_set()

# ── 特殊 token 训练信号强化 ──
# 结束类 token 是「何时收束」的唯一信号，但每个样本里只出现 1 次，
# 在几百 token 的样本中只占不到 1% 的梯度，几乎被正文淹没。
SPECIAL_TOKEN_LOSS_WEIGHT = float(CONFIG.get("special_token_loss_weight", 1.0))
_SPECIAL_LOSS_IDS = (
    TextTokenizer.END_GENERATION_TOKEN,
    TextTokenizer.THINK_END_TOKEN,
)

# ── 无标记强化学习（熵下限，RENT 式）──
ENTROPY_RL_ENABLED = bool(CONFIG.get("entropy_rl_enabled", False))
ENTROPY_RL_COEF = float(CONFIG.get("entropy_rl_coef", 0.05))
ENTROPY_RL_FLOOR = float(CONFIG.get("entropy_rl_floor", 0.5))


def _entropy_floor_penalty(logits: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """无标记 RL：只在熵低于下限时施加惩罚，防止分布塌缩

    旧实现无条件压低「熵最高的那部分 token」，实测把生成期熵压到 0.008
    （ln60000=11），峰值 token 独占、其余 token（含 END / THINK_END）的
    相对概率被压到 1e-7 量级——模型再也「给不出」结束符的概率，于是无限
    生成停不下来。塌缩本身就是收不住的直接成因，所以这里反转目标：
    正常分布（熵 >= floor）不产生任何梯度，只有塌缩时才把熵推回下限。
    分块计算以控制显存。
    """
    entropies = []
    for start in range(0, logits.size(0), chunk):
        log_probs = F.log_softmax(logits[start:start + chunk].float(), dim=-1)
        entropies.append(-(log_probs.exp() * log_probs).sum(dim=-1))
    entropy = torch.cat(entropies) if len(entropies) > 1 else entropies[0]
    return torch.relu(ENTROPY_RL_FLOOR - entropy).mean()


# ── 长上下文自动压缩（字符级冗余消减）──
PROMPT_COMPRESS_ENABLED = bool(CONFIG.get("prompt_compress_enabled", False))
PROMPT_COMPRESS_MIN_LEN = int(CONFIG.get("prompt_compress_min_len", 512))

_SPACE_RUN = re.compile(r"[ \t\u3000\xa0]{2,}")
_NEWLINE_RUN = re.compile(r"\n{3,}")


def _compress_long_text(text: Optional[str]) -> Optional[str]:
    """自动检测长文本并做无损语义的冗余消减（仅折叠空白与重复行）

    字符级 tokenizer 下，爬取数据里连续空白与重复行会占据大量 token，
    这里只做不影响语义的压缩；短文本直接原样返回。
    """
    if not PROMPT_COMPRESS_ENABLED or not text or len(text) <= PROMPT_COMPRESS_MIN_LEN:
        return text
    text = _SPACE_RUN.sub(" ", text)
    text = _NEWLINE_RUN.sub("\n\n", text)
    lines: List[str] = []
    prev: Optional[str] = None
    for line in text.split("\n"):
        if line.strip() and line == prev:
            continue
        lines.append(line)
        prev = line
    return "\n".join(lines)


def _is_degenerate_repeat(ids: List[int]) -> bool:
    """自动检测生成是否陷入重复循环，用于提前终止以节省 token"""
    if not bool(CONFIG.get("gen_repeat_stop_enabled", False)):
        return False
    ngram = int(CONFIG.get("gen_repeat_ngram", 6))
    max_repeats = int(CONFIG.get("gen_repeat_max", 3))
    if ngram <= 1 or max_repeats <= 1 or len(ids) < ngram * max_repeats:
        return False
    tail = ids[-ngram:]
    count = 1
    for start in range(len(ids) - 2 * ngram, -1, -ngram):
        if ids[start:start + ngram] != tail:
            break
        count += 1
        if count >= max_repeats:
            return True
    return False

# ── 模型与优化器 ──
model = MainModel().to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=float(CONFIG.get("base_learning_rate", 3e-4)),
    weight_decay=float(CONFIG.get("weight_decay", 0.01)),
    betas=(float(CONFIG.get("adam_beta1", 0.9)), float(CONFIG.get("adam_beta2", 0.95))),
    eps=float(CONFIG.get("adam_eps", 1e-8)),
)

CHECKPOINT_PATH = "model.pth"
GRAD_ACCUM = max(1, int(CONFIG.get("gradient_accumulation_steps", 1)))
MAX_GRAD_NORM = float(CONFIG.get("max_grad_norm", 1.0))
GRAD_SKIP_THRESHOLD = float(CONFIG.get("grad_skip_threshold", 1e4))

training_rounds = 0
optimizer_step_count = 0


def save_checkpoint(force: bool = False) -> None:
    """按 checkpoint_interval 保存，force=True 时立即保存（原子写入）"""
    interval = int(CONFIG.get("checkpoint_interval", 1000))
    if not force and (interval <= 0 or optimizer_step_count <= 0 or optimizer_step_count % interval != 0):
        return
    try:
        tmp_path = CHECKPOINT_PATH + ".tmp"
        torch.save({
            "model": model.state_dict(),
            "optimizer_step_count": optimizer_step_count,
            # 只存 Adam 的动量（exp_avg / exp_avg_sq），不存 param_groups：
            # 学习率等超参必须以 config.py 为唯一来源，否则改配置会被旧值静默覆盖。
            # 不存动量的话，每次重启都从零开始，首步等价于全幅 sign 更新，
            # 反复重启会把权重逐步踢出健康区间。
            "optimizer_state": optimizer.state_dict()["state"],
        }, tmp_path)
        os.replace(tmp_path, CHECKPOINT_PATH)
        print(f"[Checkpoint] saved at step {optimizer_step_count} -> {CHECKPOINT_PATH}", flush=True)
    except Exception as e:
        print(f"[Warning] failed to save checkpoint: {e}", flush=True)


def load_checkpoint() -> None:
    """只加载权重；训练与生成参数一律以 config.py 为准，不从权重文件恢复

    权重文件里只承载模型权重与步数计数。旧版本曾把 optimizer.state_dict()
    一并写入，其中的 param_groups 携带 lr / betas / eps / weight_decay，
    加载时会把 config.py 的配置静默覆盖，导致「改了配置却毫无效果」。
    因此这里显式不恢复优化器状态：学习率等超参的唯一来源是 CONFIG。
    """
    global optimizer_step_count
    if not os.path.exists(CHECKPOINT_PATH):
        return
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state)
        if isinstance(checkpoint, dict):
            optimizer_step_count = int(checkpoint.get("optimizer_step_count", 0))
        # 恢复 Adam 动量（仅 state，不含 param_groups），让重启后的更新量与连续训练一致
        if isinstance(checkpoint, dict) and checkpoint.get("optimizer_state"):
            try:
                opt_state = optimizer.state_dict()
                opt_state["state"] = checkpoint["optimizer_state"]
                optimizer.load_state_dict(opt_state)
                print("已恢复 Adam 动量，重启不再出现冷启动跳变", flush=True)
            except Exception as e:
                print(f"Warning: 恢复优化器动量失败，将以零动量继续: {e}", flush=True)
        lr = float(CONFIG.get("base_learning_rate", 3e-4))
        print(
            f"Loaded weights from {CHECKPOINT_PATH} (step {optimizer_step_count}) | "
            f"超参以 config.py 为准: lr={lr}",
            flush=True,
        )
    except Exception as e:
        print(f"Warning: cannot load {CHECKPOINT_PATH}: {e}", flush=True)
        print("Training from scratch; checkpoint will be overwritten on next save.", flush=True)


load_checkpoint()

print(f"Device: {device} | AMP: {use_amp} ({amp_dtype}) | params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)


def _build_train_sequence(segments: List[Tuple[torch.Tensor | int, bool]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """拼接训练序列，并生成「哪些位置参与 loss」的布尔掩码"""
    tokens: List[int] = []
    mask: List[bool] = []
    for item, compute_loss in segments:
        if isinstance(item, int):
            tokens.append(item)
            mask.append(compute_loss)
        else:
            ids = item.tolist()
            tokens.extend(ids)
            mask.extend([compute_loss] * len(ids))
    return (
        torch.tensor(tokens, dtype=torch.long),
        torch.tensor(mask, dtype=torch.bool),
    )


def _qa_segments(ask: str, think: Optional[str], answer: str, history_context: Optional[str]) -> List[Tuple[torch.Tensor | int, bool]]:
    """统一的对话训练格式：历史 → 问题 → 思维链 → 回答

    mask 规则：问题与历史不计算 loss，模型只学习「生成侧」内容。
    """
    ask_tensor = TextTokenizer.encode(_compress_long_text(ask))
    prefix: List[Tuple[torch.Tensor | int, bool]] = []
    if history_context and history_context.strip():
        prefix = [
            (TextTokenizer.START_GENERATION_TOKEN, False),
            (TextTokenizer.encode(_compress_long_text(history_context)), False),
            (TextTokenizer.END_GENERATION_TOKEN, False),
            (TextTokenizer.HISTORY_CONTEXT_START_TOKEN, False),
        ]
    segments: List[Tuple[torch.Tensor | int, bool]] = list(prefix)
    segments.append((ask_tensor, False))
    segments.append((TextTokenizer.START_GENERATION_TOKEN, True))
    segments.append((TextTokenizer.THINK_START_TOKEN, True))
    if think and think.strip():
        segments.append((TextTokenizer.encode(think), True))
    segments.append((TextTokenizer.THINK_END_TOKEN, True))

    # 回答 + END，END 只在整条样本末尾出现一次。不做任何切段或位置多样化：
    # 人为让 END 频繁出现在正文中间，模型会学成「见到句号/换行就可能收束」，
    # 从而在生成时提前早停，正是要避免的行为。
    segments.append((TextTokenizer.encode(answer), True))
    segments.append((TextTokenizer.END_GENERATION_TOKEN, True))
    return segments


_TRAIN_WINDOW_CACHE: Optional[int] = None
_TRAIN_WINDOW_AVAIL_BASE: Optional[int] = None
_TRAIN_WINDOW_SHRUNK: bool = False


def _auto_train_window() -> int:
    """按可用显存自动推导单块处理窗口（token 数），无固定长度上限

    显存由两部分共同决定，必须一起算，只看其中一项都会严重高估窗口：
      1) 注意力平方项：heads × L² × 8B（前向 + 反向保存）；
      2) 词表线性项：logits、其梯度、以及熵正则的 log_softmax 中间量，
         全部是 O(L × dict_size)，3550 token 时这一项才是大头。
    窗口只与「进程可支配的显存」有关，因此在进程内只推导一次并缓存：
    若每次调用都按 mem_get_info() 的瞬时空闲量重算，缓存分配器保留的显存
    会让窗口在训练中途静默塌缩（例如 3360 → 256），长文本被切成大量冷启动
    碎块，训练 loss 下降但生成长文本仍是噪声。
    例外：若可用显存显著增长（>25%），允许上调一次窗口，避免首次推导时
    显存恰好被其他分配占用而永久低估。
    """
    global _TRAIN_WINDOW_CACHE, _TRAIN_WINDOW_AVAIL_BASE, _TRAIN_WINDOW_SHRUNK
    fixed = int(CONFIG.get("train_window", 0))
    if fixed > 0:
        return fixed
    if not torch.cuda.is_available():
        _TRAIN_WINDOW_CACHE = 1024
        return _TRAIN_WINDOW_CACHE
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        _TRAIN_WINDOW_CACHE = 1024
        return _TRAIN_WINDOW_CACHE
    # free + reserved 才是进程可支配的稳定总量，不受分配器缓存波动影响
    available = free_bytes + torch.cuda.memory_reserved()
    # 显存分数上限才是真正的可用边界：WDDM 下 free+reserved 会超出物理显存
    # （分配器把多出的部分溢出到系统内存），按它推导窗口会得到偏大的值
    cap = gpu_mem_cap_bytes()
    if cap > 0:
        available = min(available, max(cap - torch.cuda.memory_allocated(), 0))
    if _TRAIN_WINDOW_CACHE is not None:
        # 一旦因真实 OOM 收缩过，窗口只降不升：否则后续显存暂时回升会把窗口
        # 又调大、再次撑爆，形成「OOM→收缩→放大→再 OOM」的抖动。
        if _TRAIN_WINDOW_SHRUNK:
            return _TRAIN_WINDOW_CACHE
        base = _TRAIN_WINDOW_AVAIL_BASE or 0
        # 可用显存没有显著增长时沿用缓存，避免窗口在训练中途塌缩；
        # 只有增长超过 25% 才重新推导，且只允许上调不允许下调。
        if base <= 0 or available < base * 1.25:
            return _TRAIN_WINDOW_CACHE
    heads = int(CONFIG["num_heads"])
    emb = int(CONFIG["emb_size"])
    ratio = float(CONFIG.get("train_mem_ratio", 0.75))
    vocab = int(CONFIG.get("dict_size", 60000))
    # 有效深度 = 物理层数 × 循环次数：每「层-次」都有独立的注意力与 FFN 激活，
    # 显存随 depth 线性增长。4 层 × 4 循环 = 16 次应用，若仍按 1 层的经验常数
    # 推导窗口，窗口会严重超配（实测 4×4 在 2870 窗口下 reserved 达总显存 100.8%，
    # 溢出到共享内存，整机卡死）。因此 per_sq 与 per_token 都必须乘上 depth。
    depth = max(1, int(CONFIG.get("num_blocks", 1)) * int(CONFIG.get("num_loops", 1)))
    # 词表线性项：logits 与其梯度各 2B（bf16），熵正则的 log_softmax 中间量约 12B
    per_token = vocab * (4 + (12 if ENTROPY_RL_ENABLED else 0))
    # 每层-次的 O(L) 激活系数由架构推导，而不是写死 14：
    #   attention 的 q/k/v/o 共 4 个 emb 宽张量；
    #   SwiGLU 的 gate/up 各 mlp_ratio·emb、乘积 mlp_ratio·emb、down 回 emb，
    #   合计 3·mlp_ratio + 1。SwiGLUFFN 里 hidden = emb_size × 3，故 mlp_ratio=3，
    #   总系数 = 4 + 3×3 + 1 = 14（与旧经验值一致，但随架构变化自动跟随）。
    mlp_ratio = 3
    act_per_emb = 4 + 3 * mlp_ratio + 1
    per_token += depth * act_per_emb * emb * 2
    # 固定开销由「参数量 × 每参数字节数」推导，而不是写死 0.7GB：
    # fp32 权重(4B) + Adam 一阶矩(4B) + 二阶矩(4B) + fp32 梯度(4B) ≈ 16B/参数，
    # 另加 CUDA context / 分配器开销。模型变大时窗口会自动收敛，不再超配。
    try:
        param_count = sum(p.numel() for p in model.parameters())
    except Exception:
        param_count = 0
    fixed_bytes = param_count * 16 + 0.2 * 1024 ** 3
    budget = max(available * ratio - fixed_bytes, 1.0)
    # 解 per_sq * L² + per_token * L = budget
    # 注意力矩阵按 heads × L × 2B 逐层-次保存，故 per_sq 同样随 depth 线性增长
    per_sq = max(heads * 2 * depth, 1)
    disc = float(per_token) ** 2 + 4 * per_sq * budget
    window = int((-per_token + disc ** 0.5) / (2 * per_sq))
    # 重新推导时只允许上调，绝不因瞬时波动下调
    window = max(256, window)
    if _TRAIN_WINDOW_CACHE is not None:
        window = max(window, _TRAIN_WINDOW_CACHE)
    _TRAIN_WINDOW_CACHE = window
    _TRAIN_WINDOW_AVAIL_BASE = available
    return _TRAIN_WINDOW_CACHE


def _chunk_sequence(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    window: int,
    overlap: int,
) -> List[Tuple[torch.Tensor, torch.Tensor, int]]:
    """把超长序列切成连续重叠块，覆盖全部 token（不丢弃任何内容）

    每块同时返回该块在原始序列中的起始位置，供训练时传入 pos_offset，
    保证 RoPE 位置与推理期绝对位置一致（否则各块都从 0 起算，同一位置会
    被不同内容反复覆盖，模型学成叠加态，生成即乱码）。
    """
    n = tokens.numel()
    if n <= window:
        return [(tokens, mask, 0)]
    step = max(1, window - overlap)
    chunks: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    start = 0
    while start < n:
        end = min(start + window, n)
        chunks.append((tokens[start:end], mask[start:end], start))
        if end >= n:
            break
        start += step
    return chunks


def _detach_cache(cache):
    """把跨块传递的 KV 缓存从计算图中摘下

    长文本切成多块训练时，把前一块的 KV 传给后一块可以让后一块「看见」
    前文（这正是推理期 KV 缓存的行为），训练与推理才对得上。但若让梯度
    沿缓存回传到前一块，激活会沿块数线性累积、显存直接翻倍，因此这里
    截断 BPTT，只做前向携带。
    """
    if cache is None:
        return None
    detached = []
    for pair in cache:
        if pair is None:
            detached.append(None)
        else:
            detached.append((pair[0].detach(), pair[1].detach()))
    return detached


def _masked_loss_slices(logits: torch.Tensor, tokens_gpu: torch.Tensor, target_mask: torch.Tensor):
    """把参与 loss 的位置压成连续切片视图，避免布尔索引产生整块拷贝

    对话样本的掩码几乎总是「前面一段 False、后面一整段 True」的连续区间，
    此时直接切片是零拷贝的视图；旧写法 logits[:-1][mask] 会实体化一份
    (N, dict_size) 张量（3550 token 时约 420MB）。只有掩码真的不连续时
    才退回布尔索引。
    """
    total = int(target_mask.sum().item())
    if total <= 0:
        return None, None
    if total == target_mask.numel():
        return logits[:-1], tokens_gpu[1:]
    idx = target_mask.nonzero().flatten()
    first = int(idx[0].item())
    last = int(idx[-1].item())
    if last - first + 1 == total:
        return logits[first:last + 1], tokens_gpu[first + 1:last + 2]
    return logits[:-1][target_mask], tokens_gpu[1:][target_mask]


def _token_loss_weights(target: torch.Tensor) -> Optional[torch.Tensor]:
    """为每个目标位置生成交叉熵权重，结束类 token 提权

    返回 None 表示不加权（权重为 1.0 时直接走原路径，零额外开销）。
    """
    if SPECIAL_TOKEN_LOSS_WEIGHT <= 1.0:
        return None
    weights = torch.ones_like(target, dtype=torch.float32)
    for token_id in _SPECIAL_LOSS_IDS:
        weights[target == token_id] = SPECIAL_TOKEN_LOSS_WEIGHT
    return weights


def _chunked_ce(
    pred: Optional[torch.Tensor],
    target: Optional[torch.Tensor],
    weights: Optional[torch.Tensor] = None,
    chunk: int = 1024,
    tail_pred: Optional[torch.Tensor] = None,
    tail_target: Optional[torch.Tensor] = None,
    tail_weight: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """分段计算交叉熵，返回 (反传用 loss, 记录用 loss)

    CrossEntropyLoss 内部要把 logits 升到 fp32 做 log_softmax，3550 token ×
    60000 词表 = 约 850MB 临时张量。按 1024 行分段后临时张量降到约 250MB，
    且数学上与整段一次计算完全等价（sum 后按有效 token 数取均值）。

    weights 非空时反传用「按权重总和归一化的加权平均」：结束类 token 提权后
    整体 loss 尺度基本不变，不会因为加权而放大学习率。但记录值仍返回不加权
    的均值，保证 loss 曲线与历史记录同一口径、可横向比较。

    tail_pred / tail_target 是块末尾那一个「跨块目标」：本块最后一个位置的
    logits 预测的是下一块的首 token，它不在本块的 token 切片里，因此必须单独
    作为一项计入（详见 _train_step 的说明）。pred 可以为 None（本块没有任何
    主损失位置，只有跨块目标时）。
    """
    ref = pred if pred is not None else tail_pred
    if ref is None:
        return torch.zeros(()), 0.0
    acc = torch.zeros((), device=ref.device, dtype=torch.float32)
    denom = torch.zeros((), device=ref.device, dtype=torch.float32)
    plain = torch.zeros((), device=ref.device, dtype=torch.float32)
    total = 0
    if pred is not None:
        total = int(pred.size(0))
        for start in range(0, total, chunk):
            piece_pred = pred[start:start + chunk]
            piece_target = target[start:start + chunk]
            per_token = F.cross_entropy(piece_pred, piece_target, reduction="none")
            if weights is None:
                acc = acc + per_token.sum()
                denom = denom + per_token.numel()
            else:
                piece_weight = weights[start:start + chunk]
                acc = acc + (per_token * piece_weight).sum()
                denom = denom + piece_weight.sum()
            plain = plain + per_token.sum()
    if tail_pred is not None and tail_target is not None:
        tail_ce = F.cross_entropy(tail_pred, tail_target, reduction="none").sum()
        acc = acc + tail_ce * tail_weight
        denom = denom + tail_weight
        plain = plain + tail_ce
        total += 1
    if total <= 0:
        return acc, 0.0
    return acc / denom.clamp_min(1e-8), float((plain / total).item())


def _train_step(
    train_tensor: torch.Tensor,
    mask: torch.Tensor,
    pos_offset: int = 0,
    past_key_values=None,
    use_cache: bool = False,
    loss_scale: float = 1.0,
    do_step: bool = True,
    tail_token: Optional[int] = None,
) -> Tuple[Optional[float], object]:
    """在单个窗口上完成一次前向 / 反向 / 参数更新

    past_key_values 非空时，本块会复用前一块的 KV（训练与推理一致）；
    use_cache=True 时返回本块产出的 KV，供下一块继续携带。
    do_step=False 时只累积梯度不更新参数，由调用方按 token 预算攒够后再更新。

    tail_token 是本块末尾那个「跨块目标」：本块最后一个位置的 logits 预测的
    是下一块的首 token，而它不在本块的 token 切片里。旧实现只做
    logits[:-1] ↔ tokens[1:] 的对齐，于是每个块的首 token（位置 1024、
    2048、3072 …）永远拿不到梯度——模型从没学过「在该位置该输出什么」。
    生成时一旦走到该位置，就只能在没训练过的分布上采样，一错到底、后文全崩。
    这里把该位置单独作为一项计入 loss，使块边界与块内部获得同样的监督。
    """
    global training_rounds, optimizer_step_count

    if train_tensor.numel() < 2:
        return None, None

    target_mask = mask[1:].to(device)
    has_main = bool(target_mask.any())
    if not has_main and tail_token is None:
        return None, None

    model.train()
    tokens_gpu = train_tensor.to(device)
    with torch.autocast(device_type=autocast_device, dtype=amp_dtype, enabled=use_amp):
        out = model(tokens_gpu, past_key_values=past_key_values, use_cache=use_cache, pos_offset=pos_offset)
        if use_cache:
            logits, cache = out
        else:
            logits, cache = out, None
        pred = target = weights = None
        if has_main:
            pred, target = _masked_loss_slices(logits, tokens_gpu, target_mask)
            if pred is not None:
                weights = _token_loss_weights(target)
        tail_pred = None
        tail_target = None
        tail_weight = 1.0
        if tail_token is not None:
            tail_pred = logits[-1:]
            tail_target = torch.tensor([tail_token], device=device, dtype=torch.long)
            tail_weight = SPECIAL_TOKEN_LOSS_WEIGHT if tail_token in _SPECIAL_LOSS_IDS else 1.0
        if pred is None and tail_pred is None:
            return None, cache
        ce_loss, ce_plain = _chunked_ce(
            pred, target, weights, tail_pred=tail_pred, tail_target=tail_target, tail_weight=tail_weight
        )

    entropy_value = 0.0
    if ENTROPY_RL_ENABLED and pred is not None and pred.size(0) > 0:
        entropy_loss = _entropy_floor_penalty(pred)
        entropy_value = float(entropy_loss.item())
        loss = ce_loss + ENTROPY_RL_COEF * entropy_loss
    else:
        loss = ce_loss

    loss_value = ce_plain
    if not math.isfinite(loss_value):
        optimizer.zero_grad(set_to_none=True)
        return None, cache

    # 按 token 预算缩放：每块 loss 已是该块 token 的均值，乘以「本块占预算的比例」
    # 后，累积到预算时的总梯度等于「预算内所有 token 的平均梯度」，与切块大小无关。
    scaled_loss = loss * loss_scale / GRAD_ACCUM
    if scaler.is_enabled():
        scaler.scale(scaled_loss).backward()
    else:
        scaled_loss.backward()

    training_rounds += 1
    if do_step:
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        grad_norm_value = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
        # 熔断：数值发散时宁可丢弃本次更新，也不让爆炸梯度写进权重
        if not math.isfinite(grad_norm_value) or grad_norm_value > GRAD_SKIP_THRESHOLD:
            optimizer.zero_grad(set_to_none=True)
            print(
                f"[train] 梯度异常 norm={grad_norm_value:.3g} 超过熔断阈值 "
                f"{GRAD_SKIP_THRESHOLD:.1e}，丢弃本次更新",
                flush=True,
            )
            return None, cache
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_step_count += 1
        save_checkpoint()

        # 权重尺度巡检：绑定词表的范数一旦持续增长，logits 会饱和成「自信且错」，
        # CE 与梯度随之爆炸。这里定期打印，便于在发散早期发现异常。
        health_interval = int(CONFIG.get("health_log_interval", 2000))
        if health_interval > 0 and optimizer_step_count % health_interval == 0:
            emb_norm = model.token_embedding.weight.detach().float().norm().item()
            print(
                f"[health] step={optimizer_step_count} emb_norm={emb_norm:.1f} "
                f"grad_norm={grad_norm_value:.2f} lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )

    record_loss(loss_value)

    log_interval = int(CONFIG.get("log_interval", 10))
    if log_interval > 0 and training_rounds % log_interval == 0:
        print(
            f"[train] step={training_rounds} loss={loss_value:.4f} "
            f"ent={entropy_value:.3f} seq={train_tensor.numel()}",
            flush=True,
        )

    return loss_value, cache


def _shrink_train_window(value: int) -> None:
    """把窗口缓存下调到指定值，供真实 OOM / 显存守卫收缩使用"""
    global _TRAIN_WINDOW_CACHE, _TRAIN_WINDOW_SHRUNK
    _TRAIN_WINDOW_CACHE = max(256, int(value))
    _TRAIN_WINDOW_SHRUNK = True


def force_shrink_train_window() -> int:
    """外部调用方（如连续 OOM 恢复）主动把训练窗口减半，返回新窗口

    单次 train() 内部的收缩只在「当次样本」内重试；若同一批样本反复 OOM，
    需要把收缩结果持久化到窗口缓存，否则下一次样本仍按旧的大窗口开跑，
    每个样本都白跑一遍。
    """
    window = _auto_train_window()
    new_window = max(256, window // 2)
    if new_window >= window:
        return window
    _shrink_train_window(new_window)
    print(f"[train] 连续 OOM，训练窗口主动收缩 {window} -> {new_window}", flush=True)
    return new_window


def _mem_guard_window(window: int) -> int:
    """运行期显存守卫：已用显存占比超过阈值时主动收缩窗口

    与「按瞬时空闲显存重算」不同，这里只在真实占用超过 guard 阈值时才收缩，
    且先 empty_cache 释放分配器缓存再判定，避免缓存波动误触发。这样既能在
    显存吃紧（例如共享内存溢出前）主动降窗避免爆炸，又不会让窗口在训练中途
    无故塌缩。收缩只降不升，保证后续块不会再撑爆。
    """
    if not torch.cuda.is_available():
        return window
    # 分母用「分数上限」而不是物理显存：WDDM 下 reserved 可以超过物理显存，
    # 用物理显存做分母会让占用比例永远低于阈值，守卫形同虚设。
    try:
        total = gpu_mem_cap_bytes() or torch.cuda.mem_get_info()[1]
    except Exception:
        return window
    if total <= 0:
        return window
    guard = float(CONFIG.get("train_mem_guard_ratio", 0.90))
    if torch.cuda.memory_reserved() / total <= guard:
        return window
    torch.cuda.empty_cache()
    if torch.cuda.memory_reserved() / total <= guard:
        return window
    new_window = max(256, window // 2)
    if new_window < window:
        _shrink_train_window(new_window)
        print(
            f"[train] 显存占用超过 {guard:.0%}，窗口主动收缩 {window} -> {new_window}",
            flush=True,
        )
    return new_window


def train(ask: str = None, think: str = None, answer: str = None, history_context: str = None) -> Optional[float]:
    """单步训练，返回 loss；无效样本返回 None

    长文本不做截断：超过按显存自动推导的窗口时，切成连续重叠块逐块训练，
    覆盖全部 token（不丢弃任何内容），实现训练期的长文本自动压缩。
    """

    def _clean(text):
        if text is None:
            return None
        text = str(text).strip()
        if text.lower() in ("nan", "inf", "-inf", "none", "null"):
            return None
        return text

    ask, think, answer, history_context = map(_clean, (ask, think, answer, history_context))

    if ask is None and answer is None:
        return None

    if ask is None:
        # 纯文本训练：START + 正文 + END（END 只在末尾出现一次）
        text_tensor = TextTokenizer.encode(_compress_long_text(answer))
        if text_tensor.numel() < 2:
            return None
        train_tensor, mask = _build_train_sequence([
            (TextTokenizer.START_GENERATION_TOKEN, True),
            (text_tensor, True),
            (TextTokenizer.END_GENERATION_TOKEN, True),
        ])
    else:
        if not answer:
            return None
        if TextTokenizer.encode(ask).numel() == 0:
            return None
        train_tensor, mask = _build_train_sequence(_qa_segments(ask, think, answer, history_context))

    if train_tensor.numel() < 2:
        return None

    # 自动压缩：超窗口的长序列切成连续重叠块，逐块训练覆盖全文
    # 块间携带 KV（前向传递、梯度截断），让后块能看见前文，训练与推理一致
    carry_kv = bool(CONFIG.get("train_carry_kv", True))
    overlap_ratio = float(CONFIG.get("train_overlap_ratio", 0.125))
    window = _auto_train_window()
    budget = max(1, int(CONFIG.get("train_batch_tokens", 1024)))
    # 单块 token 数不得超过预算：当 window > budget 时，chunk_len 会超过预算，
    # loss_scale = min(chunk_len, budget)/budget 被截断为 1.0、每块单独 step，
    # 长样本每 token 等效梯度 = 1/chunk_len（实测 window=1834 时 1/1834），
    # 而短样本累积到预算后 = 1/budget（1/1024），长样本等效学习率被系统性
    # 压低 1.79 倍、学得更慢，正是长文本在行首/缩进等低频位置更容易发散的原因之一。
    # 把窗口压到预算后，每块都能按 chunk_len/budget 正常累积，长短样本一致。
    window = min(window, budget)

    losses: List[float] = []
    while True:
        # 分块前先做一次显存守卫：占用过高则主动收缩窗口，避免撑爆显存
        window = _mem_guard_window(window)
        # 携带 KV 时块边界已有真实前文，重叠区不再需要；去掉重叠还能避免
        # 同一批 token 在两个块里被重复计入 loss（旧行为会把重叠区训两遍）
        overlap = 0 if carry_kv else max(1, int(window * overlap_ratio))
        chunks = _chunk_sequence(train_tensor, mask, window, overlap)
        losses.clear()
        carried = None
        last_index = len(chunks) - 1
        # 按 token 预算累积梯度：攒够预算或到样本末尾才更新一次参数。
        # 这样「窗口被显存守卫收缩」不会放大更新频率，等效学习率保持恒定。
        # budget 已在循环外定义（且 window 已压到不超过 budget）。
        accumulated = 0
        try:
            for index, (chunk_tokens, chunk_mask, chunk_start) in enumerate(chunks):
                # 协作式中断：每个块开始前检查一次，Ctrl+C 后最多再等一个块
                # （而不是把整个长样本的 4 个块都训完才响应）
                if abort_requested():
                    optimizer.zero_grad(set_to_none=True)
                    return None
                use_cache = carry_kv and index < last_index
                chunk_len = int(chunk_tokens.numel())
                loss_scale = min(chunk_len, budget) / budget
                accumulated += chunk_len
                do_step = accumulated >= budget or index == last_index
                # 块末尾位置预测的是下一块的首 token，不在本块切片内，
                # logits[:-1] ↔ tokens[1:] 的常规对齐覆盖不到它。只有下一块
                # 正好从该位置起始（无重叠）时才需要单独补一项，否则会重复计入。
                end = chunk_start + chunk_len
                tail_token = None
                if (
                    index < last_index
                    and end == chunks[index + 1][2]
                    and end < train_tensor.numel()
                    and bool(mask[end])
                ):
                    tail_token = int(train_tensor[end])
                value, cache = _train_step(
                    chunk_tokens, chunk_mask, chunk_start, carried, use_cache,
                    loss_scale=loss_scale, do_step=do_step, tail_token=tail_token,
                )
                if value is not None:
                    losses.append(value)
                if do_step:
                    accumulated = 0
                carried = _detach_cache(cache) if use_cache else None
            break
        except RuntimeError as e:
            # 只有真实 OOM 才收缩窗口重试（不是按瞬时空闲显存重算，
            # 否则分配器缓存会让窗口在训练中一路塌缩成冷启动碎块）。
            # 必须按消息识别：驱动层 OOM 抛的是普通 RuntimeError，
            # 用 except _CUDA_OOM 会漏掉，导致窗口永不收缩、样本被反复丢弃。
            if not is_oom_error(e):
                raise
            optimizer.zero_grad(set_to_none=True)
            release_memory()
            if window <= 256:
                raise
            window = max(256, window // 2)
            _shrink_train_window(window)
            print(f"[train] OOM，训练窗口收缩到 {window}", flush=True)

    if not losses:
        return None
    return sum(losses) / len(losses)


_UNPRINTABLE_IDS: Optional[List[int]] = None


def _unprintable_ids() -> List[int]:
    """词表中不可打印的 token id（控制符 / 零宽格式符 / 私用区 / 未分配码点）

    字符级 tokenizer 的 _is_valid_token 只排除了代理区与私用区，控制字符
    （U+0001、U+007F、U+0080-U+009F 等）仍被视为「合法」，decode 会把它们
    原样拼进回答里，于是输出中混入肉眼不可见的乱码。这里把它们从采样候选
    中统一剔除，但保留换行 / 制表 / 回车 / 空格这类排版必需的空白。
    结果缓存一次，避免每步生成都重扫词表。
    """
    global _UNPRINTABLE_IDS
    if _UNPRINTABLE_IDS is not None:
        return _UNPRINTABLE_IDS
    special_ids = {
        TextTokenizer.UNKNOWN_TOKEN,
        TextTokenizer.START_GENERATION_TOKEN,
        TextTokenizer.END_GENERATION_TOKEN,
        TextTokenizer.HISTORY_CONTEXT_START_TOKEN,
        TextTokenizer.HISTORY_CONTEXT_END_TOKEN,
        TextTokenizer.THINK_START_TOKEN,
        TextTokenizer.THINK_END_TOKEN,
    }
    keep_whitespace = {"\n", "\t", "\r", " "}
    bad: List[int] = []
    dict_size = int(CONFIG.get("dict_size", 60000))
    for idx in range(1, dict_size):
        if idx in special_ids:
            continue
        try:
            ch = chr(idx)
        except (ValueError, OverflowError):
            bad.append(idx)
            continue
        if ch in keep_whitespace:
            continue
        # Unicode 类别首字母为 C：Cc(控制) / Cf(格式) / Cs(代理) / Co(私用) / Cn(未分配)
        if unicodedata.category(ch)[0] == "C":
            bad.append(idx)
    _UNPRINTABLE_IDS = bad
    return _UNPRINTABLE_IDS


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: List[int],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    special_ids: Tuple[int, ...] = (),
) -> int:
    """温度 + 重复惩罚 + top-k + top-p 采样

    special_ids（START / END / THINK_* 等结构性 token）不参与 top-k / top-p
    截断，也豁免重复惩罚：
      - 它们只占词表末尾 7 个位置，logit 天然排在字符分布之后。一旦被 top-k
        的截断线切掉就变成 -inf、概率恒为 0，模型即使「想」收束到 END 或
        THINK_END 也永远采不出来——这正是「感知不到结束 token、无限生成」的
        直接成因。让它们用自身真实概率与截断后的字符分布公平竞争，何时结束
        由模型自己决定，而不是外部参数硬性叫停。
      - 重复惩罚若作用于特殊 token，模型每尝试收束一次就被压一次，越到后面
        越收不住；结构性信号本就不该被当作「重复内容」惩罚。
    """
    logits = logits.float().clone()

    special_set = (
        torch.tensor(sorted(set(special_ids)), device=logits.device, dtype=torch.long)
        if special_ids else None
    )

    # 重复惩罚只作用于最近 window 个 token。若作用于全部历史，长生成中
    # 「已出现过的字」集合会持续膨胀，常用字被逐个压制、生僻字相对抬升，
    # 生成越长越偏离正常用字，最终整段乱码——这是长文本尾部退化的主因。
    window = int(CONFIG.get("gen_repetition_window", 64))
    recent = generated_ids[-window:] if window > 0 else generated_ids

    if repetition_penalty != 1.0 and recent:
        ids = torch.unique(torch.tensor(recent, device=logits.device, dtype=torch.long))
        if special_set is not None:
            ids = ids[~torch.isin(ids, special_set)]
        if ids.numel() > 0:
            values = logits[ids]
            logits[ids] = torch.where(values > 0, values / repetition_penalty, values * repetition_penalty)

    logits = logits / max(temperature, 1e-5)

    if 0 < top_k < logits.numel():
        kth_value = torch.topk(logits, top_k).values[-1]
        cutoff = logits < kth_value
        if special_set is not None:
            # 特殊 token 无论排名多低都保留在候选集里
            cutoff[special_set] = False
        logits = logits.masked_fill(cutoff, float("-inf"))

    if 0 < top_p <= 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = (cumulative - probs) > top_p
        if special_set is not None:
            remove &= ~torch.isin(sorted_indices, special_set)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    # 极端情况（全部候选都被屏蔽）下退回 argmax，避免 multinomial 收到 NaN 概率
    if not bool(torch.isfinite(probs).all()) or float(probs.sum()) <= 0.0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probs, 1).item())


@torch.no_grad()
def generation(
    text: str,
    history_context: str = None,
    max_generate_tokens: int | None = None,
    thinking_available: bool = True,
) -> str:
    """自回归生成：prompt = [历史] 问题 START THINK_START，模型续写思考+回答+END

    生成长度完全由模型自身决定（END / THINK_END / 重复检测），不做任何硬上限；
    只有调用方显式传入 max_generate_tokens 时才按该值限制总长度。
    超长上下文由分块 prefill + KV 驱逐自动压缩接管。
    """
    if not text or not isinstance(text, str):
        return "无效输入"

    model.eval()

    max_new = None if max_generate_tokens is None else max(1, int(max_generate_tokens))

    special = torch.tensor([TextTokenizer.START_GENERATION_TOKEN], dtype=torch.long)
    text = _compress_long_text(text) or text
    text_tensor = TextTokenizer.encode(text)

    if history_context and history_context.strip():
        history_tensor = TextTokenizer.encode(_compress_long_text(history_context))
        prompt = torch.cat([
            special,
            history_tensor,
            torch.tensor([TextTokenizer.END_GENERATION_TOKEN], dtype=torch.long),
            torch.tensor([TextTokenizer.HISTORY_CONTEXT_START_TOKEN], dtype=torch.long),
            text_tensor,
            special,
            torch.tensor([TextTokenizer.THINK_START_TOKEN], dtype=torch.long),
        ])
    else:
        prompt = torch.cat([
            text_tensor,
            special,
            torch.tensor([TextTokenizer.THINK_START_TOKEN], dtype=torch.long),
        ])

    prompt = prompt.to(device)

    banned_ids = [
        TextTokenizer.UNKNOWN_TOKEN,
        TextTokenizer.START_GENERATION_TOKEN,
        TextTokenizer.HISTORY_CONTEXT_START_TOKEN,
        TextTokenizer.HISTORY_CONTEXT_END_TOKEN,
        TextTokenizer.THINK_START_TOKEN,
    ]
    # 控制符 / 零宽格式符 / 私用区等不可打印 token 一律禁止采样：
    # 它们虽被 tokenizer 视为合法码点，但 decode 会原样输出，混进回答就是乱码。
    banned_ids.extend(_unprintable_ids())

    # 结构性特殊 token：采样时豁免 top-k / top-p 截断与重复惩罚，
    # 保证模型「想」收束时（END / THINK_END）确实采得出来。
    special_ids = (
        TextTokenizer.UNKNOWN_TOKEN,
        TextTokenizer.START_GENERATION_TOKEN,
        TextTokenizer.END_GENERATION_TOKEN,
        TextTokenizer.HISTORY_CONTEXT_START_TOKEN,
        TextTokenizer.HISTORY_CONTEXT_END_TOKEN,
        TextTokenizer.THINK_START_TOKEN,
        TextTokenizer.THINK_END_TOKEN,
    )

    temperature = float(CONFIG.get("temperature", 0.8))
    top_k = int(CONFIG.get("top_k", 50))
    top_p = float(CONFIG.get("top_p", 0.95))
    repetition_penalty = float(CONFIG.get("repetition_penalty", 1.1))

    # 分块 prefill：prompt 不再硬截断，按自动窗口逐块前向，超预算部分由 KV 驱逐接管
    prefill_window = _auto_train_window()
    past_key_values = None
    pos = 0
    logits = None
    for start in range(0, prompt.numel(), prefill_window):
        chunk = prompt[start:start + prefill_window]
        logits, past_key_values = model(
            chunk, past_key_values=past_key_values, use_cache=True, pos_offset=pos
        )
        pos += chunk.numel()

    generated_ids: List[int] = []
    output_chars: List[str] = []
    next_logits = logits[-1] if logits.dim() == 2 else logits[0, -1]

    # 格式状态机：思考态禁止 END（必须收束到 THINK_END），回答态禁止回到思考态
    # 思考预算只在调用方显式限制了总长度时才存在，否则思考长度完全自由
    think_budget_ratio = float(CONFIG.get("gen_think_budget_ratio", 0.75))
    if max_new is None or think_budget_ratio <= 0:
        think_budget = None
    else:
        think_budget = max(1, int(max_new * think_budget_ratio))

    # 思考态最小长度：这是「下限」而非「上限」，不限制思考能写多长，
    # 只保证不会「一个字都不思考就跳进绿色回答」。
    # 根因：思考态过去只禁用了 END_GENERATION_TOKEN，THINK_END 完全自由，
    # 模型可以在 THINK_START 之后的第 1 个 token 就输出 THINK_END，
    # 于是整段思维链为空、直接切到回答态。数据里只要混有少量
    # 「think 为空」的样本（_qa_segments 会生成 THINK_START → THINK_END
    # 的合法序列），模型就学到了「可以跳过思考」，表现为「有时候」不生成思维链。
    think_min = max(0, int(CONFIG.get("gen_think_min_tokens", 0)))
    if not thinking_available:
        think_min = 0

    print(f"\n---Generated reply:{RESET}", flush=True)
    thinking_started = bool(thinking_available)
    think_steps = 0
    answer_steps = 0
    step = 0
    while max_new is None or step < max_new:
        # 协作式中断：生成长文本时也能在 token 边界响应 Ctrl+C
        if abort_requested():
            break
        step += 1
        next_logits = next_logits.clone()
        next_logits[banned_ids] = float("-inf")

        if thinking_started:
            next_logits[TextTokenizer.END_GENERATION_TOKEN] = float("-inf")
            if think_budget is not None and think_steps >= think_budget:
                next_id = TextTokenizer.THINK_END_TOKEN
            else:
                # 思考态未达到最小长度前禁止收束：否则模型可以零思考直接切回答
                if think_min > 0 and think_steps < think_min:
                    next_logits[TextTokenizer.THINK_END_TOKEN] = float("-inf")
                next_id = _sample_next_token(
                    next_logits, generated_ids, temperature, top_k, top_p,
                    repetition_penalty, special_ids,
                )
                if _is_degenerate_repeat(generated_ids + [next_id]):
                    next_id = TextTokenizer.THINK_END_TOKEN
        else:
            next_logits[TextTokenizer.THINK_START_TOKEN] = float("-inf")
            next_logits[TextTokenizer.THINK_END_TOKEN] = float("-inf")
            next_id = _sample_next_token(
                next_logits, generated_ids, temperature, top_k, top_p,
                repetition_penalty, special_ids,
            )

        if next_id == TextTokenizer.END_GENERATION_TOKEN:
            break

        generated_ids.append(next_id)

        if next_id == TextTokenizer.THINK_END_TOKEN:
            # 思维链结束：换行并切换到绿色回答
            if thinking_started:
                thinking_started = False
                print(f"\n{GREEN}", end="", flush=True)
        elif next_id == TextTokenizer.THINK_START_TOKEN:
            pass  # 思考开始标记不输出
        else:
            char = TextTokenizer.decode(torch.tensor([next_id]))
            if char:
                output_chars.append(char)
                if thinking_started:
                    think_steps += 1
                    print(f"{BLUE}{char}{RESET}", end="", flush=True)
                else:
                    answer_steps += 1
                    print(f"{GREEN}{char}{RESET}", end="", flush=True)

        # 重复循环检测只在回答态终止生成；思考态已改为收束到 THINK_END
        if not thinking_started and _is_degenerate_repeat(generated_ids):
            print(f"{RESET}\n[early-stop] 检测到重复循环，提前结束生成", flush=True)
            break

        logits, past_key_values = model(
            torch.tensor([next_id], device=device, dtype=torch.long),
            past_key_values=past_key_values, use_cache=True, pos_offset=pos,
        )
        pos += 1
        next_logits = logits[-1] if logits.dim() == 2 else logits[0, -1]

    print(f"{RESET}\n", flush=True)
    return "".join(output_chars)