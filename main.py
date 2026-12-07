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
import zlib
from collections import deque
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

# ── 无标记强化学习（熵下限，RENT 式）──
ENTROPY_RL_ENABLED = bool(CONFIG.get("entropy_rl_enabled", False))
ENTROPY_RL_COEF = float(CONFIG.get("entropy_rl_coef", 0.05))
ENTROPY_RL_FLOOR = float(CONFIG.get("entropy_rl_floor", 0.5))
# 熵下限惩罚的作用范围：只对「尚未学会」的位置生效。
# 根因（实测）：记忆型训练里 99.2% 的监督位置熵 < 0.5，若无门控等于对每个
# 已学会位置都施加「把熵推高」的力；而已学会位置 CE 梯度约 1e-3，熵惩罚
# 梯度约 5e-2（50 倍），于是记忆刚建好就被反复拆解。
# 但门控只能缩小作用范围，救不了方向性矛盾：剩余的顽固位置 CE 恰恰最高
# （实测 0.9~8.6），全部落进门控，被持续推向「更不确定」，因此错误位置
# 只会漂移、数量不降。真正的解法是默认关闭该项（见 config 注释与实测数据）。
ENTROPY_RL_GATE_CE = float(CONFIG.get("entropy_rl_gate_ce", 0.1))


def _entropy_floor_penalty(
    logits: torch.Tensor,
    gate_ce: Optional[torch.Tensor] = None,
    chunk: int = 256,
) -> torch.Tensor:
    """无标记 RL：只在熵低于下限时施加惩罚，防止分布塌缩

    注意：该项默认关闭（见 config.entropy_rl_enabled）。它是记忆型 SFT 的
    结构性矛盾——SFT 每个监督位置都有唯一确定目标，CE 要把该位置熵推向 0；
    而 relu(floor - H) 在 H < floor 时施加的正是「把熵推高」的梯度。
    实测（同权重、同长样本、lr=3e-4）：coef=0.05 时训练 140 步稳定卡在
    3~9 个错且错误位置整体漂移，永远到不了 100%；关闭后 2200 步达到
    100.00% 并稳定保持。因此它只适合「需要保留多样性」的开放域任务。

    gate_ce 非空时按位置门控：只有该位置 CE > ENTROPY_RL_GATE_CE（即尚未
    学会）时才计入惩罚。但要注意门控并不能救 SFT：顽固点 CE 恰恰最高
    （实测 0.9~8.6），全部落进门控，于是「最该变得更确定的位置」被推向
    「更不确定」。所以门控只是缩小作用范围，不改变方向性矛盾。
    分块计算以控制显存。
    """
    entropies = []
    for start in range(0, logits.size(0), chunk):
        log_probs = F.log_softmax(logits[start:start + chunk].float(), dim=-1)
        entropies.append(-(log_probs.exp() * log_probs).sum(dim=-1))
    entropy = torch.cat(entropies) if len(entropies) > 1 else entropies[0]
    penalty = torch.relu(ENTROPY_RL_FLOOR - entropy)
    if gate_ce is None:
        return penalty.mean()
    if gate_ce.numel() != penalty.numel():
        gate_ce = gate_ce[: penalty.numel()]
    gate = (gate_ce > ENTROPY_RL_GATE_CE).to(penalty.dtype)
    denom = gate.sum().clamp_min(1.0)
    return (penalty * gate).sum() / denom


# ── 长上下文自动压缩（字符级冗余消减）──
PROMPT_COMPRESS_ENABLED = bool(CONFIG.get("prompt_compress_enabled", False))
PROMPT_COMPRESS_MIN_LEN = int(CONFIG.get("prompt_compress_min_len", 512))

_SPACE_RUN = re.compile(r"[ \t\u3000\xa0]{2,}")
_NEWLINE_RUN = re.compile(r"\n{3,}")

# 代码版式特征：缩进即语义。Python 里 4 空格缩进被折成 1 空格后语义就变了，
# 把压坏的代码当记忆目标会让模型学到错误的缩进层级。
_CODE_LAYOUT = re.compile(r"^\s*(def |class |import |from |return |if |for |while |try:|except |elif |else:|with |async def |@)", re.M)
_CODE_INDENT = re.compile(r"^    ", re.M)


def _has_code_layout(text: str) -> bool:
    """判断文本是否包含代码版式（缩进或关键字行），命中则不做空白折叠"""
    return bool(_CODE_LAYOUT.search(text)) or bool(_CODE_INDENT.search(text))


def _compress_long_text(text: Optional[str]) -> Optional[str]:
    """自动检测长文本并做无损语义的冗余消减（仅折叠空白与重复行）

    字符级 tokenizer 下，爬取数据里连续空白与重复行会占据大量 token，
    这里只做不影响语义的压缩；短文本直接原样返回。
    含代码版式的文本只折叠多余换行，不折叠空白、不删重复行——
    缩进是 Python 的语义载体，折叠后会改变程序含义。
    """
    if not PROMPT_COMPRESS_ENABLED or not text or len(text) <= PROMPT_COMPRESS_MIN_LEN:
        return text
    if _has_code_layout(text):
        return _NEWLINE_RUN.sub("\n\n", text)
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


# 结构性 token：不参与「内容盆地」统计（它们不是正文，混进去会污染 TTR）
_NON_CONTENT_IDS = (
    TextTokenizer.END_GENERATION_TOKEN,
    TextTokenizer.THINK_END_TOKEN,
    TextTokenizer.THINK_START_TOKEN,
    TextTokenizer.START_GENERATION_TOKEN,
    TextTokenizer.UNKNOWN_TOKEN,
    TextTokenizer.HISTORY_CONTEXT_START_TOKEN,
    TextTokenizer.HISTORY_CONTEXT_END_TOKEN,
)


class _LoopGuard:
    """封闭词表盆地检测：检测「不再产生新东西」，而不是检测循环周期

    n-gram 只能识别精确周期（你你你你），识别不了两类真实退化：
      1) 带变异的高频词复读：the a of and the a of the of ...
      2) 训练语料碎片混拼：***:\n ( iros lea t lrr(( periauf ...
    这两类在 256 窗口内的类型-符号比（TTR = 去重数 / 总数）会塌到 0.03~0.08，
    因此用 TTR 判定。

    但「多久没出现新 token」这个信号对本任务是失效的：字符级词表只有几千个
    字符，一段两千字的技术正文里必然有几百 token 完全不重复，一旦走到词表
    用尽区段就会持续很久没有新 token（实测合法 answer 最长 547 步无新 token、
    think 255 步），按 80 步判定会把正常长回答整段误杀。改用 zlib 压缩率：
    退化文本是可压缩的自相似序列（实测 0.05~0.17），正常中文技术文本因为
    上下文多样而压缩率很高（实测 think 最低 0.49、answer 最低 0.40），
    两者区分度远大于 TTR，且不受词表大小与中英混排影响。
    """

    __slots__ = ("buf", "step", "last_new", "ttr_thresh", "no_new_thresh", "min_steps", "zlib_thresh", "gram_thresh")

    def __init__(
        self,
        window: int,
        ttr_thresh: float,
        no_new_thresh: int,
        min_steps: int,
        zlib_thresh: float = 0.0,
        gram_thresh: float = 0.0,
    ) -> None:
        self.buf = deque(maxlen=max(2, int(window)))
        self.step = 0
        self.last_new = 0
        self.ttr_thresh = float(ttr_thresh)
        self.no_new_thresh = int(no_new_thresh)
        self.min_steps = int(min_steps)
        self.zlib_thresh = float(zlib_thresh)
        self.gram_thresh = float(gram_thresh)

    def push(self, tok_id: int) -> bool:
        self.step += 1
        if tok_id not in self.buf:
            self.last_new = self.step
        self.buf.append(tok_id)
        return self.is_stuck()

    def _zlib_ratio(self) -> float:
        """最近窗口的 UTF-8 字节压缩率；越接近 0 越自相似"""
        text = TextTokenizer.decode(list(self.buf))
        raw = text.encode("utf-8", "ignore")
        if len(raw) < 64:
            return 1.0
        return len(zlib.compress(raw, 6)) / len(raw)

    def _gram_repeat_ratio(self, n: int = 4) -> float:
        """最近窗口的 n-gram 重复率；越接近 1 越在重复固定片段。

        TTR 和 zlib 对「通顺中文词沙拉」都不敏感（字符集小、技术词重复但
        字符多样），但 n-gram 重复率非常敏感：正常中文 4-gram 几乎全唯一
        （重复率 0.02~0.05），词沙拉会大量重复「时间桶；回源」「self._d」
        这类片段（0.3~0.6）。
        """
        ids = list(self.buf)
        if len(ids) < n * 2:
            return 0.0
        grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
        return 1.0 - len(set(grams)) / len(grams)

    def is_stuck(self) -> bool:
        if self.step < self.min_steps or len(self.buf) < 2:
            return False
        ttr = len(set(self.buf)) / len(self.buf)
        # zlib 是主信号：它同时覆盖「带变异复读」和「碎片混拼」，
        # 且对词表大小、中英混排都稳健。TTR 作为辅助信号保留。
        if self.zlib_thresh > 0.0 and len(self.buf) >= 64:
            if self._zlib_ratio() < self.zlib_thresh:
                return True
        # 4-gram 重复率：专抓「通顺中文词沙拉」——TTR/zlib 都在阈值之上的
        # 中间空隙，只有 n-gram 重复率能把它和正常中文区分开。
        if self.gram_thresh > 0.0 and len(self.buf) >= 64:
            if self._gram_repeat_ratio() > self.gram_thresh:
                return True
        if ttr < self.ttr_thresh:
            return True
        # 「无新 token」只在窗口去重数已明显偏低时才作为补充信号：
        # 字符级长文本即使完全正常也会长时间不出现新字符（实测合法 answer
        # 最长 547 步无新 token），无条件按步数判定会整段误杀。
        return ttr < 0.06 and (self.step - self.last_new) > self.no_new_thresh

    def reset(self) -> None:
        self.buf.clear()
        self.step = 0
        self.last_new = 0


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

# ── 已学会样本保护 ──
# Adam 的更新量 lr*m/√v 与梯度幅值无关，样本被完全记住后剩余梯度只是噪声，
# 仍会以满幅 lr 重写权重，冲刷掉其他样本刚学到的记忆（实测：收敛后 bad 在
# 0~36 间长期抖动永不归零；只训 5 个已学会短样本 20 步，长文本错误 7→3072）。
# 开启后，若本样本监督位置已无任何误判（argmax 全部正确），跳过本次更新。
LEARNED_SKIP = bool(CONFIG.get("learned_skip", True))

# ── 残差步长收敛 ──
# 只剩少数错 token 时，本块 loss 被平均到全部 N 个 token 上，真实梯度幅值只有
# 「全错」的 k/N；Adam 的 lr*m/√v 把这层长度信息完全归一化掉，永远满幅前进，
# 用满幅步长修 1 个 token 必然撞坏旁边的 token（实测 bad 在 0~12 间永久漂移）。
# 这里按「错误密度 = 错 token / 监督 token」还原尺度：密度大时全速，密度趋近 0
# 时微步。密度与样本长度无关，长短样本统一。
RESIDUAL_LR_SCALING = bool(CONFIG.get("residual_lr_scaling", True))
RESIDUAL_LR_DENSITY_GAIN = float(CONFIG.get("residual_lr_density_gain", 100.0))
RESIDUAL_LR_MIN_SCALE = float(CONFIG.get("residual_lr_min_scale", 0.02))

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
    # think / answer 与 ask / history 一视同仁地走长文本压缩。
    # 旧实现只对 ask 与 history 压缩，think(约 4000 token) 与 answer(约 1800 token)
    # 走裸 encode：同一份样本里前段被折叠空白、后段不折叠，字符级模型学到的
    # 「空白/换行该多密」前后不一致；同时压缩开关对两个最大的字段完全失效。
    if think and think.strip():
        segments.append((TextTokenizer.encode(_compress_long_text(think)), True))
    segments.append((TextTokenizer.THINK_END_TOKEN, True))

    # 回答 + END，END 只在整条样本末尾出现一次。不做任何切段或位置多样化：
    # 人为让 END 频繁出现在正文中间，模型会学成「见到句号/换行就可能收束」，
    # 从而在生成时提前早停，正是要避免的行为。
    segments.append((TextTokenizer.encode(_compress_long_text(answer)), True))
    segments.append((TextTokenizer.END_GENERATION_TOKEN, True))
    return segments


_TRAIN_WINDOW_CACHE: Optional[int] = None
_TRAIN_WINDOW_AVAIL_BASE: Optional[int] = None
_TRAIN_WINDOW_SHRUNK: bool = False
_TRAIN_WINDOW_RECOVER_STREAK: int = 0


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
    global _TRAIN_WINDOW_CACHE, _TRAIN_WINDOW_AVAIL_BASE, _TRAIN_WINDOW_SHRUNK, _TRAIN_WINDOW_RECOVER_STREAK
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
        base = _TRAIN_WINDOW_AVAIL_BASE or 0
        if _TRAIN_WINDOW_SHRUNK:
            # OOM 收缩后窗口允许恢复，但要求「连续多个样本」都观察到可用显存
            # 已回到初始水平（≥ 初始基准 90%），才解除收缩锁死并重新推导。
            # 单次回升（empty_cache 后的一次性反弹）不满足连续性，不会触发，
            # 从而避免「OOM→收缩→放大→再 OOM」的抖动；只有显存真实、持续地
            # 回来（如关闭抢占显存的外部进程）才会重新放大窗口。
            if base > 0 and available >= base * 0.9:
                _TRAIN_WINDOW_RECOVER_STREAK += 1
            else:
                _TRAIN_WINDOW_RECOVER_STREAK = 0
                return _TRAIN_WINDOW_CACHE
            if _TRAIN_WINDOW_RECOVER_STREAK < 3:
                return _TRAIN_WINDOW_CACHE
            _TRAIN_WINDOW_SHRUNK = False
            _TRAIN_WINDOW_RECOVER_STREAK = 0
            # 满足恢复条件，继续走下方重新推导（只上调不下调）
        else:
            # 未收缩过：可用显存没有显著增长时沿用缓存，避免窗口在训练中途塌缩；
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


def _chunked_ce(
    pred: Optional[torch.Tensor],
    target: Optional[torch.Tensor],
    chunk: int = 1024,
    tail_pred: Optional[torch.Tensor] = None,
    tail_target: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float, Optional[torch.Tensor], int, int]:
    """分段计算交叉熵，返回 (反传用 loss, 记录用 loss, 逐 token CE, 误判数, 监督数)

    CrossEntropyLoss 内部要把 logits 升到 fp32 做 log_softmax，3550 token ×
    60000 词表 = 约 850MB 临时张量。按 1024 行分段后临时张量降到约 250MB，
    且数学上与整段一次计算完全等价（sum 后按有效 token 数取均值）。

    不做任何逐 token 加权：CE 的 softmax 已自带正确归一化，人为放大个别
    token 的权重只会在共享梯度方向上反复累加、把正文梯度挤掉（实测 W=15
    时正文梯度仅剩 1.9%）。特殊 token 的感知靠样本分布而非提权解决。

    tail_pred / tail_target 是块末尾那一个「跨块目标」：本块最后一个位置的
    logits 预测的是下一块的首 token，它不在本块的 token 切片里，因此必须单独
    作为一项计入（详见 _train_step 的说明）。pred 可以为 None（本块没有任何
    主损失位置，只有跨块目标时）。

    最后一个返回值是 argmax 与目标不一致的 token 个数，用于判定「该样本是否
    已完全学会」。它按块逐段统计，避免对整段 (T,60000) 一次性 argmax 的显存峰值。
    """
    ref = pred if pred is not None else tail_pred
    if ref is None:
        return torch.zeros(()), 0.0, None, 0, 0
    acc = torch.zeros((), device=ref.device, dtype=torch.float32)
    denom = torch.zeros((), device=ref.device, dtype=torch.float32)
    plain = torch.zeros((), device=ref.device, dtype=torch.float32)
    per_pieces: List[torch.Tensor] = []
    total = 0
    wrong = 0
    supervised = 0
    if pred is not None:
        total = int(pred.size(0))
        for start in range(0, total, chunk):
            piece_pred = pred[start:start + chunk]
            piece_target = target[start:start + chunk]
            per_token = F.cross_entropy(piece_pred, piece_target, reduction="none")
            wrong += int((piece_pred.argmax(dim=-1) != piece_target).sum().item())
            supervised += int(piece_pred.size(0))
            acc = acc + per_token.sum()
            denom = denom + per_token.numel()
            plain = plain + per_token.sum()
            per_pieces.append(per_token.detach())
    if tail_pred is not None and tail_target is not None:
        tail_ce = F.cross_entropy(tail_pred, tail_target, reduction="none").sum()
        acc = acc + tail_ce
        denom = denom + 1.0
        plain = plain + tail_ce
        wrong += int((tail_pred.argmax(dim=-1) != tail_target).sum().item())
        supervised += int(tail_pred.size(0))
        total += 1
    if total <= 0:
        return acc, 0.0, None, 0, 0
    per_token_ce = torch.cat(per_pieces) if per_pieces else None
    return acc / denom.clamp_min(1e-8), float((plain / total).item()), per_token_ce, wrong, supervised


def _train_step(
    train_tensor: torch.Tensor,
    mask: torch.Tensor,
    pos_offset: int = 0,
    past_key_values=None,
    use_cache: bool = False,
    loss_scale: float = 1.0,
    do_step: bool = True,
    tail_token: Optional[int] = None,
    prior_wrong: int = 0,
    prior_supervised: int = 0,
) -> Tuple[Optional[float], object, int]:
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
        return None, None, 0, 0

    target_mask = mask[1:].to(device)
    has_main = bool(target_mask.any())
    if not has_main and tail_token is None:
        return None, None, 0, 0

    model.train()
    tokens_gpu = train_tensor.to(device)
    with torch.autocast(device_type=autocast_device, dtype=amp_dtype, enabled=use_amp):
        out = model(tokens_gpu, past_key_values=past_key_values, use_cache=use_cache, pos_offset=pos_offset)
        if use_cache:
            logits, cache = out
        else:
            logits, cache = out, None
        pred = target = None
        if has_main:
            pred, target = _masked_loss_slices(logits, tokens_gpu, target_mask)
        tail_pred = None
        tail_target = None
        if tail_token is not None:
            tail_pred = logits[-1:]
            tail_target = torch.tensor([tail_token], device=device, dtype=torch.long)
        if pred is None and tail_pred is None:
            return None, cache, 0, 0
        ce_loss, ce_plain, per_token_ce, wrong_tokens, supervised_tokens = _chunked_ce(
            pred, target, tail_pred=tail_pred, tail_target=tail_target
        )

    entropy_value = 0.0
    if ENTROPY_RL_ENABLED and pred is not None and pred.size(0) > 0:
        # 用逐位置 CE 作门控：只对尚未学会的位置施加熵下限，避免把已学会的
        # 记忆位置反复推高熵（详见 _entropy_floor_penalty 的说明）。
        entropy_loss = _entropy_floor_penalty(pred, gate_ce=per_token_ce)
        entropy_value = float(entropy_loss.item())
        loss = ce_loss + ENTROPY_RL_COEF * entropy_loss
    else:
        loss = ce_loss

    loss_value = ce_plain
    if not math.isfinite(loss_value):
        optimizer.zero_grad(set_to_none=True)
        return None, cache, 0, 0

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
            return None, cache, 0, 0
        # ── 已学会样本保护（结构性修复）──
        # 根因：Adam 的更新量是 lr * m/√v，对梯度幅值完全不敏感。一个样本
        # 被完全记住后（loss 已到 0.0004，监督位置全部预测正确），剩余梯度只是
        # 数值噪声，Adam 仍以满幅 lr 前进，把刚学到的权重拆开重写。实测两个
        # 决定性现象：①同一份权重同一长样本，lr=3e-4 时 bad 在 0~36 间长期摆动
        # 永不归零，降到 1e-4 就单调归零并稳定保持——问题在「有效步长」；
        # ②只训 5 个已完全学会的短样本 20 步，长文本 TF 错误从 7 暴涨到 3072
        # ——已学会样本的「无意义更新」会把长样本的记忆整片冲刷掉。
        # 修法：直接以「本样本是否还有误判」为门。误判数为 0 说明该样本已无
        # 可学信息，跳过本次参数更新即可；这不是调阈值，而是消除「零信息更新」
        # 本身。误判数由 argmax 精确统计，与样本长度无关，短样本/长样本统一。
        # 长样本被切成多个块时，前面的块可能仍有错，只看最后一块会误判成
        # 「已学会」，因此由调用方把各块的误判数累加后通过 prior_wrong 传入。
        if LEARNED_SKIP and prior_wrong + wrong_tokens == 0:
            optimizer.zero_grad(set_to_none=True)
            record_loss(loss_value)
            return loss_value, cache, wrong_tokens, supervised_tokens

        # ── 残差步长收敛（结构性修复）──
        # 长样本切块时每个块单独反传，loss 是对本块 N 个 token 求的平均，因此
        # 「本块只有 k 个错」的真实梯度幅值只有「全块都错」的 k/N。Adam 的更新量
        # 是 lr*m/√v，与梯度幅值完全无关，把这层长度信息彻底归一化掉：它永远以
        # 满幅 lr 前进，用满幅步长去修 1 个 token，必然撞坏旁边已学会的 token，
        # 于是修好 3 个又弄坏 5 个，bad 在 0~12 之间永久漂移、永不归零。
        # 这里按「错误密度」还原被 Adam 抹掉的尺度：错误密度 = 错 token / 监督
        # token，与样本长度无关，长样本短样本统一；密度大时全速学习，密度趋近 0
        # 时微步精修，不会一步跨过头。
        step_lr_scale = 1.0
        if RESIDUAL_LR_SCALING:
            wrong_now = prior_wrong + wrong_tokens
            seen = max(1, prior_supervised + supervised_tokens)
            if wrong_now > 0:
                step_lr_scale = max(
                    RESIDUAL_LR_MIN_SCALE,
                    min(1.0, (wrong_now / seen) * RESIDUAL_LR_DENSITY_GAIN),
                )
            else:
                step_lr_scale = RESIDUAL_LR_MIN_SCALE
        base_lr = optimizer.param_groups[0]["lr"]
        if step_lr_scale != 1.0:
            for group in optimizer.param_groups:
                group["lr"] = base_lr * step_lr_scale
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if step_lr_scale != 1.0:
            for group in optimizer.param_groups:
                group["lr"] = base_lr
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
    # 长块（监督 token >= 512）每次都打印：它的 tf_acc 才是记忆型 SFT 的唯一判据，
    # 按 log_interval 抽样会错过收敛拐点；短样本仍按 log_interval 抽样避免刷屏。
    if log_interval > 0 and (training_rounds % log_interval == 0 or supervised_tokens >= 512):
        # 用累计口径（含前面各块）而不是单块口径：长样本被切成多块时，
        # 只有最后一块的累计值才等于整条样本的真实 teacher-forcing 准确率。
        total_wrong = prior_wrong + wrong_tokens
        total_seen = max(1, prior_supervised + supervised_tokens)
        acc = 1.0 - (total_wrong / total_seen)
        print(
            f"[train] step={training_rounds} loss={loss_value:.4f} "
            f"tf_acc={acc:.2%} bad={total_wrong}/{total_seen} "
            f"ent_penalty={entropy_value:.3f} seq={train_tensor.numel()}",
            flush=True,
        )

    return loss_value, cache, wrong_tokens, supervised_tokens


def _shrink_train_window(value: int) -> None:
    """把窗口缓存下调到指定值，供真实 OOM / 显存守卫收缩使用"""
    global _TRAIN_WINDOW_CACHE, _TRAIN_WINDOW_SHRUNK, _TRAIN_WINDOW_RECOVER_STREAK
    _TRAIN_WINDOW_CACHE = max(256, int(value))
    _TRAIN_WINDOW_SHRUNK = True
    _TRAIN_WINDOW_RECOVER_STREAK = 0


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

    ask, think, answer, history_context = map(_clean_field, (ask, think, answer, history_context))

    train_tensor, mask = _build_sample(ask, think, answer, history_context)
    if train_tensor is None:
        return None

    # 自动压缩：超窗口的长序列切成连续重叠块，逐块训练覆盖全文
    # 块间携带 KV（前向传递、梯度截断），让后块能看见前文，训练与推理一致
    carry_kv = bool(CONFIG.get("train_carry_kv", True))
    overlap_ratio = float(CONFIG.get("train_overlap_ratio", 0.125))
    # 训练窗口与生成 prefill 窗口统一取自同一个自动推导值（含 OOM 收缩结果），
    # 不再额外压到 train_batch_tokens。旧实现把窗口压到预算后，_auto_train_window
    # 的显存推导与 _mem_guard_window 的守卫形同虚设（永远只切 1024），而生成期
    # prefill 仍用未压缩的自动窗口，训练块 1024 / 生成块数千，两条前向路径的
    # 分块边界对不上，数值漂移被逐 token 放大。
    # budget 只用于 loss_scale 的归一化口径，不再参与窗口裁剪。
    window = _auto_train_window()
    budget = max(1, int(CONFIG.get("train_batch_tokens", 1024)))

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
        # 同一序列的所有块必须累积完再更新一次参数。
        # 根因（实测）：旧实现 do_step = accumulated >= budget or index == last_index，
        # 而 window 已被压到 budget，于是「每块都立即 step」——一条 6300 token 的
        # 样本被拆成 7 次互相冲突的参数更新，后一块的更新直接覆盖前一块学到的
        # 内容（灾难性遗忘）。实测该实现训练 24 个 epoch 仍在 99.7% 抖动、错误
        # 位置每步漂移；改为「整样本累积后单次 step」后同一份权重 10 步即到
        # 100.00%、0 错误。因此这里不再按块 step，而是把一个样本的全部块
        # 视为一个 batch，梯度累积后统一更新（跨样本仍受 gradient_accumulation_steps
        # 控制，见下面的 micro_step 计数）。
        accumulated = 0
        sample_wrong = 0
        sample_supervised = 0
        total_tokens = int(train_tensor.numel())
        try:
            for index, (chunk_tokens, chunk_mask, chunk_start) in enumerate(chunks):
                # 协作式中断：每个块开始前检查一次，Ctrl+C 后最多再等一个块
                # （而不是把整个长样本的 4 个块都训完才响应）
                if abort_requested():
                    optimizer.zero_grad(set_to_none=True)
                    return None
                use_cache = carry_kv and index < last_index
                chunk_len = int(chunk_tokens.numel())
                # 每块按「本块 token 数 / 预算」计入梯度，累积后的总梯度等于
                # 「预算内所有 token 的平均梯度 × 块数」。这个口径保证长样本与
                # 短样本的每 token 等效学习率完全一致（都是 1/budget），
                # 不会因为样本变长而被系统性压低。
                loss_scale = min(chunk_len, budget) / budget
                accumulated += chunk_len
                # 一个样本的全部块属于同一个 batch，只有最后一块才触发更新；
                # 更新频率再由 gradient_accumulation_steps 决定（micro_step）。
                do_step = index == last_index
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
                value, cache, chunk_wrong, chunk_supervised = _train_step(
                    chunk_tokens, chunk_mask, chunk_start, carried, use_cache,
                    loss_scale=loss_scale, do_step=do_step, tail_token=tail_token,
                    prior_wrong=sample_wrong, prior_supervised=sample_supervised,
                )
                sample_wrong += chunk_wrong
                sample_supervised += chunk_supervised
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


def _clean_field(text: Optional[str]) -> Optional[str]:
    """样本字段清洗：去空白、把 nan/inf/none 这类字面量视为空"""
    if text is None:
        return None
    text = str(text).strip()
    if text.lower() in ("nan", "inf", "-inf", "none", "null"):
        return None
    return text


def _build_sample(
    ask: str = None, think: str = None, answer: str = None, history_context: str = None
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """把一条样本（纯文本或 QA）编码成 (tokens, loss_mask)；无效样本返回 (None, None)

    训练与 teacher-forcing 评估共用同一份构造逻辑，保证「评估看到的前缀」
    与「训练时的前缀」逐 token 一致——否则评估准确率与真实学习状态对不上。
    """
    ask, think, answer, history_context = map(
        _clean_field, (ask, think, answer, history_context)
    )
    if ask is None and answer is None:
        return None, None
    if ask is None:
        text_tensor = TextTokenizer.encode(_compress_long_text(answer))
        if text_tensor.numel() < 2:
            return None, None
        train_tensor, mask = _build_train_sequence([
            (TextTokenizer.START_GENERATION_TOKEN, True),
            (text_tensor, True),
            (TextTokenizer.END_GENERATION_TOKEN, True),
        ])
    else:
        if not answer:
            return None, None
        if TextTokenizer.encode(ask).numel() == 0:
            return None, None
        train_tensor, mask = _build_train_sequence(
            _qa_segments(ask, think, answer, history_context)
        )
    if train_tensor.numel() < 2:
        return None, None
    return train_tensor, mask


@torch.no_grad()
def evaluate_tf(
    ask: str = None, think: str = None, answer: str = None, history_context: str = None
) -> Tuple[float, int, int]:
    """纯 teacher-forcing 评估，返回 (准确率, 误判数, 监督数)

    记忆型 SFT 的唯一可靠判据：自由生成会被采样、门控、守卫多重放大，
    无法反映「模型到底学没学会」；teacher-forcing 逐位置 argmax 对比真实
    目标，直接给出「每个位置是否正确」，与解码策略完全解耦。

    前缀按生成时的实际切分方式构造（QA 段与 _build_sample 完全一致），
    并以与训练相同的分块窗口携带 KV 前向，保证评估条件与训练条件一致。
    """
    train_tensor, mask = _build_sample(ask, think, answer, history_context)
    if train_tensor is None:
        return 0.0, 0, 0

    window = _auto_train_window()
    carry_kv = bool(CONFIG.get("train_carry_kv", True))
    overlap_ratio = float(CONFIG.get("train_overlap_ratio", 0.125))
    overlap = 0 if carry_kv else max(1, int(window * overlap_ratio))
    chunks = _chunk_sequence(train_tensor, mask, window, overlap)
    last_index = len(chunks) - 1

    model.eval()
    wrong_total = 0
    supervised_total = 0
    carried = None
    for index, (chunk_tokens, chunk_mask, chunk_start) in enumerate(chunks):
        use_cache = carry_kv and index < last_index
        end = chunk_start + int(chunk_tokens.numel())
        tail_token = None
        if (
            index < last_index
            and end == chunks[index + 1][2]
            and end < train_tensor.numel()
            and bool(mask[end])
        ):
            tail_token = int(train_tensor[end])
        with torch.autocast(device_type=autocast_device, dtype=amp_dtype, enabled=use_amp):
            out = model(
                chunk_tokens.to(device), past_key_values=carried,
                use_cache=use_cache, pos_offset=chunk_start,
            )
            logits, cache = out if use_cache else (out, None)
            target_mask = chunk_mask[1:].to(device)
            has_main = bool(target_mask.any())
            pred = tgt = None
            if has_main:
                pred, tgt = _masked_loss_slices(logits, chunk_tokens.to(device), target_mask)
            tail_pred = tail_tgt = None
            if tail_token is not None:
                tail_pred = logits[-1:]
                tail_tgt = torch.tensor([tail_token], device=device, dtype=torch.long)
            if pred is None and tail_pred is None:
                carried = _detach_cache(cache) if use_cache else None
                continue
            _, _, _, chunk_wrong, chunk_seen = _chunked_ce(
                pred, tgt, tail_pred=tail_pred, tail_target=tail_tgt
            )
        wrong_total += chunk_wrong
        supervised_total += chunk_seen
        carried = _detach_cache(cache) if use_cache else None

    if supervised_total <= 0:
        return 0.0, 0, 0
    return 1.0 - wrong_total / supervised_total, wrong_total, supervised_total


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
    conf_gate: Optional[float] = None,
) -> int:
    """温度 + 重复惩罚 + top-k + top-p 采样

    special_ids（START / END / THINK_* 等结构性 token）同时豁免 top-k 与 top-p：
    它们仅占词表末尾 7 个位置，logit 天然排在字符分布之后，一旦被截断线切掉
    就变成 -inf、概率恒为 0，模型即使「想」收束到 END 或 THINK_END 也永远
    采不出来——这正是「感知不到结束 token、无限生成」的直接成因。

    注意：曾试过只豁免 top-k、不豁免 top-p，结果 THINK_END 被 top-p 裁成
    -inf，模型永远无法跳出思考态，表现为「一直思考、不回答、不停止」。
    因此这里必须同时豁免。豁免后它们的有效采样概率仍是 1e-6 量级，
    不会造成提前收束，但是唯一能让模型把状态机走完的通道。
    """
    logits = logits.float().clone()

    # ── 置信度门控（结构性修复）──
    # 记忆型 SFT 的每个监督位置都有唯一确定目标，训练收敛后该位置的输出是
    # 近似 one-hot 的确定分布（实测 top-1 logit 15.4 / 次优 5.x，概率 >0.99）。
    # 此时再叠加 temperature=0.8 的随机采样，等于给「已经完全学会的位置」注入
    # 约 5% 的错采概率：单个位置看不出来，但长文本 2000+ 步累积后必然崩坏，
    # 表现为「前 200 字正确、之后退化成 _unlink/nononono」。
    # 这不是采样参数没调好，而是「确定性分布 + 随机采样」的结构性矛盾：
    # 对确定分布做温度采样只会破坏它，不会带来任何多样性收益。
    # 因此这里按置信度分流：top-1 概率已超过门限的位置直接取 argmax（保持
    # 确定性），只有模型真正不确定（分布平坦）的位置才走温度采样。
    # conf_gate 显式传入时覆盖配置：逃逸态必须关掉门控（置 0），
    # 否则塌缩后的高置信 argmax 会把模型锁死在盆地里，升温也跳不出去。
    gated = float(CONFIG.get("sample_conf_gate", 0.0)) if conf_gate is None else float(conf_gate)
    if gated > 0.0:
        top = torch.topk(logits, 2)
        margin = float(top.values[0] - top.values[1])
        if margin >= gated:
            return int(top.indices[0].item())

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
        # 特殊 token 必须同时豁免 top-p。
        # 实测（step 600 权重，长样本 3600 个位置逐点统计）：THINK_END / END
        # 的真实概率只有 1e-6~1e-8，排序落在 top-p 核之外，若参与 top-p 会被
        # 整体裁成 -inf，模型在数学上永远采不到结束符——表现为「一直思考、
        # 不进入回答态、也不停止」。豁免后它们的有效采样概率仍是 1e-6 量级，
        # 不会造成提前收束，但是唯一能让模型把状态机走完的通道。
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
    think_mode: str | None = "extreme",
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

    # prompt 必须与训练格式严格对应，否则模型在推理时看到的是没训练过的前缀：
    #   - thinking_available=True：问题 START THINK_START → 续写思考/回答/END，
    #     对应 _qa_segments 的 ask → START → THINK_START → think → THINK_END → answer → END
    #   - thinking_available=False：问题 START THINK_START THINK_END → 直接续写正文/END。
    #     注意不能只拼 THINK_START 就按回答态采样：训练里每个 QA 样本都含有
    #     THINK_START → THINK_END 这一段（think 为空时是相邻的两个 token），
    #     缺了 THINK_END 的前缀在训练分布里从未出现，模型会把它当成「思考还没结束」
    #     继续往下写。补上 THINK_END 后前缀才真正落到「回答态」。
    if thinking_available:
        think_prefix = torch.tensor([TextTokenizer.THINK_START_TOKEN], dtype=torch.long)
    else:
        think_prefix = torch.tensor(
            [TextTokenizer.THINK_START_TOKEN, TextTokenizer.THINK_END_TOKEN],
            dtype=torch.long,
        )

    if history_context and history_context.strip():
        history_tensor = TextTokenizer.encode(_compress_long_text(history_context))
        prompt = torch.cat([
            special,
            history_tensor,
            torch.tensor([TextTokenizer.END_GENERATION_TOKEN], dtype=torch.long),
            torch.tensor([TextTokenizer.HISTORY_CONTEXT_START_TOKEN], dtype=torch.long),
            text_tensor,
            special,
            think_prefix,
        ])
    else:
        prompt = torch.cat([
            text_tensor,
            special,
            think_prefix,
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

    # 分块 prefill：prompt 不再硬截断，按自动窗口逐块前向，超预算部分由 KV 驱逐接管。
    # 该窗口与训练分块共用 _auto_train_window()（同一个进程级缓存，含 OOM 收缩结果），
    # 保证训练与推理的分块边界一致。旧实现训练侧额外把窗口压到 train_batch_tokens，
    # 而生成侧仍用未压缩的自动窗口，两条前向路径切块粒度不同，逐 token 生成时
    # 数值漂移被放大。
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

    # ── 思考强度档位（快速/深度/极致）──
    # 仅在显式传入 think_mode 时生效；不传则保持默认确定性复现路径
    # （全局 sample_conf_gate / temperature，无最小思考、无软收尾）。
    mode_cfg = None
    if think_mode:
        mode_cfg = CONFIG.get("think_modes", {}).get(think_mode)
    mode_gate = -1.0   # <0 表示不覆盖全局 sample_conf_gate
    mode_escape = True
    mode_min = 0
    if mode_cfg is not None:
        temperature = float(mode_cfg.get("temp", temperature))
        mode_gate = float(mode_cfg.get("gate", -1.0))
        mode_escape = bool(mode_cfg.get("escape", True))
        mode_min = max(0, int(mode_cfg.get("min", 0)))
        if mode_cfg.get("budget") is not None:
            think_budget = max(1, int(mode_cfg["budget"]))
    # 软收尾提示词：思考预算消耗到 wrap_at 比例时注入，引导自然过渡而非硬切。
    # 预算为 None（未限制长度且未指定档位）时不注入。
    wrap_ids = TextTokenizer.encode(str(CONFIG.get("think_wrap_text", ""))).tolist()
    wrap_at = float(CONFIG.get("think_wrap_at", 0.85))
    wrap_injected = False

    print(f"\n---Generated reply:{RESET}", flush=True)
    thinking_started = bool(thinking_available)
    think_steps = 0
    answer_steps = 0
    step = 0

    # ── 解码侧防退化状态 ──
    loop_guard: Optional[_LoopGuard] = None
    if bool(CONFIG.get("gen_loop_guard_enabled", True)):
        loop_guard = _LoopGuard(
            window=int(CONFIG.get("gen_loop_window", 256)),
            ttr_thresh=float(CONFIG.get("gen_loop_ttr_thresh", 0.10)),
            no_new_thresh=int(CONFIG.get("gen_loop_no_new_thresh", 80)),
            min_steps=int(CONFIG.get("gen_loop_min_steps", 128)),
            zlib_thresh=float(CONFIG.get("gen_loop_zlib_thresh", 0.0)),
            gram_thresh=float(CONFIG.get("gen_loop_gram_thresh", 0.0)),
        )
    force_after = max(1, int(CONFIG.get("gen_loop_force_after", 40)))
    # 退化累计改用滑动窗口：记录最近 force_after 步里有多少步被判为退化。
    # 旧实现是「连续 streak，一个 good token 就清零」，在阈值边界会因
    # True/False 交替抖动而永远攒不够 force_after，强制收尾变成死代码。
    stuck_hist = deque(maxlen=force_after)
    escape_temp = float(CONFIG.get("gen_loop_escape_temp", 1.4))
    escape_top_p = float(CONFIG.get("gen_loop_escape_top_p", 0.98))
    pending: List[int] = []
    hard_cap = int(CONFIG.get("gen_hard_cap", 0))

    while max_new is None or step < max_new:
        # 协作式中断：生成长文本时也能在 token 边界响应 Ctrl+C
        if abort_requested():
            break
        # 硬上限：防御性兜底，防止守卫漏判时跑满整个 max_generate_tokens
        if hard_cap > 0 and step >= hard_cap:
            print(f"{RESET}\n[guard] 达到硬上限 {hard_cap}，强制结束", flush=True)
            break
        step += 1

        # 逃逸态：上一轮判定卡住后，本轮关掉置信度门控并升温，给一次跳出
        # 盆地的机会。门控在退化解上是「防逃逸」的——它把已塌缩的高置信
        # argmax 锁死，不关掉的话升温也只会重复同一个 token。
        escaping = sum(stuck_hist) > 0 and mode_escape
        eff_temp = escape_temp if escaping else temperature
        eff_top_p = escape_top_p if escaping else top_p
        if escaping:
            eff_gate = 0.0
        elif mode_gate >= 0.0:
            eff_gate = mode_gate
        else:
            eff_gate = None

        # 软收尾注入：思考预算消耗到 wrap_at 比例时，把收尾提示词整段入队，
        # 引导模型自然过渡到结论（Qwen3/s1 的 budget forcing），而非硬切。
        if (
            not pending
            and thinking_started
            and not wrap_injected
            and think_budget is not None
            and wrap_ids
            and think_steps >= int(think_budget * wrap_at)
        ):
            pending.extend(wrap_ids)
            wrap_injected = True

        if pending:
            # 软收尾 / 强制收束提示词出队：直接给定 token，不再采样
            next_id = pending.pop(0)
            injected = True
        else:
            injected = False
            next_logits = next_logits.clone()
            next_logits[banned_ids] = float("-inf")

            if thinking_started:
                next_logits[TextTokenizer.END_GENERATION_TOKEN] = float("-inf")
                # 最小思考步数：低于 min 时屏蔽 THINK_END，强制至少想这么多
                if think_steps < mode_min:
                    next_logits[TextTokenizer.THINK_END_TOKEN] = float("-inf")
                if think_budget is not None and think_steps >= think_budget:
                    next_id = TextTokenizer.THINK_END_TOKEN
                else:
                    next_id = _sample_next_token(
                        next_logits, generated_ids, eff_temp, top_k, eff_top_p,
                        repetition_penalty, special_ids, conf_gate=eff_gate,
                    )
                    if _is_degenerate_repeat(generated_ids + [next_id]):
                        next_id = TextTokenizer.THINK_END_TOKEN
            else:
                next_logits[TextTokenizer.THINK_START_TOKEN] = float("-inf")
                next_logits[TextTokenizer.THINK_END_TOKEN] = float("-inf")
                next_id = _sample_next_token(
                    next_logits, generated_ids, eff_temp, top_k, eff_top_p,
                    repetition_penalty, special_ids, conf_gate=eff_gate,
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

        # ── 封闭盆地检测 ──
        # 主信号是 TTR（类型-符号比）+「多久没出现新 token」，它对带变异的
        # 复读与语料碎片混拼同样有效；n-gram 作为即时附加信号保留，因为它
        # 能比 TTR 更快认出「你你你你」这类精确周期。
        # 判定卡住后不立刻掐断，而是进入逃逸态（关门控 + 升温）；连续
        # force_after 步仍无法逃逸才强制收尾，这样既不会无限生成，也不会
        # 因为一次抖动就误砍正常长回答。
        stuck_now = False
        # 注入的软收尾提示词不参与退化统计：它们非模型自产，会污染 TTR/zlib
        if not injected and next_id not in _NON_CONTENT_IDS:
            if loop_guard is not None:
                stuck_now = loop_guard.push(next_id)
            if not stuck_now and _is_degenerate_repeat(generated_ids):
                stuck_now = True

        # fast 档（escape=False）语义是「退化即收尾」：不做逃逸升温。一旦
        # 检测到退化，思考态直接收束到 THINK_END、回答态直接结束。zlib/gram
        # 都是 64+ token 窗口统计、且有 min_steps 前置保护，不会因单 token 抖动误杀。
        if stuck_now and not mode_escape:
            if thinking_started:
                pending.append(TextTokenizer.THINK_END_TOKEN)
                stuck_hist.clear()
                if loop_guard is not None:
                    loop_guard.reset()
                stuck_now = False
            else:
                print(
                    f"{RESET}\n[loop-guard] fast 档检测到退化，立即收尾",
                    flush=True,
                )
                break

        stuck_hist.append(1 if stuck_now else 0)
        # 逃逸档（escape=True）改用滑动窗口：最近 force_after 步里退化占比达到
        # 75% 才强制收尾。旧实现是「连续 streak、一个 good token 就清零」，
        # 阈值边界 True/False 抖动会让 streak 永远攒不够，强制收尾变死代码。
        if sum(stuck_hist) >= max(1, int(force_after * 0.75)):
            if thinking_started:
                # 思考态无法逃逸：强制收束到 THINK_END，转入回答态
                pending.append(TextTokenizer.THINK_END_TOKEN)
            else:
                print(
                    f"{RESET}\n[loop-guard] 最近 {force_after} 步退化占比过高，强制收尾",
                    flush=True,
                )
                break
            stuck_hist.clear()
            if loop_guard is not None:
                loop_guard.reset()

        logits, past_key_values = model(
            torch.tensor([next_id], device=device, dtype=torch.long),
            past_key_values=past_key_values, use_cache=True, pos_offset=pos,
        )
        pos += 1
        next_logits = logits[-1] if logits.dim() == 2 else logits[0, -1]

    print(f"{RESET}\n", flush=True)
    return "".join(output_chars)