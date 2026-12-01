"""极简训练与生成入口

对外接口（train_dataset.py / train_web.py / chat.py / test.py 依赖）：
    model, optimizer, save_checkpoint, train(ask, think, answer, history_context), generation(...)
"""

from __future__ import annotations

import math
import os
import re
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

# ── 无标记强化学习（熵最小化，RENT 式）──
ENTROPY_RL_ENABLED = bool(CONFIG.get("entropy_rl_enabled", False))
ENTROPY_RL_COEF = float(CONFIG.get("entropy_rl_coef", 0.05))
ENTROPY_RL_TOP_RATIO = float(CONFIG.get("entropy_rl_top_ratio", 0.2))


def _high_entropy_penalty(logits: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """无标记 RL：只惩罚熵最高的那部分 token，提升模型自身置信度

    不需要任何标签或采样 rollout，直接用模型对「自己生成的 token」的
    预测分布熵作为奖励信号（熵越低越自信）。分块计算以控制显存。
    """
    entropies = []
    for start in range(0, logits.size(0), chunk):
        log_probs = F.log_softmax(logits[start:start + chunk].float(), dim=-1)
        entropies.append(-(log_probs.exp() * log_probs).sum(dim=-1))
    entropy = torch.cat(entropies) if len(entropies) > 1 else entropies[0]
    k = max(1, min(entropy.numel(), int(entropy.numel() * ENTROPY_RL_TOP_RATIO)))
    return torch.topk(entropy, k).values.mean()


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
            "optimizer": optimizer.state_dict(),
            "optimizer_step_count": optimizer_step_count,
        }, tmp_path)
        os.replace(tmp_path, CHECKPOINT_PATH)
        print(f"[Checkpoint] saved at step {optimizer_step_count} -> {CHECKPOINT_PATH}", flush=True)
    except Exception as e:
        print(f"[Warning] failed to save checkpoint: {e}", flush=True)


def load_checkpoint() -> None:
    """加载已有权重；与新架构不兼容时忽略并从头训练"""
    global optimizer_step_count
    if not os.path.exists(CHECKPOINT_PATH):
        return
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state)
        if isinstance(checkpoint, dict) and checkpoint.get("optimizer"):
            optimizer.load_state_dict(checkpoint["optimizer"])
        if isinstance(checkpoint, dict):
            optimizer_step_count = int(checkpoint.get("optimizer_step_count", 0))
        print(f"Loaded checkpoint from {CHECKPOINT_PATH} (step {optimizer_step_count})", flush=True)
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
    answer_tensor = TextTokenizer.encode(answer)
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
    segments.append((answer_tensor, True))
    segments.append((TextTokenizer.END_GENERATION_TOKEN, True))
    return segments


def _auto_train_window() -> int:
    """按空闲显存自动推导单块训练窗口（token 数），无固定长度上限

    full attention 的注意力矩阵显存随窗口长度平方增长：
        heads × L² × 2B（前向） + 约 3 倍用于反向保存 ≈ heads × 8B × L²
    由空闲显存反推出可安全承载的 L，长文本靠分块覆盖而非截断丢弃。
    """
    fixed = int(CONFIG.get("train_window", 0))
    if fixed > 0:
        return fixed
    if not torch.cuda.is_available():
        return 1024
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        return 1024
    heads = int(CONFIG["num_heads"])
    ratio = float(CONFIG.get("train_mem_ratio", 0.15))
    per_sq = max(heads * 8, 1)
    window = int((free_bytes * ratio / per_sq) ** 0.5)
    return max(256, window)


def _chunk_sequence(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    window: int,
    overlap: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """把超长序列切成连续重叠块，覆盖全部 token（不丢弃任何内容）"""
    n = tokens.numel()
    if n <= window:
        return [(tokens, mask)]
    step = max(1, window - overlap)
    chunks: List[Tuple[torch.Tensor, torch.Tensor]] = []
    start = 0
    while start < n:
        end = min(start + window, n)
        chunks.append((tokens[start:end], mask[start:end]))
        if end >= n:
            break
        start += step
    return chunks


def _train_step(train_tensor: torch.Tensor, mask: torch.Tensor) -> Optional[float]:
    """在单个窗口上完成一次前向 / 反向 / 参数更新"""
    global training_rounds, optimizer_step_count

    if train_tensor.numel() < 2:
        return None

    target_mask = mask[1:].to(device)
    if not bool(target_mask.any()):
        return None

    model.train()
    tokens_gpu = train_tensor.to(device)
    with torch.autocast(device_type=autocast_device, dtype=amp_dtype, enabled=use_amp):
        logits = model(tokens_gpu, use_cache=False)
        pred = logits[:-1][target_mask]
        target = tokens_gpu[1:][target_mask]
        ce_loss = loss_func(pred, target)

    entropy_value = 0.0
    if ENTROPY_RL_ENABLED and pred.size(0) > 0:
        entropy_loss = _high_entropy_penalty(pred)
        entropy_value = float(entropy_loss.item())
        loss = ce_loss + ENTROPY_RL_COEF * entropy_loss
    else:
        loss = ce_loss

    loss_value = float(ce_loss.item())
    if not math.isfinite(loss_value):
        optimizer.zero_grad(set_to_none=True)
        return None

    scaled_loss = loss / GRAD_ACCUM
    if scaler.is_enabled():
        scaler.scale(scaled_loss).backward()
    else:
        scaled_loss.backward()

    training_rounds += 1
    if training_rounds % GRAD_ACCUM == 0:
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_step_count += 1
        save_checkpoint()

    record_loss(loss_value)

    log_interval = int(CONFIG.get("log_interval", 10))
    if log_interval > 0 and training_rounds % log_interval == 0:
        print(
            f"[train] step={training_rounds} loss={loss_value:.4f} "
            f"ent={entropy_value:.3f} seq={train_tensor.numel()}",
            flush=True,
        )

    return loss_value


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
        # 纯文本训练：START + 正文 + END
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
    window = _auto_train_window()
    overlap = max(1, int(window * float(CONFIG.get("train_overlap_ratio", 0.125))))
    chunks = _chunk_sequence(train_tensor, mask, window, overlap)

    losses: List[float] = []
    for chunk_tokens, chunk_mask in chunks:
        value = _train_step(chunk_tokens, chunk_mask)
        if value is not None:
            losses.append(value)
    if not losses:
        return None
    return sum(losses) / len(losses)


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: List[int],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> int:
    """温度 + 重复惩罚 + top-k + top-p 采样"""
    logits = logits.float().clone()

    if repetition_penalty != 1.0 and generated_ids:
        ids = torch.unique(torch.tensor(generated_ids, device=logits.device, dtype=torch.long))
        values = logits[ids]
        logits[ids] = torch.where(values > 0, values / repetition_penalty, values * repetition_penalty)

    logits = logits / max(temperature, 1e-5)

    if 0 < top_k < logits.numel():
        kth_value = torch.topk(logits, top_k).values[-1]
        logits = torch.where(logits < kth_value, torch.full_like(logits, float("-inf")), logits)

    if 0 < top_p <= 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = (cumulative - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1).item())


@torch.no_grad()
def generation(
    text: str,
    history_context: str = None,
    max_generate_tokens: int | None = None,
    thinking_available: bool = True,
) -> str:
    """自回归生成：prompt = [历史] 问题 START THINK_START，模型续写思考+回答+END"""
    if not text or not isinstance(text, str):
        return "无效输入"

    model.eval()

    gen_max = int(CONFIG.get("gen_len_max", 512))
    max_new = gen_max if max_generate_tokens is None else int(max_generate_tokens)
    max_new = max(1, min(max_new, gen_max))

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

    # 格式状态机：思考态禁止 END（必须收束到 THINK_END），回答态禁止回到思考态，
    # 且回答不足 gen_len_min 前禁止 END —— 从语法上保证「思维链之后一定有回答」
    think_budget_ratio = float(CONFIG.get("gen_think_budget_ratio", 0.75))
    think_budget = max_new if think_budget_ratio <= 0 else max(1, int(max_new * think_budget_ratio))
    answer_min = max(0, int(CONFIG.get("gen_len_min", 32)))

    print(f"\n---Generated reply:{RESET}", flush=True)
    thinking_started = bool(thinking_available)
    think_steps = 0
    answer_steps = 0
    for _ in range(max_new):
        next_logits = next_logits.clone()
        next_logits[banned_ids] = float("-inf")

        if thinking_started:
            next_logits[TextTokenizer.END_GENERATION_TOKEN] = float("-inf")
            if think_steps >= think_budget:
                next_id = TextTokenizer.THINK_END_TOKEN
            else:
                next_id = _sample_next_token(
                    next_logits, generated_ids, temperature, top_k, top_p, repetition_penalty
                )
                if _is_degenerate_repeat(generated_ids + [next_id]):
                    next_id = TextTokenizer.THINK_END_TOKEN
        else:
            next_logits[TextTokenizer.THINK_START_TOKEN] = float("-inf")
            next_logits[TextTokenizer.THINK_END_TOKEN] = float("-inf")
            if answer_steps < answer_min:
                next_logits[TextTokenizer.END_GENERATION_TOKEN] = float("-inf")
            next_id = _sample_next_token(
                next_logits, generated_ids, temperature, top_k, top_p, repetition_penalty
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