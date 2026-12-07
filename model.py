from __future__ import annotations

import random

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import CONFIG


class RMSNorm(nn.Module):
    """RMSNorm：无需均值的归一化，比 LayerNorm 更省算力"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """RoPE 的旋转操作：前一半取负后一半"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE：把绝对位置编码成相对旋转，天然支持任意长度外推"""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE.")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def _ensure_cache(self, seq_len: int, device: torch.device) -> None:
        # 几何扩容：旧实现 need=max(seq_len, max_seq_len) 只保证「够用」，
        # 一旦生成长度超过初始缓存，每生成 1 个 token 都会重算整张 cos/sin 表
        # 并重新分配，长生成下退化成 O(n²)。改为按倍数扩容，重建次数降到 O(log n)。
        need = max(seq_len, self.max_seq_len)
        if self._cos is not None and self._cos.device == device:
            if self._cos.size(0) >= need:
                return
            need = max(need, self._cos.size(0) * 2)
        t = torch.arange(need, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos = emb.cos()
        self._sin = emb.sin()

    def apply(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """x: (batch, heads, seq_len, head_dim)；offset 为缓存前缀长度"""
        seq_len = x.size(-2)
        self._ensure_cache(offset + seq_len, x.device)
        cos = self._cos[offset:offset + seq_len].to(x.dtype).view(1, 1, seq_len, self.head_dim)
        sin = self._sin[offset:offset + seq_len].to(x.dtype).view(1, 1, seq_len, self.head_dim)
        return x * cos + rotate_half(x) * sin


class CausalSelfAttention(nn.Module):
    """标准多头因果自注意力（RoPE + SDPA + KV Cache）"""

    def __init__(self, emb_size: int, num_heads: int, dropout: float, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads
        self.rope = rope
        self.q_proj = nn.Linear(emb_size, emb_size, bias=False)
        self.k_proj = nn.Linear(emb_size, emb_size, bias=False)
        self.v_proj = nn.Linear(emb_size, emb_size, bias=False)
        self.o_proj = nn.Linear(emb_size, emb_size, bias=False)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        pos_offset: int = 0,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """shared_kv 非空时直接复用已算好的 K/V（跨循环压缩，不再重复投影）"""
        batch, seq_len, emb_size = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.rope.apply(q, pos_offset)

        if shared_kv is not None:
            k, v = shared_kv
            present = shared_kv
        else:
            k = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.rope.apply(k, pos_offset)
            if past_kv is not None:
                # 支持增量解码（seq_len==1）与分块 prefill（seq_len>1）两种前缀拼接
                k = torch.cat((past_kv[0], k), dim=2)
                v = torch.cat((past_kv[1], v), dim=2)
            present = (k, v)

        # q 与 k 等长 → 标准因果掩码；q 只有 1 个 token 时可见全部前缀；
        # 分块 prefill 时 q 是本段、k 是「前缀 + 本段」，需按绝对位置做因果对齐。
        q_len = q.size(-2)
        k_len = k.size(-2)
        attn_mask = None
        if q_len == k_len:
            is_causal = True
        elif q_len == 1:
            is_causal = False
        else:
            is_causal = False
            attn_mask = torch.ones(q_len, k_len, dtype=torch.bool, device=q.device).tril(
                diagonal=k_len - q_len
            )

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, emb_size)
        return self.resid_dropout(self.o_proj(y)), present


class SwiGLUFFN(nn.Module):
    """SwiGLU 前馈网络：门控线性单元，同等参数量下优于标准 FFN"""

    def __init__(self, emb_size: int, dropout: float) -> None:
        super().__init__()
        hidden = int(emb_size * 3)
        self.gate_proj = nn.Linear(emb_size, hidden, bias=False)
        self.up_proj = nn.Linear(emb_size, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, emb_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class LoopBlock(nn.Module):
    """共享的 Transformer 块：注意力 + FFN（Pre-Norm 残差结构）"""

    def __init__(self, emb_size: int, num_heads: int, dropout: float, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(emb_size)
        self.ffn_norm = RMSNorm(emb_size)
        self.attn = CausalSelfAttention(emb_size, num_heads, dropout, rope)
        self.ffn = SwiGLUFFN(emb_size, dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        pos_offset: int = 0,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present = self.attn(self.attn_norm(x), past_kv, use_cache, pos_offset, shared_kv)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, present


class MainModel(nn.Module):
    """Loop Transformer（含上下文自动压缩）

    核心思想：只保留 num_blocks 个（通常 1 个）共享 Transformer 块，
    把它循环执行 num_loops 次；每一轮额外注入「循环索引嵌入」，
    让同一个块在不同轮次中扮演不同角色（类似隐式深度）。
    参数量 ≈ 标准 Transformer 的 1/num_loops，而有效深度不变。

    上下文自动压缩的三个机制：
      1. per-loop norm：每轮独立 RMSNorm，让共享块按深度压缩不同信息；
      2. context re-inject：每轮零初始化重注入原始上下文，防止循环中信息稀释；
      3. KV share：K/V 只在第 1 轮计算、后续轮复用，KV 缓存压缩 num_loops 倍。
    """

    def __init__(self) -> None:
        super().__init__()
        dict_size = int(CONFIG["dict_size"])
        emb_size = int(CONFIG["emb_size"])
        num_heads = int(CONFIG["num_heads"])
        if emb_size % num_heads != 0:
            raise ValueError("emb_size must be divisible by num_heads.")

        self.num_loops = max(1, int(CONFIG.get("num_loops", 8)))
        # num_loops_min 默认 0 表示「跟随 num_loops」：sandwich 训练的随机深度下限
        # 不应硬编码，否则改了 num_loops 而下限不变，随机深度范围会被悄悄改变。
        raw_loops_min = int(CONFIG.get("num_loops_min", 0))
        self.num_loops_min = self.num_loops if raw_loops_min <= 0 else max(1, min(self.num_loops, raw_loops_min))
        self.loop_depth_random_prob = float(CONFIG.get("loop_depth_random_prob", 0.0))
        self.per_loop_norm = bool(CONFIG.get("per_loop_norm", True))
        self.context_reinject = bool(CONFIG.get("context_reinject", True))
        self.kv_share = bool(CONFIG.get("kv_share_across_loops", True))

        num_blocks = max(1, int(CONFIG.get("num_blocks", 1)))
        dropout = float(CONFIG.get("dropout", 0.0))

        # ── 长上下文自动压缩（StreamingLLM 式 KV 驱逐）──
        self.kv_sink = max(0, int(CONFIG.get("kv_sink_size", 0)))
        self.kv_budget = int(CONFIG.get("kv_cache_budget", 0))
        if self.kv_budget <= 0 and bool(CONFIG.get("auto_kv_budget", False)):
            self.kv_budget = self._auto_kv_budget(num_blocks)
        self.evicted_tokens = 0

        head_dim = emb_size // num_heads
        rope = RotaryEmbedding(
            head_dim,
            int(CONFIG.get("rope_max_seq_len", 4096)),
            float(CONFIG.get("rope_base", 10000)),
        )

        self.token_embedding = nn.Embedding(dict_size, emb_size)
        self.embed_dropout = nn.Dropout(dropout)
        self.loop_embedding = nn.Embedding(self.num_loops, emb_size)
        self.loop_norms = nn.ModuleList(RMSNorm(emb_size) for _ in range(self.num_loops))
        self.context_norm = RMSNorm(emb_size)
        self.context_inject = nn.Linear(emb_size, emb_size, bias=False)
        self.blocks = nn.ModuleList(
            LoopBlock(emb_size, num_heads, dropout, rope) for _ in range(num_blocks)
        )
        self.final_norm = RMSNorm(emb_size)
        self.output_linear = nn.Linear(emb_size, dict_size, bias=False)

        if bool(CONFIG.get("tie_token_embeddings", True)):
            self.output_linear.weight = self.token_embedding.weight
            self.token_embedding.weight.requires_grad_(True)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.loop_embedding.weight, mean=0.0, std=0.02)
        if self.output_linear.weight is not self.token_embedding.weight:
            nn.init.normal_(self.output_linear.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear) and module.weight is not self.output_linear.weight:
                nn.init.xavier_uniform_(module.weight)
        # 上下文注入零初始化：训练起点等价于「无重注入」，避免打乱预训练残差流
        nn.init.zeros_(self.context_inject.weight)

    def _auto_kv_budget(self, num_blocks: int) -> int:
        """按可用显存自动推导 KV 缓存预算（token 数），不设固定长度上限

        每个 token 在 KV 缓存中占用 2（K 与 V）× 槽位数 × emb_size × 字节数。
        跨循环复用 K/V 时槽位数只有 num_blocks，否则是 num_loops × num_blocks。
        预算完全由空闲显存决定，长上下文时驱逐由 _compress_kv 自动接管。
        """
        default = int(CONFIG.get("kv_cache_budget", 0)) or 2048
        if not torch.cuda.is_available():
            return default
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
        except Exception:
            return default
        # free + reserved 才是进程可支配的稳定总量；只看瞬时空闲量会被
        # 分配器保留的缓存误导，导致预算在训练/生成中途剧烈波动。
        available = free_bytes + torch.cuda.memory_reserved()
        slots = num_blocks if self.kv_share else self.num_loops * num_blocks
        per_token = 2 * slots * int(CONFIG["emb_size"]) * 2
        ratio = float(CONFIG.get("kv_mem_ratio", 0.25))
        budget = int(available * ratio / max(per_token, 1))
        return max(self.kv_sink + 128, budget)

    def _compress_kv(
        self, cache: list[tuple[torch.Tensor, torch.Tensor] | None]
    ) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
        """KV 缓存超预算时自动驱逐中间部分，只保留开头 sink 与最近窗口"""
        if self.kv_budget <= 0 or cache is None:
            return cache
        first = next((pair for pair in cache if pair is not None), None)
        if first is None:
            return cache
        length = first[0].size(2)
        if length <= self.kv_budget:
            return cache

        # 一次驱逐到目标水位（默认预算的 85%），而不是只砍到「刚好等于预算」：
        # 后者会让缓存每生成 1 个 token 就重新 cat 整个缓存一次，长生成时
        # 这部分开销随步数线性累积；留出 15% 余量后，两次驱逐之间可以稳定
        # 再追加 15% 预算的新 token，cat 次数下降一个数量级。
        target = max(1, int(self.kv_budget * float(CONFIG.get("kv_evict_target_ratio", 0.85))))
        sink = min(self.kv_sink, target)
        keep = target - sink
        if keep <= 0:
            keep = max(1, target // 2)
            sink = target - keep
        self.evicted_tokens += length - target

        compressed: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for pair in cache:
            if pair is None:
                compressed.append(None)
                continue
            k, v = pair
            compressed.append((
                torch.cat((k[:, :, :sink], k[:, :, length - keep:]), dim=2),
                torch.cat((v[:, :, :sink], v[:, :, length - keep:]), dim=2),
            ))
        return compressed

    def _sampled_loops(self) -> int:
        """训练时按概率随机采样循环深度（sandwich），推理时用满深度"""
        if (
            self.training
            and self.num_loops_min < self.num_loops
            and random.random() < self.loop_depth_random_prob
        ):
            return random.randint(self.num_loops_min, self.num_loops)
        return self.num_loops

    def forward(
        self,
        tokens: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        use_cache: bool = False,
        pos_offset: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
            squeeze_batch = True
        elif tokens.dim() == 2:
            squeeze_batch = False
        else:
            raise ValueError("tokens must have shape [seq_len] or [batch, seq_len].")

        num_blocks = len(self.blocks)
        total_slots = num_blocks if self.kv_share else self.num_loops * num_blocks
        if past_key_values is not None and len(past_key_values) != total_slots:
            raise ValueError("past_key_values length must match the number of KV cache slots.")

        x = self.embed_dropout(self.token_embedding(tokens))
        ctx = self.context_norm(x) if self.context_reinject else None

        # KV 驱逐后缓存长度不再等于真实位置，因此位置偏移由调用方显式传入；
        # 未传入时退回「缓存长度」推导（无驱逐场景下两者等价）。
        if pos_offset is None:
            first_pair = None
            if past_key_values is not None:
                first_pair = next((pair for pair in past_key_values if pair is not None), None)
            pos_offset = first_pair[0].size(2) if first_pair is not None else 0

        # K/V 跨轮复用时禁用梯度检查点：复用的 K/V 参与下游计算，重计算会产生不一致
        use_gc = (
            self.training
            and not self.kv_share
            and bool(CONFIG.get("use_gradient_checkpointing", False))
        )
        n_loops = self._sampled_loops()
        shared_kv: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None
        presents: list[tuple[torch.Tensor, torch.Tensor]] = []

        for loop_idx in range(n_loops):
            if self.per_loop_norm:
                x = self.loop_norms[loop_idx](x)
            x = x + self.loop_embedding.weight[loop_idx].view(1, 1, -1)
            if ctx is not None:
                x = x + self.context_inject(ctx)

            for block_idx, block in enumerate(self.blocks):
                slot = block_idx if self.kv_share else loop_idx * num_blocks + block_idx
                past = past_key_values[slot] if past_key_values is not None else None
                skv = shared_kv[block_idx] if shared_kv is not None else None
                if use_gc:
                    x, kv = checkpoint(
                        block, x, past, use_cache, pos_offset, skv, use_reentrant=False
                    )
                else:
                    x, kv = block(x, past, use_cache, pos_offset, skv)
                if self.kv_share:
                    if shared_kv is None:
                        shared_kv = [None] * num_blocks
                    shared_kv[block_idx] = kv
                elif use_cache:
                    presents.append(kv)

        logits = self.output_linear(self.final_norm(x))

        if squeeze_batch:
            logits = logits.squeeze(0)
        if use_cache:
            cache = shared_kv if self.kv_share else presents
            return logits, self._compress_kv(cache)
        return logits