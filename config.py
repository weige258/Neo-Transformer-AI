from typing import Any, Dict

CONFIG: Dict[str, Any] = {
    # ── 模型架构（Loop Transformer）──
    "dict_size": 60000,
    "emb_size": 512,
    "num_heads": 8,
    "num_loops": 8,
    "num_blocks": 1,
    "dropout": 0.1,
    "tie_token_embeddings": True,
    "rope_base": 10000,
    "rope_max_seq_len": 4096,      # RoPE 初始缓存长度（运行时按需自动扩展，非上限）

    # ── Loop 上下文压缩 ──
    "num_loops_min": 6,            # 随机循环深度的下限（sandwich 训练）
    "loop_depth_random_prob": 0.5, # 训练时随机采样循环深度的概率
    "per_loop_norm": True,         # 每轮独立 RMSNorm（LoopLM 稳定项）
    "context_reinject": True,      # 每轮零初始化重注入原始上下文
    "kv_share_across_loops": True, # 跨循环复用 K/V（KV 缓存压缩 num_loops 倍）

    # ── 长上下文自动压缩（StreamingLLM 式）──
    "kv_cache_budget": 0,          # KV 缓存上限（token 数），0 表示按显存自动推导
    "auto_kv_budget": True,        # 按可用显存自动推导 KV 预算
    "kv_mem_ratio": 0.25,          # 自动预算时允许占用的空闲显存比例
    "kv_sink_size": 128,           # 保留开头 sink token 数（attention sink）
    "prompt_compress_enabled": True,
    "prompt_compress_min_len": 512, # 文本超过该长度才触发冗余压缩

    # ── 生成期自动省 token ──
    "gen_repeat_stop_enabled": True,
    "gen_repeat_ngram": 6,         # 检测的重复 n-gram 长度
    "gen_repeat_max": 3,           # 连续重复达到该次数即提前停止

    # ── 无标记强化学习（熵最小化）──
    "entropy_rl_enabled": True,
    "entropy_rl_coef": 0.05,       # 熵最小化项权重
    "entropy_rl_top_ratio": 0.2,   # 只在高熵 token 上施加熵最小化

    # ── 训练（无强制长度上限：超长文本自动分块覆盖）──
    "train_window": 0,             # 单块训练窗口 token 数，0 表示按空闲显存自动推导
    "train_mem_ratio": 0.15,       # 自动推导窗口时允许占用的空闲显存比例
    "train_overlap_ratio": 0.125,  # 相邻训练块的重叠比例（保留跨块上下文）
    "base_learning_rate": 3e-4,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_eps": 1e-8,
    "gradient_accumulation_steps": 1,
    "use_amp": True,
    "checkpoint_interval": 1000,
    "log_interval": 10,
    "record_interval": 1000,       # 累计满该条数写一次 record.txt
    "record_interval_seconds": 600, # 距上次写盘满该秒数也写一次（二者取先到）

    # ── 生成 ──
    "gen_len_max": 512,
    "gen_len_min": 4,              # 回答态最少生成的 token 数（防止 THINK_END 后立刻 END 导致空回答）
    "gen_think_budget_ratio": 0.75, # 思考预算占 gen_len_max 的比例，超出即收束到 THINK_END
    "temperature": 0.8,
    "top_k": 50,
    "top_p": 0.95,
    "repetition_penalty": 1.1,

    # ── 系统 ──
    "device": "cuda",
    "seed": 42,
    "use_tf32": True,
}