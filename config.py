from typing import Any, Dict

CONFIG: Dict[str, Any] = {
    # ── 模型架构（Loop Transformer）──
    "dict_size": 60000,
    "emb_size": 512,
    "num_heads": 8,
    "num_loops": 4,
    "num_blocks": 4,
    "dropout": 0.02,                # 注意：该 dropout 在共享块内每轮循环都施加一次，实际强度约为标称值的 num_loops 倍
    "tie_token_embeddings": True,
    "rope_base": 10000,
    "rope_max_seq_len": 4096,      # RoPE 初始缓存长度（运行时按需自动扩展，非上限）

    # ── Loop 上下文压缩 ──
    "num_loops_min": 0,            # 0 表示自动跟随 num_loops；>0 时才作为随机深度下限（避免改 num_loops 后下限僵化）
    "loop_depth_random_prob": 0.0, # 训练时随机采样循环深度：默认关闭，使训练深度与推理深度一致
    "per_loop_norm": True,         # 每轮独立 RMSNorm（LoopLM 稳定项）
    "context_reinject": True,      # 每轮零初始化重注入原始上下文
    "kv_share_across_loops": True, # 跨循环复用 K/V（KV 缓存压缩 num_loops 倍）

    # ── 长上下文自动压缩（StreamingLLM 式）──
    "kv_cache_budget": 0,          # KV 缓存上限（token 数），0 表示按显存自动推导
    "auto_kv_budget": True,        # 按可用显存自动推导 KV 预算
    "kv_mem_ratio": 0.25,          # 自动预算时允许占用的空闲显存比例
    "kv_sink_size": 128,           # 保留开头 sink token 数（attention sink）
    "kv_evict_target_ratio": 0.85, # 驱逐后把缓存砍到预算的该比例，留余量避免每步重排整个缓存
    "prompt_compress_enabled": True,
    "prompt_compress_min_len": 512, # 文本超过该长度才触发冗余压缩

    # ── 生成期自动省 token ──
    "gen_repeat_stop_enabled": True,
    "gen_repeat_ngram": 8,         # 检测的重复 n-gram 长度（放宽以免误杀合法的重复代码结构）
    "gen_repeat_max": 4,           # 连续重复达到该次数即提前停止

    # ── 无标记强化学习（熵最小化）──
    "entropy_rl_enabled": True,
    "entropy_rl_coef": 0.05,       # 熵最小化项权重
    "entropy_rl_top_ratio": 0.2,   # 只在高熵 token 上施加熵最小化

    # ── 训练（无强制长度上限：超长文本自动分块覆盖）──
    "train_window": 0,             # 单块训练窗口 token 数，0 表示按空闲显存自动推导
    "train_mem_ratio": 0.75,       # 自动推导窗口时允许占用的显存比例（含注意力平方项与词表线性项）
    "train_mem_guard_ratio": 0.90, # 运行期显存守卫：已用显存占比超过该值即主动收缩窗口，避免溢出到共享内存
    "train_overlap_ratio": 0.125,  # 相邻训练块的重叠比例（保留跨块上下文）
    "train_carry_kv": True,        # 块间携带前一块 KV（前向传递、梯度截断），让后块看见前文
    "base_learning_rate": 3e-4,    # 小模型 + batch=1 场景的最优区间；实测 3e-4 收敛过慢、2e-3 明显过冲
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

    # ── 生成（无硬长度上限：由模型自身 END 决定，超长上下文自动压缩）──
    "gen_think_budget_ratio": 0.75, # 仅在调用方显式限制总长度时生效：思考预算占总长度的比例
    "gen_think_min_tokens": 8,     # 思考态最小长度（下限，不是上限）：未达该字符数前禁止收束到 THINK_END，避免零思考直接回答
    "temperature": 0.8,
    "top_k": 50,
    "top_p": 0.95,
    "repetition_penalty": 1.1,
    "gen_repetition_window": 64,   # 重复惩罚只看最近 N 个 token；<=0 表示看全部历史

    # ── 系统 ──
    "device": "cuda",
    "seed": 42,
    "use_tf32": True,
    
}