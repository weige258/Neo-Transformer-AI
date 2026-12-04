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

    # ── 特殊 token 训练信号强化（治「感知不到结束 token」的本）──
    # END/THINK_END 在每个样本里只出现 1 次，300 token 的样本里只占 ~0.33%
    # 的梯度，模型几乎没机会在「任意长度的正文之后」见到结束符，于是只会
    # 在文档末尾极近处预测 END，长上下文下概率降到 1e-6。
    # 注意：只提权、不改变 END 的「出现位置」。人为把 END 撒到正文中间
    # 会让模型学成「见到句号/换行就可能收束」，生成时提前早停。
    # 特殊 token（END / THINK_END）的交叉熵权重。
    # 旧值 15 的问题：权重直接进分母，21 个目标里 2 个特殊 token 就把 denom
    # 从 21 抬到 49，普通字符的梯度被稀释 2.33 倍，长文本正文反而学得慢。
    # 取 3：denom = 19 + 2*3 = 25，稀释约 1.19 倍，既保住收束信号又不再挤压正文。
    "special_token_loss_weight": 3.0,

    # ── 无标记强化学习（熵下限）──
    # 默认关闭。这是记忆型 SFT 的结构性矛盾，不是调参问题：
    # SFT 的每个监督位置都有唯一确定目标，CE 要把该位置熵推向 0（确定性复现）；
    # 而 relu(floor - H) 在 H < floor 时施加「把熵推高」的梯度，方向恰好相反。
    #
    # 实测证据（同一份权重、同一份 6319 token 长样本、lr=3e-4）：
    #   coef=0.05 + 逐位置 CE 门控：训练 140 步后稳定卡在 3~9 个错，且错误
    #     位置每 70 步整体漂移（[1299,3301,4931] -> [3918,4117,4719]），
    #     数量不降——模型在「记住一个、忘掉另一个」之间振荡，永远到不了 100%；
    #     平均熵 0.199。
    #   关闭熵下限：1100 步降到 1 个错，2200 步达到 100.00%（0 错误），
    #     4400 步仍稳定保持 0 错误，平均熵 0.079。
    #
    # 门控为什么救不了它：门控条件 CE > 0.1 只排除「已完美拟合」的位置，
    # 而剩余顽固点 CE 在 0.9~8.6 之间，恰好全部落进门控——也就是「最需要
    # 变得更确定的位置」被持续推向「更不确定」，所以错误位置只会漂移。
    #
    # 另注：fp32 关闭 AMP 训练 1320 步仍是 2~4 个错，证明这与数值精度无关。
    # 若确需在别的任务上启用（如开放域对话需要防塌缩），再单独打开。
    "entropy_rl_enabled": False,
    "entropy_rl_coef": 0.05,       # 熵下限项的权重（仅在 enabled 时生效）
    "entropy_rl_floor": 0.5,       # 熵下限（自然对数）；低于该值才施加惩罚

    # ── 训练（无强制长度上限：超长文本自动分块覆盖）──
    "train_window": 0,             # 单块训练窗口 token 数，0 表示按空闲显存自动推导（训练与生成 prefill 共用该值）
    "train_mem_ratio": 0.75,       # 自动推导窗口时允许占用的显存比例（含注意力平方项与词表线性项）
    "train_mem_guard_ratio": 0.90, # 运行期显存守卫：已用显存占比超过该值即主动收缩窗口，避免溢出到共享内存
    "train_overlap_ratio": 0.125,  # 相邻训练块的重叠比例（保留跨块上下文）
    "train_carry_kv": True,        # 块间携带前一块 KV（前向传递、梯度截断），让后块看见前文
    "base_learning_rate": 3e-4,    # 小模型 + batch=1 场景的最优区间；实测 3e-4 收敛过慢、2e-3 明显过冲
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    # 单次参数更新覆盖的 token 预算（梯度累积粒度）。
    # 长文本被切成多块时，同一序列的所有块必须累积完再更新一次参数；
    # 若「每块都更新一次」，一条 6300 token 的样本会被拆成 7 次互相冲突的
    # 更新，后一块直接覆盖前一块学到的内容（灾难性遗忘）。实测该实现训练
    # 24 个 epoch 仍在 99.7% 抖动、错误位置每步漂移；改为整样本累积后单次
    # 更新，同一份权重 10 步即到 100.00%、0 错误。
    # 注意：loss_scale 只影响梯度尺度，而 Adam 的 m/√v 会把尺度整体约掉，
    # 因此该字段的实际作用不是「等效学习率」，而是「一次更新看多少 token」。
    "train_batch_tokens": 1024,
    # 梯度范数熔断阈值：超过即视为数值发散，丢弃该次更新而不是带着爆炸梯度前进
    # （健康状态下实测梯度范数约 9，发散时可达 3e3~9e13）。
    "grad_skip_threshold": 1e4,
    "health_log_interval": 2000,   # 每隔多少步打印一次权重尺度/梯度范数巡检
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_eps": 1e-8,
    "gradient_accumulation_steps": 1,
    "use_amp": True,
    "checkpoint_interval": 100,    # 写盘间隔（步）。旧值 1000 大于冒烟测试的 600 步总更新量，导致权重从不落盘、每次运行都从同一随机起点重来
    "log_interval": 10,
    "record_interval": 1000,       # 累计满该条数写一次 record.txt
    "record_interval_seconds": 600, # 距上次写盘满该秒数也写一次（二者取先到）

    # ── 生成（无硬长度上限：由模型自身 END 决定，超长上下文自动压缩）──
    "gen_think_budget_ratio": 0.75, # 仅在调用方显式限制总长度时生效：思考预算占总长度的比例
    # 思考态最小长度（下限）。默认 0：不再强行阻止收束。
    # 根因：旧值 8 会让「你好」这类 think 只有 7 个字符的样本在第 7 步仍被
    # 禁掉 THINK_END，模型只能继续往下写，于是串到别的样本内容上（串台）。
    # 是否思考、思考多长，交给模型自己按 THINK_END 的概率决定。
    "gen_think_min_tokens": 0,
    "temperature": 0.8,
    "top_k": 50,
    "top_p": 0.95,
    # 置信度门控（结构性修复）：top-1 与 top-2 的 logit 差超过该值时直接取
    # argmax，不再走温度采样。记忆型 SFT 收敛后每个位置是近似 one-hot 的确定
    # 分布（实测 top-1 15.4 / 次优 5.x），此时温度采样只会给「已学会的位置」
    # 注入约 5% 的错采概率；单步看不出来，长文本 2000+ 步累积后必然崩坏
    # （前 200 字正确、之后退化成 _unlink/nononono）。这是「确定分布 + 随机
    # 采样」的结构性矛盾，不是采样参数没调好。设 0 则关闭门控（纯采样）。
    # 阈值依据实测 margin 分布（各样本已学会位置的最小 margin）：
    #   你好 6.40 / 1+1 4.67 / python 2.28 / AI助手 7.35，全部 argmax 正确。
    # 取 1.5 可覆盖最弱的已学会位置，同时仍远高于「真正不确定」的平坦分布。
    "sample_conf_gate": 1.5,
    # 字符级模型必须关闭重复惩罚（默认 1.0 = 无惩罚）。
    # 惩罚作用于「单个字符」，而中文里「的/是/在/了」几乎每隔十几字就出现一次，
    # 永远落在 gen_repetition_window 内被持续压制；模型被迫改用生僻字，
    # 长文本越写越乱。实测同一权重下：rp=1.0 前 400 字匹配 97%，rp=1.10 掉到 56%，
    # rp=1.20 掉到 34%。真正的死循环交给 gen_repeat_* 的 n-gram 检测兜底。
    "repetition_penalty": 1.0,
    "gen_repetition_window": 64,   # 重复惩罚只看最近 N 个 token；<=0 表示看全部历史

    # ── 系统 ──
    "device": "cuda",
    "seed": 42,
    "use_tf32": True,
    # 本进程允许占用的显存上限（占物理显存的比例）。Windows 的 WDDM 允许
    # 分配器超额分配并把多出的部分溢出到系统内存，实测 6GB 卡上 reserved
    # 能涨到 6.09GB、系统内存被吃满，随后驱动层分配失败抛出粘性的
    # 「CUDA error: out of memory」，训练会陷入无限空转。设上限后超限会在
    # PyTorch 层变成可恢复的 OutOfMemoryError，由窗口收缩逻辑正常处理。
    "gpu_mem_fraction": 0.85,
    
}