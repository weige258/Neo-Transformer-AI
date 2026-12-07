from typing import Any, Dict

CONFIG: Dict[str, Any] = {
    # ── 模型架构（Loop Transformer）──
    "dict_size": 60000,
    "emb_size": 512,
    "num_heads": 8,
    "num_loops": 4,
    "num_blocks": 4,
    "dropout": 0.0,                 # 记忆型 SFT 先把 dropout 归零：4 blocks × 4 loops 会施加 16 次，0.02 实际累积强度约 28%
    "tie_token_embeddings": True,
    "rope_base": 10000,
    "rope_max_seq_len": 4096,      # RoPE 初始缓存长度（运行时按需自动扩展，非上限）

    # ── Loop 上下文压缩 ──
    "num_loops_min": 0,            # 0 表示自动跟随 num_loops；>0 时才作为随机深度下限（避免改 num_loops 后下限僵化）
    "loop_depth_random_prob": 0.0, # 训练时随机采样循环深度：默认关闭，使训练深度与推理深度一致
    "per_loop_norm": True,         # 每轮独立 RMSNorm（LoopLM 稳定项）
    "context_reinject": True,      # 每轮零初始化重注入原始上下文
    "kv_share_across_loops": False, # 关闭跨循环 KV 复用：共享时只有 loop 0 能更新注意力的 K/V，4 轮里 3 轮复用，逐字背诵依赖的 induction/copy 电路被砍掉 3/4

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

    # ── 特殊 token 感知（不靠提权）──
    # 早期版本用 special_token_loss_weight=15.0（后改 3.0）给 END / THINK_END
    # 的交叉熵加权，试图强化收束信号。该做法已彻底移除，原因是数学上错误：
    # CE 的 softmax 已自带正确归一化，人为放大个别 token 权重，等价于在共享
    # 梯度方向上反复累加，会把正文梯度挤掉。实测 step 100 权重、「你好」样本
    # （23 个监督位置，其中 2 个特殊 token）：
    #   |spec_grad| = 20.18，|body_grad| = 5.91
    #   W=1.0  特殊 token 占梯度 77.4%，正文 22.6%（此时已明显偏斜）
    #   W=3.0  特殊 token 占 91.1%，正文只剩 8.9%
    #   W=15.0 特殊 token 占 98.1%，正文只剩 1.9%
    # 即 W=15 时正文几乎拿不到梯度，这才是「长文本学不动」的真机制；旧注释
    # 「denom 从 21 抬到 49、稀释 2.33 倍」是只算分母的算术推导，与真实梯度
    # 占比差一个数量级，属于错误归因。
    #
    # 正确做法是让特殊 token 在样本分布里出现得更多样，而不是提高权重：
    #   1) 多长度收束样本：同一问题在不同长度下都收束，让 END 不绑定固定位置
    #   2) 独立位置分布：END 出现在正文末、句末、空回答等多种上下文
    #   3) 结构性 token 走独立输入通道（如分段 embedding），而非纯靠 CE
    # 注意不能把 END 撒到正文中间，那会学成「见到句号就早停」。

    # ── 无标记强化学习（熵下限）──
    # 当前已启用（entropy_rl_enabled=True），用于验证「抬高生成熵」能否抑制
    # 复读式退化（你你你你… / 英文碎片串）。
    # 重要：下面的实测证据表明，该项在记忆型 SFT 上会拖慢甚至阻断收敛——
    # 开启后若 loss 长期卡在高位不降、或误判数只在固定区间漂移而不减少，
    # 应优先回退此项，而不是继续加训练量。
    #
    # 这是记忆型 SFT 的结构性矛盾，不是调参问题：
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
    "use_gradient_checkpointing": True, # 用重计算换显存（仅在 kv_share_across_loops=False 时生效），使训练窗口可覆盖整条长样本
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
    "checkpoint_interval": 1000,   # 写盘间隔（步）
    "log_interval": 10,
    "record_interval": 1000,       # 累计满该条数写一次 record.txt
    "record_interval_seconds": 600, # 距上次写盘满该秒数也写一次（二者取先到）

    # ── 生成（无硬长度上限：由模型自身 END 决定，超长上下文自动压缩）──
    "gen_think_budget_ratio": 0.75, # 仅在调用方显式限制总长度时生效：思考预算占总长度的比例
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
    # 但长样本 think 结尾紧邻 THINK_END 过渡点，该处分布更平坦、margin 更低，
    # 1.5 无法覆盖，导致长文本 2000+ 步里 think 结尾偶发采错、卡死在思考态。
    # 降到 0.5 让这些脆弱位置也走确定性 argmax，稳定复现并正常过渡到回答态；
    # 记忆型 SFT 本就不需要多样性，0.5 仍高于「真正不确定」的平坦分布。
    "sample_conf_gate": 0.5,
    # ── 思考强度档位（快速/深度/极致，类似 GLM/元宝的思考强度控制）──
    # 仅在 generation(think_mode=...) 显式指定时生效；不传则走默认确定性复现路径。
    # 记忆型 SFT 收敛后每个位置是近似 one-hot 的确定分布，只有 argmax 能复现；
    # 因此所有档位的 gate 必须锁死 0.5（同全局 sample_conf_gate）。任何抬高都会
    # 让「已学会的低 margin 过渡点」改走采样，错一个字就级联崩坏（实测 1.5 正是
    # 注释里写明的「覆盖不到 think 结尾、导致卡死」的失败值）。
    #   budget: 思考 token 预算。当前全部 None：推理期截断 think 会制造训练时
    #           从未见过的前缀（OOD），注入即崩。「短思考」只能靠训练数据里放
    #           短 think 样本，不能靠推理期预算。等有配对数据再启用。
    #   min:    最小思考步数（保留字段，暂全 0）
    #   gate:   置信度门控（必须 0.5，同全局；抬高 = 崩坏）
    #   temp:   采样温度（档位间唯一的诚实差异，区分度很弱）
    #   escape: 是否允许检测到退化后升温逃逸（fast 档关闭，退化即收尾）
    "think_modes": {
        "fast":    {"budget": None, "min": 0, "gate": 0.5, "temp": 0.6, "escape": False},
        "deep":    {"budget": None, "min": 0, "gate": 0.5, "temp": 0.7, "escape": True},
        "extreme": {"budget": None, "min": 0, "gate": 0.5, "temp": 0.8, "escape": True},
    },
    # 软收尾注入已关闭（空字符串）。原「达到 budget 比例注入收尾提示词」的
    # budget forcing 对记忆型 SFT 是 OOD：模型只见过「完整 think → THINK_END」，
    # 没见过「截断 think + 提示词 + THINK_END」，注入即崩。等训练数据里加入
    # 配对（短 think 收尾）样本后再开。
    "think_wrap_text": "",
    "think_wrap_at": 1.0,
    # 字符级模型必须关闭重复惩罚（默认 1.0 = 无惩罚）。
    # 惩罚作用于「单个字符」，而中文里「的/是/在/了」几乎每隔十几字就出现一次，
    # 永远落在 gen_repetition_window 内被持续压制；模型被迫改用生僻字，
    # 长文本越写越乱。实测同一权重下：rp=1.0 前 400 字匹配 97%，rp=1.10 掉到 56%，
    # rp=1.20 掉到 34%。真正的死循环交给 gen_repeat_* 的 n-gram 检测兜底。
    "repetition_penalty": 1.0,
    "gen_repetition_window": 64,   # 重复惩罚只看最近 N 个 token；<=0 表示看全部历史

    # ── 解码侧防退化（封闭盆地检测 + 逃逸 + 长度软收束）──
    # 纯 n-gram 只能识别精确周期（你你你你），对两类真实退化无效：
    #   1) 带变异的高频词复读：the a of and the a of the of ...
    #   2) 训练语料碎片混拼：***:\n ( iros lea t lrr(( periauf ...
    # 这两类在 256 窗口内的 TTR（去重数/总数）会塌到 0.03~0.08。
    # 但字符级词表下「合法长文本」的 TTR 同样很低：实测 answer 段中位 0.125、
    # 最低 0.098，think 段最低 0.109。因此 TTR 阈值不能上调（0.18~0.22 会把
    # 代码段整段误杀），主信号改为 zlib 压缩率：退化文本实测 0.05~0.17，
    # 正常中文技术文本 think 最低 0.49 / answer 最低 0.40，区分度更大。
    # 另注：字符级长文本里「无新 token」会持续数百步（实测 answer 最长 547），
    # 原 80 步无条件判定会把正常长回答整段误杀，现仅在 TTR 极低时兜底。
    "gen_loop_guard_enabled": True,
    "gen_loop_window": 256,        # 统计窗口（token 数）
    "gen_loop_min_steps": 128,     # 前 N 步不做判定，避免开头误伤
    "gen_loop_ttr_thresh": 0.085,  # TTR 低于该值即判定为封闭盆地（实测合法区间下限 0.098）
    "gen_loop_zlib_thresh": 0.30,  # zlib 压缩率低于该值即判定为封闭盆地（主信号）
    # 4-gram 重复率高于该值即判定为封闭盆地。TTR/zlib 对「通顺中文词沙拉」都
    # 不敏感（词沙拉的 TTR≈0.2~0.4、zlib≈0.35~0.5，都高于上面的阈值），但
    # 4-gram 重复率非常敏感：正常中文 4-gram 几乎全唯一（0.02~0.05），词沙拉
    # 会大量重复「时间桶；回源」「self._d」这类片段（0.3~0.6）。
    "gen_loop_gram_thresh": 0.20,
    "gen_loop_no_new_thresh": 80,  # 连续多少步没出现新 token 即判定卡住（仅 TTR<0.06 时生效）
    # 检测到卡住后先「加热逃逸」：关掉置信度门控，给一次跳出盆地的机会。
    # 门控在退化解上恰恰是「防逃逸」的（把高置信 argmax 锁死），必须临时关掉。
    # 升温保持 1.0：对欠拟合模型升温只会更随机，逃逸机制在这里是负收益。
    "gen_loop_escape_temp": 1.0,
    "gen_loop_escape_top_p": 0.98,
    "gen_loop_force_after": 40,    # 逃逸失败累计多少步后强制收尾
    # 生成硬上限：防御性兜底。防止「词沙拉」这类落在现有守卫阈值盲区的新退化
    # 模式跑满整个 max_generate_tokens 变成「永不停」。0 = 不启用。注意不能设
    # 得太小（长样本 think+answer 约 5800 token），否则会截断正常长文本；
    # 它只是最后一道保险，正常靠 4-gram 信号在更早处收尾。
    "gen_hard_cap": 0,

    # 思考 / 回答的结束时机完全由模型自身决定，不做任何长度软收束干预。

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