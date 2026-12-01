"""训练损失记录（极简版）

train_web.py 使用 get_loss()，main.py 使用 record_loss()。

写盘触发条件（满足任一即写）：累计满 record_interval 条，或距上次写盘
超过 record_interval_seconds 秒。避免短样本训练时记录过于频繁。
"""

import threading
import time

from config import CONFIG

total_loss = 0.0
record_count = 0
record_interval = max(1, int(CONFIG.get("record_interval", 1000)))
record_interval_seconds = max(1.0, float(CONFIG.get("record_interval_seconds", 600)))
_lock = threading.Lock()
_last_write = time.monotonic()


def record_loss(loss: float) -> None:
    """累计 loss；满 N 条或满 N 秒才写入 record.txt"""
    global total_loss, record_count, _last_write
    with _lock:
        total_loss += float(loss)
        record_count += 1
        now = time.monotonic()
        reached_count = record_count >= record_interval
        reached_time = (now - _last_write) >= record_interval_seconds
        if not (reached_count or reached_time):
            return
        avg_loss = total_loss / record_count
        total_loss = 0.0
        record_count = 0
        _last_write = now

    try:
        with open("record.txt", "a", encoding="utf-8") as f:
            f.write(
                f"<time>{time.strftime('%Y/%m/%d %H:%M:%S')}</time>"
                f"<avg_loss>{avg_loss:.6f}</avg_loss>\n"
            )
        print(f"[record] avg_loss={avg_loss:.6f}", flush=True)
    except OSError as e:
        print(f"[record] 写入失败: {e}", flush=True)


def get_loss() -> float:
    """当前窗口平均 loss；尚无记录时返回 10.0"""
    with _lock:
        return total_loss / record_count if record_count > 0 else 10.0