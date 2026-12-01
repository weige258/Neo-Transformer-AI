"""训练损失记录（极简版）

train_web.py 使用 get_loss()，main.py 使用 record_loss()。
"""

import threading
import time

from config import CONFIG

total_loss = 0.0
record_count = 0
record_interval = max(1, int(CONFIG.get("record_interval", 1000)))
_lock = threading.Lock()


def record_loss(loss: float) -> None:
    """累计 loss，每满 record_interval 次写入 record.txt"""
    global total_loss, record_count
    with _lock:
        total_loss += float(loss)
        record_count += 1
        if record_count < record_interval:
            return
        avg_loss = total_loss / record_count
        total_loss = 0.0
        record_count = 0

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