"""流式数据集训练脚本

数据集目录约 6GB，不能全量加载到内存：
  1. 每个 JSON 文件（一行一条记录）建立「字节偏移索引」并缓存到 dataset/.index/
  2. 训练时随机选文件、随机选偏移、seek 读取单条记录
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from typing import Dict, List, Optional

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

DATASET_DIR = "dataset"
INDEX_DIR = os.path.join(DATASET_DIR, ".index")


def _item_to_entry(item: dict) -> Optional[Dict[str, Optional[str]]]:
    """把原始 JSON 记录转换为训练样本；无效记录返回 None"""
    ask_raw = item.get("ask")
    answer_raw = item.get("answer")
    if ask_raw is None or answer_raw is None:
        return None
    ask = str(ask_raw).strip()
    answer = str(answer_raw).strip()
    if not ask or not answer:
        return None

    think_raw = item.get("think", "")
    think = str(think_raw).strip() if think_raw is not None else ""

    history_raw = item.get("history", [])
    history_context = ""
    if isinstance(history_raw, list) and history_raw:
        parts: List[str] = []
        for msg in history_raw:
            if isinstance(msg, dict):
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                if role == "user":
                    parts.append(f"用户: {content}")
                elif role == "assistant":
                    parts.append(f"助手: {content}")
                else:
                    parts.append(f"{role}: {content}")
            elif isinstance(msg, str):
                parts.append(msg)
        history_context = "\n".join(parts)

    return {
        "ask": ask,
        "think": think,
        "answer": answer,
        "history_context": history_context,
    }


class StreamingDataset:
    """随机访问数据集：偏移索引 + seek 单条读取"""

    def __init__(self, dataset_dir: str = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self.files = sorted(
            os.path.join(dataset_dir, name)
            for name in os.listdir(dataset_dir)
            if name.endswith(".json")
        )
        self._index: Dict[str, List[int]] = {}
        if not self.files:
            logging.error(f"未找到数据集文件: {dataset_dir}")

    def _index_path(self, file_path: str) -> str:
        return os.path.join(INDEX_DIR, os.path.basename(file_path) + ".idx")

    def _get_index(self, file_path: str) -> List[int]:
        """获取文件内所有记录行的字节偏移，首次构建后写入 .index 缓存"""
        cached = self._index.get(file_path)
        if cached is not None:
            return cached

        index_path = self._index_path(file_path)
        if os.path.exists(index_path):
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    offsets = json.load(f)
                self._index[file_path] = offsets
                return offsets
            except (OSError, json.JSONDecodeError):
                pass

        offsets: List[int] = []
        with open(file_path, "rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.lstrip().startswith(b"{"):
                    offsets.append(pos)
        self._index[file_path] = offsets

        try:
            os.makedirs(INDEX_DIR, exist_ok=True)
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(offsets, f)
        except OSError:
            pass

        return offsets

    def _read_entry(self, file_path: str, offset: int) -> Optional[Dict[str, Optional[str]]]:
        with open(file_path, "r", encoding="utf-8") as f:
            f.seek(offset)
            line = f.readline().strip().rstrip(",")
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(item, dict):
            return None
        return _item_to_entry(item)

    def get_random_sample(self, max_attempts: int = 8) -> Dict[str, Optional[str]]:
        """随机抽取一条有效样本"""
        if not self.files:
            raise ValueError("没有可用的数据集文件")

        for _ in range(max_attempts):
            file_path = random.choice(self.files)
            offsets = self._get_index(file_path)
            if not offsets:
                continue
            entry = self._read_entry(file_path, random.choice(offsets))
            if entry is not None:
                return entry

        raise RuntimeError(f"连续 {max_attempts} 次未能抽取到有效样本")


def main() -> None:
    from main import train, save_checkpoint, optimizer

    dataset = StreamingDataset(DATASET_DIR)
    if not dataset.files:
        logging.error("数据集目录为空，训练终止")
        return

    logging.info(f"数据集文件数: {len(dataset.files)}，开始训练")
    rounds = 0

    try:
        while True:
            try:
                sample = dataset.get_random_sample()
            except (RuntimeError, ValueError) as e:
                logging.warning(f"抽取样本失败: {e}")
                time.sleep(1.0)
                continue

            try:
                train(
                    ask=sample["ask"],
                    think=sample["think"] or None,
                    answer=sample["answer"],
                    history_context=sample["history_context"] or None,
                )
            except RuntimeError as e:
                optimizer.zero_grad(set_to_none=True)
                if "out of memory" in str(e).lower():
                    logging.warning("显存不足，跳过该样本")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    logging.warning(f"训练异常: {e}")
                continue

            rounds += 1
            if rounds % 100 == 0:
                logging.info(f"训练轮数: {rounds}")

    except KeyboardInterrupt:
        logging.info("收到中断，保存模型...")
        save_checkpoint(force=True)
        logging.info(f"已保存，训练轮数: {rounds}")


if __name__ == "__main__":
    main()