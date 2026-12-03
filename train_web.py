"""网页爬虫在线训练脚本

特性：
- 从随机种子URL开始爬取，自动递归发现新链接
- Ctrl+C 优雅退出：保存模型
- 健壮异常处理：训练永不退出（除Ctrl+C）
"""

import torch
import logging
import os
import time
import signal

from crawler import WebCrawler

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

crawler: WebCrawler | None = None

local_training_rounds = 0
save_interval = 1000
empty_poll_sleep = 2.0


def _create_crawler() -> WebCrawler:
    global crawler
    if crawler is None:
        crawler = WebCrawler(max_workers=4, max_sub_urls_per_page=20)
    return crawler

_train_fn = None
_gen_fn = None
_model_obj = None
_optimizer_obj = None

_shutdown_requested = False
_consecutive_oom = 0


def _is_oom_like(message: str) -> bool:
    """按消息判断是否显存不足（驱动层 OOM 只是普通 RuntimeError）"""
    text = message.lower()
    return "out of memory" in text or "outofmemory" in text


def _release_gpu_memory() -> None:
    """释放主机内存与显存分配器缓存"""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def _cuda_alive() -> bool:
    """试探 CUDA 上下文是否仍可用

    驱动层 OOM（「CUDA error: out of memory」）是异步报错，一旦上下文进入
    错误态，后续每个算子都会立刻失败。此时继续循环只会空转（任务管理器里
    GPU 占用 0%），必须保存模型并重启进程，否则永远训不进去。
    """
    try:
        probe = torch.zeros(1, device="cuda")
        probe.add_(1.0)
        torch.cuda.synchronize()
        return True
    except Exception:
        return False


def _interruptible_sleep(seconds: float) -> None:
    """可被 Ctrl+C 打断的睡眠：分片等待并检查退出标志

    直接用 time.sleep(2) 会让退出多等最多 2 秒；这里以 0.1s 为粒度，
    一旦收到退出请求立刻返回。
    """
    deadline = time.time() + seconds
    while time.time() < deadline:
        if _shutdown_requested:
            return
        time.sleep(min(0.1, max(0.0, deadline - time.time())))


def _hard_exit() -> None:
    """保存模型与爬虫状态后强制退出进程

    用 os._exit 而非 sys.exit：后者抛出 SystemExit 后仍要走解释器关闭流程，
    若还有非 daemon 线程/atexit 回调在等网络请求，进程会「假死」。
    """
    try:
        _save_checkpoint()
    except Exception as e:
        logging.error(f"退出前保存模型失败: {e}")
    try:
        if crawler is not None:
            # timeout=0：只保存状态、不 join 工作线程（它们是 daemon，随进程一起结束）
            crawler.stop(timeout=0.0)
    except Exception as e:
        logging.error(f"退出前停止爬虫失败: {e}")
    logging.info("训练已停止，再见！")
    for handler in logging.root.handlers:
        try:
            handler.flush()
        except Exception:
            pass
    os._exit(0)


def _signal_handler(sig, frame):
    global _shutdown_requested
    # 第一次 Ctrl+C：请求协作式停止（置标志 + 叫停爬虫），让主循环尽快收尾
    if not _shutdown_requested:
        _shutdown_requested = True
        print("\n\n[Ctrl+C] 收到退出信号，正在保存模型和爬虫状态...", flush=True)
        # 立刻叫停爬虫：get() 会马上返回 None，工作线程也不再打印日志
        if crawler is not None:
            try:
                crawler.request_stop()
            except Exception:
                pass
        # 让正在跑的 train()/generation() 在下一个安全点提前退出
        try:
            import main as _main
            _main.request_abort()
        except Exception:
            pass
        return
    # 第二次 Ctrl+C：不再等待任何收尾，立即保存并硬退出
    print("\n[Ctrl+C] 再次收到退出信号，立即保存并退出...", flush=True)
    _hard_exit()


signal.signal(signal.SIGINT, _signal_handler)


def _lazy_import():
    global _train_fn, _gen_fn, _model_obj, _optimizer_obj
    if _train_fn is None:
        from main import train, generation, model, optimizer
        _train_fn, _gen_fn, _model_obj, _optimizer_obj = train, generation, model, optimizer


def _save_checkpoint():
    if _model_obj is None:
        return
    tmp_path = "model.pth.tmp"
    try:
        # 先写临时文件再原子替换：Ctrl+C 时若直接写 model.pth 到一半被打断，
        # 会留下一个损坏的权重文件，下次启动直接加载失败。
        torch.save(obj=_model_obj.state_dict(), f=tmp_path)
        os.replace(tmp_path, "model.pth")
        logging.info(f"模型已保存, 训练轮数: {local_training_rounds}")
    except Exception as e:
        logging.error(f"保存模型失败: {e}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _print_status():
    if crawler is None:
        logging.info("爬虫尚未初始化，无法显示状态。")
        return
    status = crawler.get_status()
    logging.info(
        f"训练轮数: {local_training_rounds} | "
        f"尝试: {status['attempt_count']} | "
        f"成功: {status['success_count']} | "
        f"失败: {status['fail_count']} | "
        f"成功率: {status['success_rate']:.1f}% | "
        f"队列: {status['queue_size']} | "
        f"缓存: {status['cache_size']}"
    )


_wait_counter = 0

def main() -> None:
    global _wait_counter, local_training_rounds, _consecutive_oom

    _create_crawler()

    while True:
        # 任何一次循环回到顶部都先检查退出标志，收到请求则立刻保存并硬退出
        if _shutdown_requested:
            _hard_exit()

        try:
            text = crawler.get(timeout=5)

            # 信号处理器会把爬虫叫停，get() 随即返回 None；此处立即响应退出，
            # 不再走「等待网页内容」分支多等一个轮询周期
            if _shutdown_requested:
                _hard_exit()

            if text is None:
                _wait_counter += 1
                if _wait_counter % 10 == 1:
                    status = crawler.get_status()
                    logging.info(
                        f"等待网页内容... (已等{_wait_counter * empty_poll_sleep:.0f}秒) | "
                        f"尝试:{status['attempt_count']} 成功:{status['success_count']} "
                        f"成功率:{status['success_rate']:.1f}% | "
                        f"队列:{status['queue_size']} 缓存:{status['cache_size']}"
                    )
                _interruptible_sleep(empty_poll_sleep)
                continue

            _wait_counter = 0

            _lazy_import()
            train, generation, model = _train_fn, _gen_fn, _model_obj

            if not text or len(text.strip()) < 20:
                logging.info(f"跳过: 内容过短({len(text.strip()) if text else 0}字符)")
                continue

            if _shutdown_requested:
                _hard_exit()

            logging.info(f"开始训练: {len(text)}字符内容")

            try:
                train(answer=text)
            except RuntimeError as e:
                error_msg = str(e)
                if _is_oom_like(error_msg):
                    _consecutive_oom += 1
                    logging.warning(
                        f"CUDA OOM（连续第 {_consecutive_oom} 次），释放显存后继续"
                    )
                    _release_gpu_memory()
                    # 上下文已损坏时继续循环只会无限空转（GPU 占用 0%），
                    # 保存模型并退出，由用户重启进程重新拿到干净的上下文
                    if not _cuda_alive():
                        logging.critical(
                            "CUDA 上下文已损坏（驱动层 OOM 后不可恢复），"
                            "保存模型并退出进程，请重新启动训练"
                        )
                        _hard_exit()
                    # 连续 OOM 说明窗口仍偏大：把收缩结果持久化，
                    # 否则每个样本都会按旧的大窗口白跑一遍
                    if _consecutive_oom >= 2:
                        try:
                            import main as _main
                            _main.force_shrink_train_window()
                        except Exception:
                            pass
                    if _optimizer_obj is not None:
                        _optimizer_obj.zero_grad(set_to_none=True)
                    continue
                elif "nan" in error_msg.lower():
                    logging.error(f"NaN训练错误，跳过此样本")
                    _optimizer_obj.zero_grad(set_to_none=True)
                    continue
                else:
                    logging.error(f"训练RuntimeError: {e}，跳过此样本")
                    _optimizer_obj.zero_grad(set_to_none=True)
                    continue
            except Exception as e:
                logging.error(f"训练异常: {e}，跳过此样本")
                if _optimizer_obj is not None:
                    _optimizer_obj.zero_grad(set_to_none=True)
                continue

            _consecutive_oom = 0
            local_training_rounds += 1

            if local_training_rounds % 50 == 0:
                _print_status()
                try:
                    import record
                    avg_loss = record.get_loss()
                    logging.info(f"当前平均Loss: {avg_loss:.6f}")
                except Exception:
                    pass

            if local_training_rounds % save_interval == 0:
                _save_checkpoint()

            print("*" * 100, flush=True)
            _interruptible_sleep(0.05)

        except KeyboardInterrupt:
            # 信号处理器已接管 SIGINT，这里只是兜底
            _hard_exit()

        except MemoryError as e:
            logging.error(f"内存不足: {e}，清理后继续...")
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _interruptible_sleep(5)
            continue

        except Exception as e:
            logging.error(f"Web训练循环异常: {e}")
            _interruptible_sleep(2)
            continue


if __name__ == '__main__':
    main()