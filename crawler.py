import threading
import queue
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import random
import time
from collections import deque, OrderedDict
import logging
from datetime import datetime
import os
import json

import string

logger = logging.getLogger(__name__)

_STATE_FILE = 'crawler_state.json'

_TLD_WEIGHTS = {
    "com": 500, "org": 50, "net": 40, "cn": 35, "de": 30, "uk": 28,
    "fr": 25, "ru": 22, "jp": 20, "br": 18, "in": 18, "au": 15,
    "it": 15, "es": 14, "ca": 14, "us": 12, "nl": 12, "pl": 10,
    "ch": 10, "se": 9, "no": 8, "at": 8, "be": 8, "dk": 7, "fi": 7,
    "pt": 7, "cz": 6, "ro": 6, "hu": 6, "gr": 6, "ie": 6, "kr": 6,
    "mx": 8, "ar": 7, "cl": 6, "co": 8, "pe": 5, "ve": 4, "tw": 8,
    "hk": 7, "sg": 7, "my": 5, "th": 5, "vn": 4, "ph": 4, "id": 5,
    "pk": 4, "bd": 3, "za": 5, "ng": 3, "eg": 3, "ke": 3, "ma": 3,
    "io": 15, "me": 8, "cc": 6, "tv": 6, "info": 8, "biz": 5,
    "app": 12, "dev": 10, "ai": 10, "tech": 6, "xyz": 5, "top": 5,
    "site": 4, "online": 4, "club": 3, "live": 3, "pro": 3,
    "sk": 4, "bg": 4, "hr": 3, "si": 2, "ee": 2, "lv": 2, "lt": 2,
    "lu": 2, "mt": 1, "cy": 2, "wiki": 3, "code": 3, "run": 2,
    "fun": 2, "win": 2, "one": 2, "world": 2, "life": 2,
    "ec": 2, "bo": 1, "py": 2, "uy": 1, "tz": 1, "gh": 1, "et": 1,
    "sn": 1, "cm": 1, "lab": 2,
}
_TLDS = list(_TLD_WEIGHTS.keys())
_TLD_WEIGHT_LIST = [_TLD_WEIGHTS[t] for t in _TLDS]


def _generate_random_url():
    """完全随机生成一个URL，如 https://www.a7xk2m.com
    TLD按真实网页出现频率加权采样，com概率最高
    """
    length = random.randint(3, 30)
    chars = string.ascii_lowercase + string.digits
    name = ''.join(random.choice(chars) for _ in range(length))
    tld = random.choices(_TLDS, weights=_TLD_WEIGHT_LIST, k=1)[0]
    prefix = random.choice(["www.", ""])
    return f"https://{prefix}{name}.{tld}"


class WebCrawler:
    """增量递归爬虫系统
    
    特性：
    - 从随机种子URL开始爬取
    - 自动解析HTML中的所有链接，未爬取过的递归加入队列
    - 队列空时自动补充随机种子URL
    - 支持Ctrl+C优雅退出
    - 增量爬取：已访问/失败的URL不会重复爬取
    """

    def __init__(self,
                 seed_urls=None,
                 queue_threshold=5,
                 max_workers=4,
                 max_retries=3,
                 timeout=10,
                 max_cache_size=100,
                 max_sub_urls_per_page=20):
        self.queue_threshold = queue_threshold
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.timeout = timeout
        self.max_cache_size = max_cache_size
        self.max_sub_urls_per_page = max_sub_urls_per_page

        self.url_queue = queue.Queue(maxsize=10000)
        self.visited_urls = OrderedDict()
        self.failed_urls = OrderedDict()
        self._MAX_URL_SET_SIZE = 100000
        self._thread_local = threading.local()

        self.cache = deque(maxlen=max_cache_size)
        self.cache_lock = threading.Lock()
        self.url_lock = threading.Lock()

        self.is_running = False
        self.stop_event = threading.Event()
        # 用显式 daemon 线程替代 ThreadPoolExecutor：后者的工作线程是非 daemon，
        # 解释器退出时 atexit 会 join 它们，若线程还阻塞在网络请求里，Ctrl+C
        # 之后进程会「假死」数秒甚至更久，并在此期间继续打印爬虫日志。
        self._workers: list[threading.Thread] = []

        self._attempt_count = 0
        self._success_count = 0
        self._fail_count = 0
        self._stats_lock = threading.Lock()

        self.load_state()

        if seed_urls:
            if isinstance(seed_urls, str):
                seed_urls = [seed_urls]
            for url in seed_urls:
                if not url.startswith(('http://', 'https://')):
                    url = 'https://' + url
                with self.url_lock:
                    if url not in self.visited_urls and url not in self.failed_urls:
                        try:
                            self.url_queue.put_nowait(url)
                        except queue.Full:
                            pass
        elif self.url_queue.qsize() == 0:
            seeds = []
            for _ in range(3):
                seed = _generate_random_url()
                try:
                    self.url_queue.put_nowait(seed)
                except queue.Full:
                    break
                seeds.append(seed)
            print(f"[Crawler] 随机生成种子URL: {', '.join(seeds)}", flush=True)

        self._start_threads()

    def _start_threads(self):
        self.is_running = True
        for index in range(self.max_workers):
            worker = threading.Thread(
                target=self._crawler_worker,
                name=f"CrawlerWorker-{index}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)
        threading.Thread(
            target=self._queue_manager, name="CrawlerQueueManager", daemon=True
        ).start()

    def _log(self, message: str) -> None:
        """停止请求后不再打印爬虫日志，避免 Ctrl+C 后仍持续刷屏"""
        if self.stop_event.is_set():
            return
        print(message, flush=True)

    def _crawler_worker(self):
        while self.is_running and not self.stop_event.is_set():
            try:
                try:
                    url = self.url_queue.get(timeout=1)
                except queue.Empty:
                    continue

                with self.url_lock:
                    if url in self.visited_urls or url in self.failed_urls:
                        self.url_queue.task_done()
                        continue
                    self.visited_urls[url] = True

                with self._stats_lock:
                    self._attempt_count += 1
                    attempt_num = self._attempt_count

                success = self._fetch_and_parse(url)

                if success:
                    with self.url_lock:
                        if len(self.visited_urls) > self._MAX_URL_SET_SIZE:
                            while len(self.visited_urls) > self._MAX_URL_SET_SIZE // 2:
                                self.visited_urls.popitem(last=False)
                    with self._stats_lock:
                        self._success_count += 1
                else:
                    with self.url_lock:
                        self.visited_urls.pop(url, None)
                        self.failed_urls[url] = True
                        if len(self.failed_urls) > self._MAX_URL_SET_SIZE:
                            while len(self.failed_urls) > self._MAX_URL_SET_SIZE // 2:
                                self.failed_urls.popitem(last=False)
                    with self._stats_lock:
                        self._fail_count += 1

                self.url_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                logger.warning(f"爬虫工作线程异常: {e}", exc_info=True)

    def _get_headers(self):
        user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/120.0.0.0',
            'Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Mobile/15E148 Safari/604.1',
        ]

        headers = {
            'User-Agent': random.choice(user_agents),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate',
            'DNT': '1',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0',
        }
        return headers

    def _is_valid_url(self, url):
        try:
            result = urlparse(url)
            if result.scheme not in ['http', 'https']:
                return False
            if not result.netloc:
                return False
            path = result.path.lower()
            if any(ext in path for ext in [
                '.pdf', '.jpg', '.jpeg', '.png', '.gif', '.svg', '.ico',
                '.mp3', '.mp4', '.avi', '.mov', '.wmv', '.flv',
                '.zip', '.rar', '.7z', '.tar', '.gz',
                '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
                '.exe', '.dmg', '.apk', '.iso',
                '.css', '.js', '.json', '.xml', '.rss', '.atom',
            ]):
                return False
            if any(skip in url.lower() for skip in [
                'mailto:', 'tel:', 'javascript:', 'data:',
                'login', 'signin', 'signup', 'register',
                'logout', 'signout',
                'facebook.com/login', 'twitter.com/login',
                'accounts.google.com',
            ]):
                return False
            return True
        except Exception:
            return False

    def _get_session(self):
        """每个worker线程复用一个Session，保持keep-alive"""
        session = getattr(self._thread_local, 'session', None)
        if session is None:
            session = requests.Session()
            self._thread_local.session = session
        return session

    def _fetch_and_parse(self, url):
        # 已请求停止时直接返回：不再发起新的网络请求，也不再打印日志
        if self.stop_event.is_set():
            return False
        try:
            time.sleep(random.uniform(0.1, 0.5))
            if self.stop_event.is_set():
                return False

            headers = self._get_headers()
            session = self._get_session()
            session.headers.update(headers)
            response = session.get(
                url,
                headers=headers,
                timeout=self.timeout,
                allow_redirects=True,
                verify=True,
                stream=True
            )
            try:
                response.raise_for_status()
                content = b''
                for chunk in response.iter_content(chunk_size=65536):
                    content += chunk
                    # 长响应体分块下载时也能及时响应停止请求
                    if self.stop_event.is_set():
                        return False
            finally:
                response.close()

            content_type = response.headers.get('Content-Type', '')
            if 'text/html' not in content_type and 'text/plain' not in content_type:
                self._log(f"[Crawler] ✗ {url} → 非HTML内容: {content_type[:50]}")
                return False

            soup = BeautifulSoup(content, 'html.parser')

            links = soup.find_all('a', href=True)
            sub_urls = []

            for link in links:
                href = link['href']
                absolute_url = urljoin(url, href)

                if '#' in absolute_url:
                    absolute_url = absolute_url.split('#')[0]
                if '?' in absolute_url and len(absolute_url) > 500:
                    absolute_url = absolute_url.split('?')[0]
                if len(absolute_url) > 500:
                    continue

                if self._is_valid_url(absolute_url):
                    with self.url_lock:
                        if absolute_url not in self.visited_urls and absolute_url not in self.failed_urls:
                            sub_urls.append(absolute_url)

            random.shuffle(sub_urls)
            added_count = 0
            for sub_url in sub_urls[:self.max_sub_urls_per_page]:
                with self.url_lock:
                    if sub_url not in self.visited_urls and sub_url not in self.failed_urls:
                        try:
                            self.url_queue.put_nowait(sub_url)
                        except queue.Full:
                            continue
                        added_count += 1

            cleaned_content = self._clean_html(soup)

            if not cleaned_content or len(cleaned_content.strip()) < 50:
                self._log(f"[Crawler] ✗ {url} → 内容过短({len(cleaned_content.strip())}字符)")
                return False

            self._add_to_cache({
                'url': url,
                'title': soup.title.string.strip() if soup.title and soup.title.string else 'N/A',
                'content': cleaned_content,
                'timestamp': datetime.now().isoformat(),
                'sub_urls_found': len(sub_urls),
                'sub_urls_added': added_count,
            })

            with self._stats_lock:
                rate = self._success_count / max(self._attempt_count, 1) * 100
            self._log(f"[Crawler] ✓ {url} → {len(cleaned_content)}字符, {len(sub_urls)}链接, +{added_count}入队 (成功率{rate:.1f}%)")
            return True

        except requests.exceptions.ConnectionError as e:
            reason = str(e)
            if "Name or service not known" in reason or "getaddrinfo failed" in reason:
                short = "DNS失败(域名不存在)"
            elif "Connection refused" in reason:
                short = "连接被拒绝"
            elif "timed out" in reason:
                short = "连接超时"
            else:
                short = reason[:60]
            self._log(f"[Crawler] ✗ {url} → {short}")
            return False
        except requests.exceptions.TooManyRedirects:
            self._log(f"[Crawler] ✗ {url} → 重定向过多")
            return False
        except requests.RequestException as e:
            self._log(f"[Crawler] ✗ {url} → 请求错误: {str(e)[:60]}")
            return False
        except Exception as e:
            self._log(f"[Crawler] ✗ {url} → 解析错误: {str(e)[:60]}")
            return False

    def _clean_html(self, soup):
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe', 'noscript']):
            tag.decompose()

        for tag in soup.find_all(['div', 'section', 'article']):
            if tag.get('role') in ['navigation', 'banner', 'contentinfo', 'complementary']:
                tag.decompose()

        text = soup.get_text(separator='\n')

        lines = []
        for line in text.splitlines():
            line = line.strip()
            if line and len(line) > 2:
                lines.append(line)

        text = '\n'.join(lines)
        return text

    def _queue_manager(self):
        while self.is_running and not self.stop_event.is_set():
            try:
                current_size = self.url_queue.qsize()

                if current_size < self.queue_threshold:
                    new_urls = []
                    for _ in range(max(1, self.queue_threshold - current_size)):
                        url = _generate_random_url()
                        try:
                            self.url_queue.put_nowait(url)
                        except queue.Full:
                            break
                        new_urls.append(url)
                    if new_urls:
                        self._log(f"[Crawler] 队列不足({current_size}), 补充{len(new_urls)}个随机URL: {new_urls[0]}...")

                time.sleep(5)

            except Exception as e:
                logger.warning(f"队列管理线程异常: {e}", exc_info=True)

    def _add_to_cache(self, data):
        with self.cache_lock:
            self.cache.append(data)

    def get(self, timeout=10):
        start_time = time.time()
        while True:
            # 停止后立即返回 None，让主循环马上进入保存/退出分支
            if self.stop_event.is_set():
                return None
            with self.cache_lock:
                if len(self.cache) > 0:
                    data = self.cache.popleft()
                    return data['content']
            if time.time() - start_time > timeout:
                return None
            time.sleep(0.1)

    def get_with_meta(self, timeout=10):
        start_time = time.time()
        while True:
            with self.cache_lock:
                if len(self.cache) > 0:
                    return self.cache.popleft()
            if time.time() - start_time > timeout:
                return None
            time.sleep(0.1)

    def get_batch(self, count=10, timeout=30):
        result = []
        start_time = time.time()
        while len(result) < count:
            if time.time() - start_time > timeout:
                break
            data = self.get(timeout=1)
            if data:
                result.append(data)
            else:
                time.sleep(0.5)
        return result

    def get_status(self):
        with self._stats_lock:
            attempt = self._attempt_count
            success = self._success_count
            fail = self._fail_count
            rate = success / max(attempt, 1) * 100
        return {
            'queue_size': self.url_queue.qsize(),
            'visited_count': len(self.visited_urls),
            'failed_count': len(self.failed_urls),
            'cache_size': len(self.cache),
            'attempt_count': attempt,
            'success_count': success,
            'fail_count': fail,
            'success_rate': rate,
        }

    def add_seed_url(self, url):
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        with self.url_lock:
            if url not in self.visited_urls and url not in self.failed_urls:
                try:
                    self.url_queue.put_nowait(url)
                except queue.Full:
                    pass

    def add_seed_urls(self, urls):
        for url in urls:
            self.add_seed_url(url)

    def save_state(self):
        """持久化爬虫状态到 crawler_state.json，用于断点续爬"""
        try:
            with self.url_lock:
                state = {
                    'visited_urls': list(self.visited_urls.keys()),
                    'failed_urls': list(self.failed_urls.keys()),
                    'url_queue': list(self.url_queue.queue),
                }
            tmp_file = _STATE_FILE + '.tmp'
            with open(tmp_file, 'w', encoding='utf-8') as f:
                json.dump(state, f)
            os.replace(tmp_file, _STATE_FILE)
        except Exception as e:
            logger.warning(f"保存爬虫状态失败: {e}", exc_info=True)

    def load_state(self):
        """从 crawler_state.json 恢复爬虫状态，文件不存在或损坏则静默忽略"""
        try:
            with open(_STATE_FILE, 'r', encoding='utf-8') as f:
                state = json.load(f)
            with self.url_lock:
                for url in state.get('visited_urls', []):
                    self.visited_urls[url] = True
                for url in state.get('failed_urls', []):
                    self.failed_urls[url] = True
                for url in state.get('url_queue', []):
                    if url not in self.visited_urls and url not in self.failed_urls:
                        try:
                            self.url_queue.put_nowait(url)
                        except queue.Full:
                            break
            print(f"[Crawler] 已恢复状态: 已访问{len(self.visited_urls)}, "
                  f"失败{len(self.failed_urls)}, 队列{self.url_queue.qsize()}", flush=True)
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning(f"加载爬虫状态失败: {e}", exc_info=True)

    def request_stop(self) -> None:
        """仅置位停止标志：让 get() 立刻返回、工作线程尽快收尾

        与 stop() 分开，是为了在信号处理器里可以「非阻塞」地叫停爬虫，
        避免在信号处理期间做保存文件 / join 线程这类可能阻塞的操作。
        """
        self.is_running = False
        self.stop_event.set()

    def stop(self, timeout=2.0):
        self.request_stop()

        self.save_state()

        # join 必须有上限：工作线程可能还卡在 socket 超时（默认 10s）里，
        # 无限等待会让 Ctrl+C 后的退出流程被拖住，用户感知就是「退不掉」。
        deadline = time.time() + timeout
        for worker in self._workers:
            remaining = max(0.0, deadline - time.time())
            if remaining <= 0:
                break
            worker.join(timeout=remaining)

        print("[Crawler] 爬虫已停止", flush=True)

    def __del__(self):
        if self.is_running:
            self.stop()