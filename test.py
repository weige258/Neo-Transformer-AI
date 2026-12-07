from main import generation, train

long_ask = "我们需要在 Python 服务里实现一个线程安全的本地缓存层，要求同时支持容量上限、条目过期、并发读写和命中率监控。请给出完整的实现方案和实际代码，并说明并发一致性与过期回收各自的关键细节。"

long_think = """先把需求拆开。缓存要同时满足容量上限、条目过期、线程安全、命中率可观测。容量和过期是两个独立的淘汰维度，混在一起会互相干扰，所以内部结构上必须各管一摊，再在条目层面共享同一份数据。

先定条目结构。链表节点本身携带键、值和过期时间，字典只存指向节点的引用，这样摘链就完成回收，不会出现链表和字典两处不同步导致的泄漏。节点定义大概是：

class Node:
    __slots__ = ('key', 'value', 'expire_at', 'prev', 'next')

用 __slots__ 是为了省内存，缓存条目数量大时这部分开销很可观，去掉它每个节点会多出一个字典。

容量淘汰用 LRU，要求访问和淘汰都是 O(1)。标准结构是哈希表加双向链表，表头放最近访问的条目，表尾放最久未访问的条目。淘汰时摘掉尾部节点并同步删除字典键：

def _evict(self):
    node = self._tail.prev
    self._unlink(node)
    del self._data[node.key]

整个过程不涉及任何遍历，是常数时间。

过期用 TTL。每个条目记录过期时间点，读取时先判断是否过期：

if node.expire_at is not None and now >= node.expire_at:
    self._unlink(node)
    del self._data[key]
    return None

这是惰性删除，好处是不需要额外线程，坏处是过期条目会长期占着容量，所以还要一个周期清扫兜底，否则容量会被大量已过期但从未再被访问的条目吃满。

时间源必须用单调时钟：

now = time.monotonic()

用系统时间做 TTL 判断，一旦遇到时间回拨，会让条目永远不过期或者立刻全部过期，这类问题在容器和虚拟机上尤其常见，因为宿主机的时钟调整会传导进来，换成单调时钟就能彻底避免。

线程安全用全局锁加短临界区。临界区里只做指针操作和字典查找，绝不做 IO 或者序列化：

with self._lock:
    node = self._data.get(key)

真正的瓶颈往往不是锁本身，而是临界区里做了 IO。正确的顺序是先把临界区压缩到最小，再考虑是否分段，反过来做通常白费力气，因为分段之后临界区里仍然有 IO，并发度提升非常有限。

读写锁在 LRU 上有个陷阱：读取操作会更新链表顺序，本质上是写操作，所以读也必须拿写锁，读写锁在这里直接退化成互斥锁，还额外多一层锁开销，不如直接用普通互斥锁。

读路径的完整写法是先查字典、判断过期、再移到表头：

with self._lock:
    node = self._data.get(key)
    if node is None:
        self._miss += 1
        return None
    if time.monotonic() >= node.expire_at:
        self._unlink(node)
        del self._data[key]
        self._miss += 1
        return None
    self._unlink(node)
    self._front(node)
    self._hit += 1
    return node.value

命中计数也放在锁内，放到锁外会出现短暂不一致，看起来像逻辑错误，排查时很容易误判成缓存逻辑写错了。

写路径先判存在。存在就更新值和过期时间并移到表头，不存在就新建节点插入表头，然后检查容量：

while len(self._data) > self._cap:
    tail = self._tail.prev
    if tail is self._head:
        break
    self._unlink(tail)
    del self._data[tail.key]
    self._evict += 1

容量要双限制。条目数和字节数任一超限都触发淘汰，同时给单个对象设大小上限，超过的直接拒绝入缓存，避免大对象把分配器打出大量碎片，导致总空闲内存足够却分配失败。字节账在写入前就要算清楚：

if len(raw) > self._max_item:
    return False
self._bytes += len(raw)
while self._bytes > self._max_bytes:
    tail = self._tail.prev
    self._bytes -= tail.size
    self._unlink(tail)
    del self._data[tail.key]

淘汰时字节账必须和链表摘除同步扣减，漏掉一次就会让账越算越大，最后明明内存还够却一直触发淘汰，这种偏差在长时间运行后才会明显。

回源必须单飞。以键为索引维护一个正在回源的映射，同键后来的请求等待同一个结果：

with self._lock:
    fut = self._inflight.get(key)
    leader = fut is None
    if leader:
        fut = Future()
        self._inflight[key] = fut
if not leader:
    return fut.result()

回源结束后必须唤醒所有等待者并删除记录，特别注意失败时也要唤醒，否则等待线程会永久挂起，这种故障压测时很难复现，但生产上会直接表现为请求超时堆积。

单飞回填的完整流程是：先取锁判断是否已有在飞请求，没有就注册并作为 leader 去回源，回源成功先写缓存再置结果，失败也要清掉在飞记录并唤醒等待者：

try:
    value = loader(key)
    self.put(key, value, ttl)
    fut.set_result(value)
finally:
    with self._lock:
        self._inflight.pop(key, None)

准入判断能缓解扫描型访问。新键必须第二次被访问才允许进入主缓存，这样全表扫描产生的一次性键就进不来，热数据不会被一次扫描清空，命中率不会瞬间归零。

周期清扫不要每次全表扫描。按时间桶组织条目，把同一批写入的条目放在同一个桶里，清扫时只检查最早的几个桶，这样清扫成本和写入速率相关，而不是和容量线性相关：

def sweep(self):
    now = time.monotonic()
    with self._lock:
        node = self._head.next
        while node is not self._tail:
            nxt = node.next
            if node.expire_at <= now:
                self._unlink(node)
                del self._data[node.key]
            node = nxt

这段是最直观的全量清扫，桶化版本就是在外层再套一层时间索引，语义完全一样，只是把扫描范围缩小到最早的那几个桶。

多实例场景用版本号或者失效广播保证最终一致，不要强求强一致。单机缓存各自为政时，某个实例写入新值后其他实例仍然读旧值，用户会看到数据在实例之间来回跳变，版本号能把这个窗口压到可接受范围。

监控要同时看命中率骤降、淘汰速率飙升、回源延迟抬升这三类指标。三者往往互为因果，命中率下降导致回源增加，回源变慢导致请求堆积，堆积又进一步降低命中率，最终形成雪崩，所以三个指标必须放在同一张图上一起看，才能判断因果方向。

降级路径要提前设计好。缓存整体不可用时，明确选择限流还是直接穿透：

if not cache_ok():
    if limiter.allow():
        return backend.fetch(key)
    raise ServiceUnavailable()

这两种选择要有明确的开关和阈值，不能等故障发生了再临时决定，临时决策在压力下几乎总是错的，因为人在压力下会倾向于选看起来最快的方案，而最快往往就是直接穿透，正好把后端打挂。

序列化格式会同时影响成本和兼容性。用 JSON 直观但体积大解析慢，用二进制体积小但要处理版本演进，新增字段必须可选，删除字段要保留占位，否则老客户端遇到新格式会直接解析失败，这类问题往往在灰度发布时才暴露。

测试要同时覆盖并发与时间两个维度。并发测试用多线程压测并断言最终一致性；时间相关的逻辑最好把时钟抽象成可注入的接口，测试里直接推进虚拟时间，比用 sleep 等待稳定得多，也快几个数量级。

关于容量与并发的交互还有一个细节。淘汰时如果正好有其他线程在读取被淘汰的条目，必须保证读到的要么是完整值，要么是明确未命中，不能读到半删除的中间状态，这一点靠锁内原子完成摘链和字典删除来保证。

键的设计也会影响实际效果。用很长的字符串做键会让哈希和比较都变慢，可以在入口处把结构化参数拼成稳定的短键，但拼接顺序和分隔符不能产生歧义，否则不同请求会被错误合并成同一个缓存项，这类错误在线上表现为间歇性的数据错乱。

最后是默认值。默认容量、默认 TTL、默认是否开启准入判断，这三项决定了绝大多数人第一次使用的体验，默认值一定要保守，宁可命中率低一点，也不要把后端打挂，后者造成的故障远比前者严重。"""

long_answer = """用哈希表加双向链表实现 O(1) 的 LRU，节点自带键值与过期时间，字典只存节点引用，摘链即完成回收：

import threading
import time

class Node:
    __slots__ = ('key', 'value', 'expire_at', 'prev', 'next')

    def __init__(self, key=None, value=None, expire_at=0.0):
        self.key, self.value, self.expire_at = key, value, expire_at
        self.prev = self.next = None

class TTLCache:
    def __init__(self, capacity=1024, default_ttl=60.0):
        self._cap = capacity
        self._ttl = default_ttl
        self._data = {}
        self._head = Node()
        self._tail = Node()
        self._head.next = self._tail
        self._tail.prev = self._head
        self._lock = threading.Lock()

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _front(self, node):
        node.prev, node.next = self._head, self._head.next
        node.next.prev = node
        self._head.next = node

    def get(self, key):
        now = time.monotonic()
        with self._lock:
            node = self._data.get(key)
            if node is None:
                return None
            if now >= node.expire_at:
                self._unlink(node)
                del self._data[key]
                return None
            self._unlink(node)
            self._front(node)
            return node.value

    def put(self, key, value):
        expire = time.monotonic() + self._ttl
        with self._lock:
            node = self._data.get(key)
            if node is not None:
                node.value = value
                node.expire_at = expire
                self._unlink(node)
                self._front(node)
                return
            node = Node(key, value, expire)
            self._data[key] = node
            self._front(node)
            while len(self._data) > self._cap:
                tail = self._tail.prev
                self._unlink(tail)
                del self._data[tail.key]

关键点：TTL 用 time.monotonic 判断，避免时钟回拨让条目永不过期或瞬间全部过期；读会更新链表顺序，本质是写，所以读写共用同一把锁，临界区只做指针和字典操作，绝不做 IO；惰性删除只保证读路径正确，过期但不再被访问的条目靠周期清扫兜底，清扫按时间桶组织只扫最早的几个桶；回源用单飞，失败也必须清理在飞记录并唤醒等待者，否则等待线程永久挂起。"""

print(f"长文本: 思维链 {len(long_think)} 字符 / 回答 {len(long_answer)} 字符")

for i in range(50):
    # 纯文本训练示例：垂直领域对话提示模板
    train(None, None, "这是一个简单测试", None)

    # CoT示例1：清晰过程思路，think是过程，answer是最终回答
    train("这是一个AI助手提示", "请给出一个简洁的回答。", "这是最终回答。")

    # CoT示例2：概念结构过程，think和answer分别归纳
    train(
        "python是什么？",
        "Python是一种高级编程语言，适合快速开发。",
        "Python适用于数据科学、Web开发和自动化。"
    )

    # 反馈示例：用于换行思路和复核操作
    train("1+1等于多少？", "这是一个数学问题。", "1+1等于2。")
    train("你好", "用户开始对话。", "你好，欢迎使用测试脚本。")

    # 长文本测试：思维链约 4000 token、回答约 1800 token，超过压缩触发阈值
    train(long_ask, long_think, long_answer, None)

generation("你好", None, max_generate_tokens=256, thinking_available=True, think_mode="extreme")
generation("1+1等于多少？", None, max_generate_tokens=256, thinking_available=True, think_mode="extreme")
generation("python是什么？", None, max_generate_tokens=256, thinking_available=True, think_mode="deep")
generation(long_ask, None, max_generate_tokens=8000, thinking_available=True, think_mode="fast")