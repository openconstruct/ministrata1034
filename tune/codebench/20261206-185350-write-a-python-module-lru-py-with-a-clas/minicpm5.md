<details><summary>thinking (15796 chars)</summary>

We need answer with Python module lru.py. Need implement LRUCache capacity int, get/put O(1), no OrderedDict/functools. Include tests at bottom under if __name__ == "__main__": plain asserts. Need likely provide code only? User asks "Write a Python module lru.py..." We can provide explanation and code. Need ensure correctness.

Need design. Use dict + doubly linked list manually. Need handle capacity maybe <=0? Usually capacity positive. We can handle capacity <=0: put does nothing? get returns None. But tests likely capacity >0. Need decide. We can implement capacity as given. If capacity <=0, cache empty. But if put called, maybe ignore. We can set self.capacity = capacity, if capacity <=0, self.capacity = 0? Better: if capacity <= 0, store nothing. But if capacity=0, put ignored, get None. If capacity negative, same. We can set self.capacity = max(capacity, 0). But if capacity=0, put ignored. If capacity=1, works.

Need implement O(1). Use dict mapping key -> node. Node with key, value, prev, next. Use dummy head/tail to simplify. Head = most recently used? Let's define: head.next is MRU, tail.prev is LRU. Or head.prev? Let's choose:
- dummy_head, dummy_tail.
- head.next = MRU (most recently used)
- tail.prev = LRU (least recently used)
- When get/put, move node to head (after head).
- Evict tail.prev (LRU) when size > capacity.

Implementation details:
class Node:
    __slots__ = ('key','value','prev','next')
    def __init__(self, key=None, value=None): ...

LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head
        self.size = 0

    def _remove(self, node):
        prev = node.prev
        nxt = node.next
        prev.next = nxt
        nxt.prev = prev
        # optional node.prev = node.next = None

    def _add_to_head(self, node):
        node.prev = None
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
        self.size += 1

    def get(self, key):
        if key not in self.cache:
            return None
        node = self.cache[key]
        self._move_to_head(node)
        return node.value

    def put(self, key, value):
        if self.capacity <= 0:
            return
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._move_to_head(node)
            return
        if self.size >= self.capacity:
            # evict LRU
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]
        node = Node(key, value)
        self.cache[key] = node
        self._add_to_head(node)

Need careful: if capacity <=0, self.capacity maybe negative. We can set self.capacity = capacity. In put, if capacity <=0 return. In get, if capacity <=0, cache empty. But if capacity=0, self.capacity=0. If capacity negative, self.capacity=-1. In put, if capacity <=0 return. In get, cache empty. That's fine. But if capacity=0, size=0. If put ignored, size remains 0. If later put? still ignored. Good.

But if capacity is 0, self.capacity = 0. If put ignored, no issue. If get, cache empty. Good.

Potential issue: if capacity is negative, self.capacity = -1. If put ignored, no issue. But if later put? still ignored. Good.

Need tests:
- Basic get/put
- Eviction order: capacity 2, put a=1, b=2, get a -> None (evicts a? Actually after put a,b, cache [a,b] with b MRU. get a -> None, evicts a? Wait get a returns None because a is LRU? Let's simulate: put a: [a]. put b: [a,b] (b MRU). get a: a is LRU, returns None, evicts a? Actually get a: if a exists, returns value. But if we want test eviction order, we can do: put a=1, put b=2, get a -> 1, then put c=3 -> evicts b? Let's design clear.

Test 1: capacity 2:
put(1,1), put(2,2)
get(1) -> 1
put(3,3) -> evicts 2 (LRU is 2? Let's see: after put 1, put 2: order [1,2] (2 MRU). get(1) moves 1 to MRU: order [2,1]? Wait get(1) moves 1 to MRU, so order [2,1] (1 MRU). So LRU is 2. So put 3 evicts 2. Then get(2) -> None. get(3) -> 3. get(1) -> 1.
Let's write asserts:
cache = LRUCache(2)
cache.put(1, 1)
cache.put(2, 2)
assert cache.get(1) == 1
cache.put(3, 3)
assert cache.get(2) is None  # evicted
assert cache.get(3) == 3
assert cache.get(1) == 1
assert cache.get(3) == 3
# update existing key
cache.put(1, 10)
assert cache.get(1) == 10
assert cache.get(2) is None
assert cache.get(3) is None? Wait after put(1,10), cache has [3,1]? Let's simulate: after put 3, cache [1,3]? Let's carefully simulate with our implementation.

Let's define order: head.next is MRU. Initially head <-> tail.
put 1: [1]
put 2: [2,1]? Actually after put 1: head.next=1, 1.next=tail. put 2: add to head: 2 becomes MRU, so order from head to tail: 2,1. So MRU=2, LRU=1.
get 1: 1 exists, move 1 to head: order: 1,2. So MRU=1, LRU=2.
put 3: capacity full. Evict LRU=2. So cache: [1,3]? Wait after get 1, order: 1,2 (1 MRU, 2 LRU). Evict 2. Then put 3: order: 3,1. So cache: 3,1 (3 MRU, 1 LRU). So get 2 -> None. get 3 -> 3. get 1 -> 1. So after put 3, get 2 is None, get 3 is 3, get 1 is 1. Then put 1,10: update 1. Since 1 exists, move to MRU. Order: 3,1? Wait current order: 3,1 (3 MRU, 1 LRU). Update 1: move 1 to MRU. Order: 1,3. So cache: 1,3. Then get 2 -> None. get 3 -> 3. get 1 -> 10. So assert get(2) is None, get(3) is 3, get(1) is 10. That works.

But note: after put 3, get 2 is None. So we can assert that.

Let's write tests:
if __name__ == "__main__":
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1
    cache.put(3, 3)
    assert cache.get(2) is None  # evicted
    assert cache.get(3) == 3
    assert cache.get(1) == 1
    cache.put(1, 10)  # update existing key
    assert cache.get(1) == 10
    assert cache.get(2) is None
    assert cache.get(3) == 3
    # capacity 1
    cache1 = LRUCache(1)
    cache1.put(1, 1)
    cache1.put(2, 2)
    assert cache1.get(1) is None
    assert cache1.get(2) == 2
    # capacity 0
    cache0 = LRUCache(0)
    cache0.put(1, 1)
    assert cache0.get(1) is None

But wait: in capacity 1, put 1, put 2: evicts 1. get 1 None, get 2 2. Good.

Need ensure O(1). Our implementation uses dict and doubly linked list. Good.

Potential issue: In put, if key exists, we update value and move to head. But we don't check capacity. That's correct: updating existing key doesn't change size. If capacity is 0, we return early. If capacity is negative, return early. Good.

Potential issue: If capacity is 0, self.capacity = 0. In put, we check if self.capacity <= 0: return. So put ignored. In get, cache empty. Good.

Potential issue: If capacity is negative, self.capacity = -1. In put, return. In get, cache empty. Good.

Potential issue: If capacity is not int? Assume int.

Potential issue: Node class defined inside module. We can define Node as a class. Use __slots__ for memory efficiency.

Potential issue: In _remove, we don't clear node.prev/next. But we create new node for new keys. For evicted keys, we delete from cache. The node object may be garbage collected. It's fine. But if we want to be clean, we can set node.prev = node.next = None. Not necessary.

Potential issue: In _add_to_head, we assume node.prev/next are None? We set them. But if node is reused? We don't reuse. So fine.

Potential issue: In _move_to_head, we call _remove(node) then _add_to_head(node). _remove sets prev.next and next.prev. Then _add_to_head sets node.prev = None, node.next = head.next, etc. Works.

Let's write code cleanly.

We need to provide module `lru.py`. So code:

```python
class Node:
    __slots__ = ("key", "value", "prev", "next")
    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head
        self.size = 0

    def _remove(self, node):
        prev = node.prev
        nxt = node.next
        prev.next = nxt
        nxt.prev = prev

    def _add_to_head(self, node):
        node.prev = None
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
        self.size += 1

    def get(self, key):
        if key not in self.cache:
            return None
        node = self.cache[key]
        self._remove(node)
        self._add_to_head(node)
        return node.value

    def put(self, key, value):
        if self.capacity <= 0:
            return
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._remove(node)
            self._add_to_head(node)
            return
        if self.size >= self.capacity:
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]
        node = Node(key, value)
        self.cache[key] = node
        self._add_to_head(node)

if __name__ == "__main__":
    # Tests
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1
    cache.put(3, 3)
    assert cache.get(2) is None  # evicted
    assert cache.get(3) == 3
    assert cache.get(1) == 1
    cache.put(1, 10)  # update existing key
    assert cache.get(1) == 10
    assert cache.get(2) is None
    assert cache.get(3) == 3

    cache1 = LRUCache(1)
    cache1.put(1, 1)
    cache1.put(2, 2)
    assert cache1.get(1) is None
    assert cache1.get(2) == 2

    cache0 = LRUCache(0)
    cache0.put(1, 1)
    assert cache0.get(1) is None

    print("All tests passed.")
```

Wait: In `put` when key exists, we don't check capacity. That's correct. But if capacity is 0, we return early. If capacity is negative, return early. Good.

But there's a subtle bug: In `put`, if key exists, we update value and move to head. But if capacity is 0, we return early, so key cannot exist. So fine.

Another subtle bug: In `put`, if capacity is 1, and key exists, we just update. If key doesn't exist, we check `self.size >= self.capacity`. If size == capacity, we evict LRU. Since key doesn't exist, size == capacity. So we evict. Works.

But what if `self.capacity` is 0? We return early. So `self.size` never exceeds 0. Good.

What if `self.capacity` is negative? We return early. Good.

What if `self.capacity` is 2, and we put 3 keys? The first put: size 0, add. size 1. Second put: size 1, add. size 2. Third put: size 2 >= 2, evict. Works.

But wait: In `put`, when key exists, we don't increment size. So size remains correct. When key doesn't exist, we increment size by adding node. So size is correct.

But in `_add_to_head`, we increment size. In `_remove`, we don't decrement size. But `_remove` is only called when we know we are removing an existing node (either evicting or moving). When moving, size doesn't change. When evicting, we remove and then add new node, so size remains same? Actually evict: remove LRU (size decreases by 1), then add new node (size increases by 1). So net size same. But in our code, when evicting, we call `_remove(lru)` which does not change size. Then we create new node and call `_add_to_head` which increments size. So size decreases by 1 then increases by 1, net same. But wait: `_remove` does not change size. So size is not decremented. Then `_add_to_head` increments size. So size remains same. That's correct because we removed one and added one. But if we don't decrement size in `_remove`, size is correct? Let's trace: size=2, evict: remove LRU (size still 2? Actually size variable is not decremented. Then add new: size becomes 3? Wait, let's trace carefully.

In `put` when key doesn't exist:
- if self.size >= self.capacity: (size=2, capacity=2)
  - lru = tail.prev
  - self._remove(lru)  // size variable unchanged
  - del cache
- create new node, add to head: size increments by 1.
So size variable: initially 2. After remove, size variable still 2. After add, size becomes 3. But actual size should be 2. So size variable becomes 3! That's a bug.

Ah! Because `_remove` does not decrement size. We need `_remove` to decrement size, or we need to decrement size in `put` when evicting. Let's fix.

Option 1: Make `_remove` decrement size. But `_remove` is also used when moving a node (which doesn't change size). If `_remove` decrements size, then moving would decrement size and then `_add_to_head` increments, so net zero. But if `_remove` is called during move, it would decrement size, then `_add_to_head` increments, so net zero. That works. But if `_remove` is called during eviction, it decrements size, then `_add_to_head` increments, so net zero. So we can make `_remove` decrement size. But then `_remove` is used in `get` (move) and `put` (evict). In `get`, we call `_remove` then `_add_to_head`. If `_remove` decrements size, then `_add_to_head` increments, so size unchanged. That's fine. But we must ensure `_remove` doesn't decrement size when moving? Actually moving doesn't change size, so net zero. So it's okay. But it's cleaner to have `_remove` not change size, and in `put` when evicting, we decrement size explicitly. Let's do that.

Better: Keep `_remove` without size change. In `put` when key doesn't exist:
- if self.size >= self.capacity:
    - lru = tail.prev
    - self._remove(lru)
    - del cache
    - self.size -= 1  // explicit decrement
- add new node, self.size += 1 (via _add_to_head)

But `_add_to_head` increments size. So we need to be careful: if we call `_add_to_head`, it increments size. So if we decrement size before adding, then `_add_to_head` increments. So net: size -= 1, then += 1 => net 0. That works. But if we don't decrement, `_add_to_head` increments, so size becomes +1. So we must decrement before adding. Let's write:

```python
    def put(self, key, value):
        if self.capacity <= 0:
            return
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._remove(node)
            self._add_to_head(node)
            return
        if self.size >= self.capacity:
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]
            self.size -= 1
        node = Node(key, value)
        self.cache[key] = node
        self._add_to_head(node)
        self.size += 1  # Wait, _add_to_head already increments size!
```

Oops, `_add_to_head` increments size. So if we call `_add_to_head`, it increments size. So we should not increment size again. Let's check `_add_to_head`:

```python
    def _add_to_head(self, node):
        node.prev = None
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
        self.size += 1
```

So `_add_to_head` increments size. So in `put`, when adding a new node, we should not increment size again. But in the code above, I wrote `self.size += 1` after `_add_to_head`. That would double increment. So we need to remove `self.size += 1` after `_add_to_head`. Let's correct.

Let's rewrite `put`:

```python
    def put(self, key, value):
        if self.capacity <= 0:
            return
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._remove(node)
            self._add_to_head(node)
            return
        if self.size >= self.capacity:
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]
            self.size -= 1
        node = Node(key, value)
        self.cache[key] = node
        self._add_to_head(node)


I have thought about this long enough; time to give my answer.


</details>

```python
class Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head
        self.size = 0

    def _remove(self, node):
        prev = node.prev
        nxt = node.next
        prev.next = nxt
        nxt.prev = prev

    def _add_to_head(self, node):
        node.prev = None
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
        self.size += 1

    def get(self, key):
        if key not in self.cache:
            return None
        node = self.cache[key]
        self._remove(node)
        self._add_to_head(node)
        return node.value

    def put(self, key, value):
        if self.capacity <= 0:
            return

        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._remove(node)
            self._add_to_head(node)
            return

        if self.size >= self.capacity:
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]
            self.size -= 1

        node = Node(key, value)
        self.cache[key] = node
        self._add_to_head(node)


if __name__ == "__main__":
    # Basic eviction order test
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1
    cache.put(3, 3)  # evicts key 2
    assert cache.get(2) is None
    assert cache.get(3) == 3
    assert cache.get(1) == 1

    # Update existing key
    cache.put(1, 10)
    assert cache.get(1) == 10
    assert cache.get(2) is None
    assert cache.get(3) == 3

    # Capacity 1
    cache1 = LRUCache(1)
    cache1.put(1, 1)
    cache1.put(2, 2)
    assert cache1.get(1) is None
    assert cache1.get(2) == 2

    # Capacity 0
    cache0 = LRUCache(0)
    cache0.put(1, 1)
    assert cache0.get(1) is None

    print("All tests passed.")
```
