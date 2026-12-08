<details><summary>thinking (5115 chars)</summary>

<think>
We need to write a Python module lru.py with class LRUCache(capacity: int). Implement get and put O(1). No use of functools or OrderedDict. So we need to implement our own doubly linked list + hash map. Provide tests with asserts under if __name__ == "__main__". Ensure not using OrderedDict or functools. Just plain Python.

We'll produce code:

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> node
        # doubly linked list nodes: each node has key, value, prev, next
        self.head = Node(None, None)  # dummy head
        self.tail = Node(None, None)  # dummy tail
        self.head.next = self.tail
        self.tail.prev = self.head

    def _add_node(self, node):
        # always add right before tail
        node.prev = self.head
        node.next = self.tail
        self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node):
        prev = node.prev
        nxt = node.next
        prev.next = nxt
        nxt.prev = prev

    def _move_to_end(self, node):
        self._remove_node(node)
        self._add_node(node)

    def get(self, key):
        if key not in self.cache:
            return None
        node = self.cache[key]
        self._move_to_end(node)
        return node.value

    def put(self, key, value):
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._move_to_end(node)
        else:
            if len(self.cache) >= self.capacity:
                # evict least recently used: head.next
                lru = self.head.next
                self._remove_node(lru)
                del self.cache[lru.key]
            new_node = Node(key, value)
            self.cache[key] = new_node
            self._add_node(new_node)

We need Node class defined inside or outside. Define inner class or top-level. Simpler: define a simple dataclass or just a tuple with attributes. But we need prev and next. Could use a simple class Node:

class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

But we need to reference head and tail dummy nodes. We'll create head and tail as Node instances with dummy keys.

Implementation details: In __init__, set self.head = Node(None, None); self.tail = Node(None, None); then link.

But we must ensure that get returns None if key not found.

Tests: create cache with capacity 2. put 1,a; put 2,b; get 1 should return a; put 3,c should evict 2; then get 2 should be None; get 1 returns a; get 3 returns c; also test updating existing key: put 1, x; then get 1 returns x.

We'll write asserts accordingly.

Make sure not to use OrderedDict or functools.

Now produce the module content as a single code block with the class and tests.

We need to ensure the file is named lru.py but we just provide the code.

Let's write:

```python
# lru.py

class Node:
    __slots__ = ('key', 'value', 'prev', 'next')
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node(None, None)   # dummy head
        self.tail = Node(None, None)   # dummy tail
        self.head.next = self.tail
        self.tail.prev = self.head

    def _add_node(self, node):
        # insert right before tail
        node.prev = self.head
        node.next = self.tail
        self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node):
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node

    def _move_to_end(self, node):
        self._remove_node(node)
        self._add_node(node)

    def get(self, key):
        if key not in self.cache:
            return None
        node = self.cache[key]
        self._move_to_end(node)
        return node.value

    def put(self, key, value):
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._move_to_end(node)
        else:
            if len(self.cache) >= self.capacity:
                # evict least recently used (head.next)
                lru = self.head.next
                self._remove_node(lru)
                del self.cache[lru.key]
            new_node = Node(key, value)
            self.cache[key] = new_node
            self._add_node(new_node)

if __name__ == "__main__":
    # Test eviction order
    cache = LRUCache(2)
    cache.put(1, 'a')
    cache.put(2, 'b')
    assert cache.get(1) == 'a'
    cache.put(3, 'c')  # should evict key 2
    assert cache.get(2) is None
    assert cache.get(1) == 'a'
    assert cache.get(3) == 'c'
    # Test updating existing key
    cache.put(1, 'x')
    assert cache.get(1) == 'x'
    print("All tests passed.")
```

That should satisfy. Ensure no use of OrderedDict or functools. Good.

Now produce final answer.


</details>

```python
# lru.py

class Node:
    __slots__ = ('key', 'value', 'prev', 'next')
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node(None, None)   # dummy head
        self.tail = Node(None, None)   # dummy tail
        self.head.next = self.tail
        self.tail.prev = self.head

    def _add_node(self, node):
        # insert right before tail
        node.prev = self.head
        node.next = self.tail
        self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node):
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node

    def _move_to_end(self, node):
        self._remove_node(node)
        self._add_node(node)

    def get(self, key):
        if key not in self.cache:
            return None
        node = self.cache[key]
        self._move_to_end(node)
        return node.value

    def put(self, key, value):
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._move_to_end(node)
        else:
            if len(self.cache) >= self.capacity:
                # evict least recently used (head.next)
                lru = self.head.next
                self._remove_node(lru)
                del self.cache[lru.key]
            new_node = Node(key, value)
            self.cache[key] = new_node
            self._add_node(new_node)

if __name__ == "__main__":
    # Test eviction order
    cache = LRUCache(2)
    cache.put(1, 'a')
    cache.put(2, 'b')
    assert cache.get(1) == 'a'
    cache.put(3, 'c')  # should evict key 2
    assert cache.get(2) is None
    assert cache.get(1) == 'a'
    assert cache.get(3) == 'c'
    # Test updating existing key
    cache.put(1, 'x')
    assert cache.get(1) == 'x'
    print("All tests passed.")
```
