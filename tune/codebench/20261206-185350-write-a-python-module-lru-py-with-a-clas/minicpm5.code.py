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
