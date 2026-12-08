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
