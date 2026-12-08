```python
class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> value
        self.order = []  # list of keys in order of usage (most recent at end)

    def get(self, key):
        if key in self.cache:
            # Move key to end (most recently used)
            self.order.remove(key)
            self.order.append(key)
            return self.cache[key]
        return None

    def put(self, key, value):
        if key in self.cache:
            # Update value and move to end
            self.cache[key] = value
            self.order.remove(key)
            self.order.append(key)
        else:
            if len(self.cache) >= self.capacity:
                # Evict least recently used (first in order)
                lru_key = self.order.pop(0)
                del self.cache[lru_key]
            self.cache[key] = value
            self.order.append(key)


if __name__ == "__main__":
    # Test 1: Basic put and get
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1
    cache.put(3, 3)  # Evicts key 2
    assert cache.get(2) is None
    assert cache.get(3) == 3
    assert cache.get(1) == 1

    # Test 2: Updating existing key
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    cache.put(1, 10)  # Update key 1
    cache.put(3, 3)  # Evicts key 2 (least recently used)
    assert cache.get(2) is None
    assert cache.get(1) == 10
    assert cache.get(3) == 3

    print("All tests passed.")
```
