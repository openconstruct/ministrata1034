"""A fixed-capacity LRU cache.

Implemented with a hash map (key -> node) plus a doubly linked list, so both
`get` and `put` run in O(1).  No `functools` and no `collections.OrderedDict`.

The linked list is ordered most-recently-used -> least-recently-used, with two
sentinel nodes so that insert/remove never need special-casing for the ends.
"""

from __future__ import annotations


class _Node:
    """A cache entry.  `key` is kept so the LRU end can be evicted by key."""

    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    """Least-recently-used cache with O(1) `get` and `put`.

    Note: `get` returns None both for a missing key and for a stored None
    value; use `key in cache` (via `__contains__`) to distinguish them.
    """

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._map: dict = {}
        # Sentinels: _head.next is the MRU entry, _tail.prev is the LRU entry.
        self._head = _Node()
        self._tail = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head

    # ------------------------------------------------------------------ #
    # internal list helpers (all O(1))
    # ------------------------------------------------------------------ #
    def _unlink(self, node: _Node) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = node.next = None

    def _push_front(self, node: _Node) -> None:
        first = self._head.next
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def _touch(self, node: _Node) -> None:
        """Move an existing node to the MRU end."""
        self._unlink(node)
        self._push_front(node)

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def get(self, key):
        node = self._map.get(key)
        if node is None:
            return None
        self._touch(node)          # a read counts as a use
        return node.value

    def put(self, key, value) -> None:
        node = self._map.get(key)
        if node is not None:       # update in place, no eviction
            node.value = value
            self._touch(node)
            return
        if len(self._map) >= self.capacity:
            lru = self._tail.prev  # least recently used
            self._unlink(lru)
            del self._map[lru.key]
        node = _Node(key, value)
        self._map[key] = node
        self._push_front(node)

    # ------------------------------------------------------------------ #
    # convenience helpers
    # ------------------------------------------------------------------ #
    def __contains__(self, key) -> bool:
        return key in self._map

    def __len__(self) -> int:
        return len(self._map)

    def keys_mru_to_lru(self) -> list:
        """Keys ordered most-recently-used first (useful for testing)."""
        out = []
        node = self._head.next
        while node is not self._tail:
            out.append(node.key)
            node = node.next
        return out

    def __repr__(self) -> str:
        return f"LRUCache(capacity={self.capacity}, keys={self.keys_mru_to_lru()})"


# ---------------------------------------------------------------------- #
# tests
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    # 1) basic eviction order
    c = LRUCache(2)
    c.put(1, "one")
    c.put(2, "two")
    assert c.get(1) == "one"          # 1 becomes MRU, 2 is now LRU
    assert c.get(3) is None           # miss
    assert len(c) == 2
    c.put(3, "three")                 # evicts 2 (the LRU)
    assert c.get(2) is None
    assert c.get(3) == "three"
    assert c.get(1) == "one"
    assert c.keys_mru_to_lru() == [1, 3]

    # 2) updating an existing key refreshes it and does not evict anything
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("a", 9)                     # update, not an insert
    assert len(c) == 2
    assert c.get("a") == 9
    assert c.keys_mru_to_lru() == ["a", "b"]
    c.put("c", 3)                     # evicts "b", since "a" was just updated
    assert c.get("b") is None
    assert c.get("a") == 9
    assert c.get("c") == 3
    assert c.keys_mru_to_lru() == ["c", "a"]

    # 3) a read also refreshes recency
    c = LRUCache(2)
    c.put(1, "one")
    c.put(2, "two")
    assert c.get(1) == "one"          # 1 is now MRU
    c.put(3, "three")                 # evicts 2, not 1
    assert c.get(2) is None
    assert c.get(1) == "one"

    # 4) capacity of one
    c = LRUCache(1)
    c.put("x", 1)
    c.put("y", 2)
    assert c.get("x") is None
    assert c.get("y") == 2
    c.put("y", 3)                     # update at capacity 1
    assert c.get("y") == 3
    assert len(c) == 1

    # 5) None values are distinguishable from misses
    c = LRUCache(2)
    c.put("n", None)
    assert "n" in c
    assert c.get("n") is None
    assert c.get("missing") is None

    # 6) invalid capacity
    for bad in (0, -1, 2.5, True):
        try:
            LRUCache(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for capacity={bad!r}")

    print("all tests passed")
