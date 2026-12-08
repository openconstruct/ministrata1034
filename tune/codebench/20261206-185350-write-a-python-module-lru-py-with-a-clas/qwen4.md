<details><summary>thinking (3957 chars)</summary>

Write lru.py with doubly linked list + dict.

Let me write clean code.

Implementation: Node with key, value, prev, next. dict mapping key -> node. get: if key not in dict return None; move node to front; return value. put: if key in dict, update value, move to front. else if len > capacity: evict tail (last), remove from dict; add new node at front.

Handle capacity <= 0? Maybe raise ValueError. Let's guard: capacity must be >= 1, else raise ValueError. Or treat capacity 0 as always empty. I'll raise ValueError for capacity < 1... Actually maybe allow capacity 0 meaning nothing stored. Simpler: raise ValueError if capacity <= 0. Hmm, tests should be plain asserts. I'll raise ValueError for non-positive capacity and test it.

Use sentinel head/tail nodes to simplify.

Write code:

```python
"""A fixed-capacity LRU cache implemented with a dict plus a doubly linked list."""

from __future__ import annotations


class _Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._map = {}
        # sentinel nodes: head.next is MRU, tail.prev is LRU
        self._head = _Node()
        self._tail = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head

    # --- internal helpers -------------------------------------------------
    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = node.next = None

    def _push_front(self, node):
        node.next = self._head.next
        node.prev = self._head
        self._head.next.prev = node
        self._head.next = node

    def _touch(self, node):
        self._unlink(node)
        self._push_front(node)

    # --- public API -------------------------------------------------------
    def get(self, key):
        node = self._map.get(key)
        if node is None:
            return None
        self._touch(node)
        return node.value

    def put(self, key, value):
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._touch(node)
            return
        if len(self._map) >= self.capacity:
            lru = self._tail.prev
            self._unlink(lru)
            del self._map[lru.key]
        node = _Node(key, value)
        self._map[key] = node
        self._push_front(node)

    def __len__(self):
        return len(self._map)

    def keys_mru_to_lru(self):
        out = []
        node = self._head.next
        while node is not self._tail:
            out.append(node.key)
            node = node.next
        return out

    def __repr__(self):
        return f"LRUCache(capacity={self.capacity}, keys={self.keys_mru_to_lru()})"
```

Note: get returning None for missing key — but what if stored value is None? Then get returns None too; that's per spec ("returns the value or None"). Fine, mention in docstring.

Tests: exercise eviction order and updating existing key.

Tests:
- basic: capacity 2, put 1, put 2, get 1 -> 1, get 3 -> None, put 3 evicts 2, get 2 -> None, get 3 -> 3, get 1 -> 1.
- update existing key counts as use: capacity 2, put a=1, put b=2, put a=9 (update, makes a MRU), put c=3 evicts b, get b None, get a 9, get c 3.
- keys_mru_to_lru ordering checks.
- capacity 1.
- ValueError for capacity 0.
- get doesn't change eviction order? Actually get does mark as used. Test that get refreshes: capacity 2, put 1, put 2, get 1, put 3 -> evicts 2.

Also test that updating existing key doesn't grow size.

Write the tests with plain asserts and print "all tests passed".

Let me write final answer with brief explanation.

</details>

## `lru.py`

```python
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
```

**How it works:** `self._map` gives O(1) key lookup; the doubly linked list with sentinels gives O(1) unlink and insert-at-front. `get` unlinks the node and re-inserts it at the front (marking it most recently used); `put` either updates an existing node in place (also refreshing recency) or, when full, removes `self._tail.prev` — the least recently used entry — and pushes the new node at the front.
