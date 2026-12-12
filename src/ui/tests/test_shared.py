import pytest

from sycl_infer_ui.shared import SharedError, SharedStore


def test_set_update_delete_in_order():
    store = SharedStore()
    store.apply([{"op": "set", "key": "a", "value": 1},
                 {"op": "set", "key": "b", "value": [1, 2]}])
    assert store.snapshot() == {"a": 1, "b": [1, 2]}
    store.apply([{"op": "set", "key": "a", "value": 2},
                 {"op": "delete", "key": "b"}])
    assert store.snapshot() == {"a": 2}


def test_later_op_wins_within_one_script():
    store = SharedStore()
    store.apply([{"op": "set", "key": "a", "value": 1},
                 {"op": "delete", "key": "a"},
                 {"op": "set", "key": "a", "value": 3}])
    assert store.snapshot() == {"a": 3}


def test_clear():
    store = SharedStore()
    store.apply([{"op": "set", "key": "a", "value": 1}])
    store.apply([{"op": "clear"}])
    assert store.snapshot() == {}


def test_snapshot_is_a_deep_copy():
    store = SharedStore()
    store.apply([{"op": "set", "key": "a", "value": {"nested": [1]}}])
    snap = store.snapshot()
    snap["a"]["nested"].append(2)
    snap["b"] = True
    assert store.snapshot() == {"a": {"nested": [1]}}


def test_invalid_op_changes_nothing():
    store = SharedStore()
    store.apply([{"op": "set", "key": "a", "value": 1}])
    with pytest.raises(SharedError):
        store.apply([{"op": "set", "key": "b", "value": 2},
                     {"op": "rename", "key": "a"}])
    assert store.snapshot() == {"a": 1}


@pytest.mark.parametrize("ops", [
    "not a list",
    [42],
    [{"op": "set", "key": "", "value": 1}],
    [{"op": "set", "key": "a"}],
    [{"op": "delete"}],
])
def test_malformed_mutations(ops):
    store = SharedStore()
    with pytest.raises(SharedError):
        store.apply(ops)
    assert store.snapshot() == {}


def test_size_limit():
    store = SharedStore(max_bytes=128)
    with pytest.raises(SharedError):
        store.apply([{"op": "set", "key": "big", "value": "x" * 200}])
    assert store.snapshot() == {}
    store.apply([{"op": "set", "key": "small", "value": 1}])
    assert store.snapshot() == {"small": 1}


def test_none_is_a_noop():
    store = SharedStore()
    store.apply(None)
    assert store.snapshot() == {}
