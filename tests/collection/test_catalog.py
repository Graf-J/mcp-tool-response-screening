import asyncio
import hashlib

from mcp_collection.catalog import collect, enumerate_servers


class FakeRegistry:
    """Seeded, paginated listing whose catalog can grow while being paged."""

    def __init__(self, n: int, page_size: int = 10):
        self.items = [{"id": f"s{i}", "namespace": f"ns{i % 7}"} for i in range(n)]
        self.hidden: list[dict] = []  # only reachable via namespace filter
        self.page_size = page_size
        self.on_page = None  # hook(page, seed) to mutate the catalog mid-sweep

    def _order(self, seed: int, items):
        return sorted(items, key=lambda it: hashlib.sha256(f"{seed}:{it['id']}".encode()).hexdigest())

    async def fetch_page(self, page: int, seed: int, namespace: str | None = None) -> dict:
        if self.on_page:
            self.on_page(page, seed)
        pool = self.items if namespace is None else [
            it for it in self.items + self.hidden if it["namespace"] == namespace
        ]
        ordered = self._order(seed, pool)
        start = (page - 1) * self.page_size
        return {
            "servers": ordered[start:start + self.page_size],
            "pagination": {"totalCount": len(pool)},
        }

    async def fetch_ns_page(self, page: int) -> dict:
        names = sorted({it["namespace"] for it in self.items + self.hidden})
        chunk = names[(page - 1) * 5: page * 5]
        return {"namespaces": [{"name": n} for n in chunk], "pagination": {"totalCount": len(names)}}


def seeds(*values):
    it = iter(values)
    return lambda: next(it)


def test_single_static_pass_is_complete():
    reg = FakeRegistry(95)
    found, passes = asyncio.run(enumerate_servers(reg.fetch_page, seeds=seeds(1, 2, 3), log=lambda _: None))
    assert len(found) == 95
    assert len(passes) == 2  # min_passes
    assert passes[1].new == 0


def test_insertions_mid_sweep_are_caught_by_later_passes():
    reg = FakeRegistry(95)
    added = {"done": False}

    def grow(page, seed):
        # During the first pass, after page 3, insert 5 servers. Some land on pages
        # already visited, and the shift duplicates/misses rows, like the real API.
        if seed == 1 and page == 4 and not added["done"]:
            reg.items += [{"id": f"new{i}", "namespace": "ns0"} for i in range(5)]
            added["done"] = True

    reg.on_page = grow
    found, passes = asyncio.run(enumerate_servers(reg.fetch_page, seeds=seeds(1, 2, 3, 4), log=lambda _: None))
    assert len(found) == 100
    assert passes[0].unique < 100  # the first pass alone was not enough
    assert passes[-1].new == 0


def test_namespace_cross_check_recovers_servers_missing_from_listing():
    reg = FakeRegistry(30)
    reg.hidden = [{"id": "ghost", "namespace": "lonely"}]
    result = asyncio.run(collect(reg.fetch_page, reg.fetch_ns_page, seeds=seeds(1, 2, 3), log=lambda _: None))
    assert "ghost" in result.servers
    assert result.namespaces_missing == ["lonely"]
    assert result.recovered_from_namespaces == 1
    assert result.complete


def test_incomplete_when_fewer_unique_than_total_count():
    reg = FakeRegistry(30)

    async def lying_fetch(page, seed, **kw):
        d = await reg.fetch_page(page, seed, **kw)
        d["pagination"]["totalCount"] = 31
        return d

    result = asyncio.run(collect(lying_fetch, None, seeds=seeds(1, 2, 3), log=lambda _: None))
    assert not result.complete
