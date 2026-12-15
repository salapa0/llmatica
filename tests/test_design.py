"""Design-level behaviour."""

from llmatica.design import Design


def test_a_design_with_a_block_list_refuses_unknown_ids():
    import pytest

    d = Design.empty("k", 3, 3, 3)
    d.known = frozenset({"minecraft:stone", "minecraft:oak_stairs"})
    d.set(0, 0, 0, "stone")
    d.set(1, 0, 0, "oak_stairs[facing=north]")
    d.set(2, 0, 0, "air")
    with pytest.raises(ValueError, match="unknown block 'minecraft:stome'.*stone"):
        d.set(0, 1, 0, "stome")
    free = Design.empty("f", 2, 2, 2)  # no list (no jar, or a loaded file): anything goes
    free.set(0, 0, 0, "somemod:thing")
