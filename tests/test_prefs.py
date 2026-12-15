"""Preferences: a player's own taste knobs, read from preferences.toml, neutral when absent."""

import pytest

from llmatica import comfort, lint, massing, prefs, scope
from llmatica.design import Box, Design


@pytest.fixture()
def use(monkeypatch):
    def set_(**kw):
        monkeypatch.setattr(prefs, "current", prefs.Prefs(**kw))
    return set_


def test_no_file_means_neutral_defaults(tmp_path):
    p = prefs.load(tmp_path)
    assert p == prefs.Prefs() and p.site_bias == "none" and p.extras == "only_asked"
    assert "defaults" in p.source


def test_a_file_sets_only_the_keys_it_names(tmp_path):
    (tmp_path / "preferences.toml").write_text('site_bias = "into"\npath_width = 5\nlint_off = ["pane_corner"]\n')
    p = prefs.load(tmp_path)
    assert (p.site_bias, p.path_width, p.lint_off, p.walkway_min) == ("into", 5, ("pane_corner",), 3)
    assert "preferences.toml" in p.source


def test_a_bad_file_falls_back_and_says_why(tmp_path):
    (tmp_path / "preferences.toml").write_text('site_bias = "sideways"\ncolour = "red"\n')
    p = prefs.load(tmp_path)
    assert p.site_bias == "none" and "site_bias" in p.problem and "colour" in p.problem


def test_recommend_follows_the_site_bias(use):
    ok = {"door_unreachable": 0, "room_unreachable": 0, "steps_from_entry": 3}
    rows = {"court": dict(uses_features=["A"], integration_pct=40.0, merge_pct=30.0, floor_area=9, access=ok),
            "top": dict(uses_features=[], integration_pct=20.0, merge_pct=40.0, floor_area=20, access=ok)}
    use(site_bias="into")
    assert massing.recommend(rows)["pick"] == "court"
    use(site_bias="on_top")
    assert massing.recommend(rows)["pick"] == "top"
    use()  # none: the scores decide
    assert massing.recommend(rows)["pick"] == "top"


def test_extras_free_lets_ground_in_without_a_site(use):
    d = Design.empty("b", 10, 6, 10)
    use()
    assert "ground" in scope.record(d, "a hut", 8, 8, 5)["scope"]["excludes"]
    use(extras="free")
    assert "ground" not in scope.record(d, "a hut", 8, 8, 5)["scope"]["excludes"]


def test_comfort_minimums_come_from_prefs(use):
    d = Design.empty("c", 12, 8, 12)
    d.fill(Box(0, 0, 0, 11, 0, 11), "stone")
    d.fill(Box(1, 1, 1, 10, 3, 10), "stone")
    d.fill(Box(2, 1, 2, 3, 2, 10), "air")  # a 2-wide, 2-high corridor under rock, open at the south end
    names = lambda: {i["rule"] for i in lint.lint(d, ["comfort"], limit=100)["issues"]}  # noqa: E731
    use()
    assert {"narrow_walkway", "low_ceiling"} <= names()
    use(walkway_min=1, ceiling_min=2)
    assert not {"narrow_walkway", "low_ceiling"} & names()
    assert comfort is not None


def test_lint_off_silences_rules(use):
    d = Design.empty("f", 4, 4, 4)
    d.set(1, 2, 1, "sand")  # will fall
    use()
    assert lint.lint(d, ["gravity"])["by_rule"]
    use(lint_off=("unsupported_gravity",))
    assert not lint.lint(d, ["gravity"])["by_rule"]
