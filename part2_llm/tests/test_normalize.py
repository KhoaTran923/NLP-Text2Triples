import pytest

from kgt.eval.crosscheck import official_style_joined
from kgt.eval.normalize import normalize_set, normalize_triple


def test_underscores_camelcase_and_lowercase():
    assert normalize_triple(("Alan_Bean", "birthPlace", "Wheeler,_Texas")) == ("alan bean", "birth place", "wheeler, texas")


def test_digit_before_capital_is_split_like_the_official_script():
    # "2ndRunwaySurfaceType": the rule is ([a-z])([A-Z]) so "d" + "R" is split.
    assert normalize_triple(("X", "2ndRunwaySurfaceType", "Poaceae"))[1] == "2nd runway surface type"


def test_trailing_parenthetical_is_removed_from_object_only():
    assert normalize_triple(("Turn_Me_On_(album)", "producer", "Foo_Bar_(band)")) == ("turn me on (album)", "producer", "foo bar")
    assert normalize_triple(("Ardmore_Airport_(New_Zealand)", "leader", "Bob")) == ("ardmore airport (new zealand)", "leader", "bob")


def test_only_a_trailing_parenthetical_is_removed():
    assert normalize_triple(("A", "p", "Foo_(x)_Bar"))[2] == "foo (x) bar"


def test_non_greedy_regex_drops_everything_from_the_first_paren_group_to_the_end():
    # Mirrors the official non-greedy pattern ^(.*?)(\s\((.*?)\))$
    assert normalize_triple(("A", "p", "foo_(bar)_(baz)"))[2] == "foo"


def test_whitespace_is_collapsed_and_trimmed():
    assert normalize_triple(("  A__B  ", "p", "C   D")) == ("a b", "p", "c d")


def test_unicode_is_preserved_not_folded():
    assert normalize_triple(("Estádio_Municipal", "p", "o"))[0] == "estádio municipal"
    assert normalize_triple(("Estádio", "p", "o")) != normalize_triple(("Estadio", "p", "o"))


def test_quotes_option_a_strips_all_double_quotes_by_default():
    assert normalize_triple(("A", "cityServed", '"Aarhus, Denmark"')) == ("a", "city served", "aarhus, denmark")


def test_quotes_option_b_keeps_them():
    assert normalize_triple(("A", "p", '"Aarhus, Denmark"'), quotes="keep")[2] == '"aarhus, denmark"'


def test_quote_handling_changes_the_parenthetical_rule_only_at_the_edge():
    # With quotes kept the object ends in '"', so no trailing paren is found.
    assert normalize_triple(("A", "p", '"Foo (bar)"'), quotes="keep")[2] == '"foo (bar)"'
    assert normalize_triple(("A", "p", '"Foo (bar)"'), quotes="strip")[2] == "foo"


def test_idempotent():
    t = ("Aarhus_Airport", "cityServed", '"Aarhus, Denmark"')
    once = normalize_triple(t)
    assert normalize_triple(once) == once


def test_set_deduplicates_and_ignores_order():
    a = [("A_B", "p", "x"), ("a b", "p", "X"), ("C", "q", "y")]
    assert normalize_set(a) == normalize_set(reversed(a))
    assert len(normalize_set(a)) == 2


@pytest.mark.parametrize("bad", [("a", "b"), ("a", "b", "c", "d"), ()])
def test_malformed_triples_raise(bad):
    with pytest.raises(ValueError):
        normalize_triple(bad)


def test_unknown_quotes_option_raises():
    with pytest.raises(ValueError):
        normalize_triple(("a", "b", "c"), quotes="maybe")


TRICKY = [
    ("Alan_Bean", "birthPlace", "Wheeler,_Texas"),
    ("Turn_Me_On_(album)", "runtime", "35.1"),
    ("Ardmore_Airport_(New_Zealand)", "2ndRunwaySurfaceType", "Poaceae"),
    ("Aarhus_Airport", "cityServed", '"Aarhus, Denmark"'),
    ("Agremiação_Sportiva_Arapiraquense", "nickname", "\"''Alvinegro\""),
    ("A", "p", "foo_(bar)_(baz)"),
    ("McDonnell_Douglas", "location", "St._Louis_(Missouri)"),
]


@pytest.mark.parametrize("quotes", ["keep", "strip"])
@pytest.mark.parametrize("triple", TRICKY)
def test_per_component_equals_joined_string_implementation(triple, quotes):
    assert " | ".join(normalize_triple(triple, quotes)) == official_style_joined(triple, quotes)
