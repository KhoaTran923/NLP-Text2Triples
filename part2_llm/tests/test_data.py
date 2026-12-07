import pytest

from kgt.data import Sample, categories, is_unseen_category, split_triple, to_samples, val_hard_split
from kgt.data.webnlg import parquet_path


def _row(gem_id, triples, target, references, category):
    return {"gem_id": gem_id, "input": triples, "target": target, "references": references,
            "category": category, "webnlg_id": "w/" + gem_id}


def test_split_triple():
    assert split_triple("Alan_Bean | birthPlace | Wheeler,_Texas") == ("Alan_Bean", "birthPlace", "Wheeler,_Texas")


@pytest.mark.parametrize("bad", ["a | b", "a | b | c | d", "no separators"])
def test_split_triple_rejects_malformed(bad):
    with pytest.raises(ValueError):
        split_triple(bad)


def test_train_row_is_one_sample():
    rows = [_row("t0", ["A | p | x"], "A has x.", [], "Airport")]
    (s,) = to_samples(rows, "train")
    assert s.sample_id == "t0" and s.text == "A has x." and s.triples == (("A", "p", "x"),) and s.n_triples == 1


def test_validation_row_expands_one_sample_per_reference():
    rows = [_row("v0", ["A | p | x", "B | q | y"], "t1", ["t1", "t2", "t3"], "City")]
    samples = to_samples(rows, "validation")
    assert [s.sample_id for s in samples] == ["v0#0", "v0#1", "v0#2"]
    assert {s.triples for s in samples} == {(("A", "p", "x"), ("B", "q", "y"))}
    assert [s.text for s in samples] == ["t1", "t2", "t3"]


def test_val_hard_split_is_by_category_without_overlap():
    rows = [_row(f"t{i}", [f"E{i} | p | o"], f"x{i}", [], c)
            for i, c in enumerate(["Food", "Food", "Politician", "WrittenWork", "City"])]
    train = to_samples(rows, "train")
    fit, held = val_hard_split(train)
    assert {s.category for s in held} == {"Politician", "WrittenWork"}
    assert not ({s.sample_id for s in fit} & {s.sample_id for s in held})
    assert len(fit) + len(held) == len(train)


def test_val_hard_split_rejects_unknown_category():
    train = to_samples([_row("t0", ["A | p | x"], "x", [], "Food")], "train")
    with pytest.raises(ValueError):
        val_hard_split(train, holdout=("Nope",))


def test_unseen_category_flag():
    train_cats = frozenset({"Food"})
    s = Sample("id", "test", "t", (("A", "p", "x"),), "Film", "w")
    assert is_unseen_category(s, train_cats) == "unseen"
    assert is_unseen_category(Sample("id", "test", "t", (), "Food", "w"), train_cats) == "seen"


# --- tests on the real data: skipped unless the parquet files are already in KGT_DATA_DIR / ./data ---
_have_data = all(parquet_path(s).exists() for s in ("train", "validation", "test"))
needs_data = pytest.mark.skipif(not _have_data, reason="WebNLG parquet files not in KGT_DATA_DIR or ./data")


@pytest.fixture(scope="module")
def real():
    from kgt.data import load_samples
    return {s: load_samples(s, download=False) for s in ("train", "validation", "test")}


@needs_data
def test_real_sample_counts_match_the_measured_numbers(real):
    # measured 2026-11-11 from the HF parquet; validation/test also match Table 1 of the WebNLG+ overview
    assert len(real["train"]) == 35_426
    assert len(real["validation"]) == 4_464
    assert len(real["test"]) == 5_150


@needs_data
def test_real_triples_are_well_formed_and_normalizable(real):
    from kgt.eval import normalize_triple
    for split in real.values():
        for s in split[:2000]:
            assert 1 <= s.n_triples <= 7
            for t in s.triples:
                assert len(normalize_triple(t)) == 3


@needs_data
def test_real_unseen_category_share_of_test(real):
    train_cats = categories(real["train"])
    unseen_texts = [s for s in real["test"] if is_unseen_category(s, train_cats) == "unseen"]
    assert len(unseen_texts) == 2_361
    assert {s.category for s in unseen_texts} == {"Film", "MusicalWork", "Scientist"}
    assert len({s.webnlg_id for s in unseen_texts}) == 813


@needs_data
def test_real_val_hard_holdout_size(real):
    fit, held = val_hard_split(real["train"])
    assert len(held) == 5_681 and len(fit) == 35_426 - 5_681


@needs_data
@pytest.mark.parametrize("quotes", ["keep", "strip"])
def test_real_per_component_normalization_equals_joined_string_on_every_triple(real, quotes):
    from kgt.eval.crosscheck import official_style_joined
    from kgt.eval.normalize import normalize_triple
    unique = {t for split in real.values() for s in split for t in s.triples}
    assert len(unique) == 4_351  # measured 2026-11-11
    bad = [t for t in unique if " | ".join(normalize_triple(t, quotes)) != official_style_joined(t, quotes)]
    assert bad == []


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.payload


def test_ensure_split_falls_back_to_the_next_url(tmp_path, monkeypatch):
    import urllib.error

    from kgt.data import webnlg

    tried = []

    def fake_urlopen(request, timeout):
        tried.append(request.full_url)
        if len(tried) == 1:
            raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)
        return _FakeResponse(b"PAR1 fake parquet")

    monkeypatch.setattr(webnlg.urllib.request, "urlopen", fake_urlopen)
    path = webnlg.ensure_split("validation", cache_dir=tmp_path)
    assert tried == [u.format(split="validation") for u in webnlg.PARQUET_URLS[:2]]
    assert path == tmp_path / "validation.parquet" and path.read_bytes() == b"PAR1 fake parquet"
    assert webnlg.ensure_split("validation", cache_dir=tmp_path) == path and len(tried) == 2  # cached


def test_ensure_split_reports_every_failed_url(tmp_path, monkeypatch):
    from kgt.data import webnlg

    monkeypatch.setattr(webnlg.urllib.request, "urlopen", lambda request, timeout: _FakeResponse(b"<html>"))
    with pytest.raises(RuntimeError, match="could not download the train split") as info:
        webnlg.ensure_split("train", cache_dir=tmp_path)
    assert str(info.value).count("not a parquet file") == len(webnlg.PARQUET_URLS)
    assert not (tmp_path / "train.parquet").exists()
