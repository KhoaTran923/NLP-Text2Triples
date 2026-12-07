"""Tests of the entity-swap augmentation (kgt.augment)."""

import pytest

from kgt.augment import EntitySwapper, entity_surface, is_verbatim
from kgt.data import Sample
from kgt.data.webnlg import parquet_path
from kgt.eval import normalize_triple

BEAN = Sample(
    "t0", "train",
    "Alan Bean, born in Wheeler, Texas in 1932, was a test pilot in the US. Bean left Texas.",
    (("Alan_Bean", "birthPlace", "Wheeler,_Texas"),
     ("Alan_Bean", "occupation", "Test_pilot"),          # "Test pilot" is not in the text (lower case there)
     ("Alan_Bean", "birthYear", '"1932"'),
     ("Alan_Bean", "nationality", "United_States"),      # the text says "US": not verbatim
     ("Wheeler,_Texas", "isPartOf", "Texas")),
    "Astronaut", "w0")
POOL = [BEAN, Sample("t1", "train", "Aleksandr Chumakov played for Torpedo Moscow.",
                     (("Aleksandr_Chumakov", "club", "FC_Torpedo_Moscow"),), "Athlete", "w1")]


def test_surface_and_verbatim_matching():
    assert entity_surface('"Aarhus,_Denmark"') == "Aarhus, Denmark"
    assert is_verbatim("Texas", "born in Wheeler, Texas.")
    assert not is_verbatim("Texas", "born in Texasville")         # inside a longer word
    assert not is_verbatim("1932", "in 11932")
    assert not is_verbatim("Test pilot", "a test pilot")          # letter case must match
    assert not is_verbatim("", "anything")


def test_rate_zero_changes_nothing_and_rate_one_renames_every_verbatim_entity():
    swapper = EntitySwapper(POOL, seed=0)
    assert swapper.swap(BEAN, rate=0.0) is BEAN

    new = swapper.swap(BEAN, rate=1.0)
    assert new.sample_id == BEAN.sample_id and new.category == BEAN.category
    assert [t[1] for t in new.triples] == [t[1] for t in BEAN.triples]        # predicates untouched
    subject = new.triples[0][0]
    assert subject != "Alan_Bean" and subject.count("_") == 1                  # two new words, same shape
    assert all(t[0] == subject for t in new.triples[:4])                      # renamed consistently
    assert new.triples[1][2] == "Test_pilot"                                  # not verbatim -> kept
    assert new.triples[3][2] == "United_States"                               # not verbatim -> kept
    year = new.triples[2][2]
    assert year.startswith('"') and year.endswith('"') and year[1:-1].isdigit() and len(year) == 6
    # nested names stay consistent: the new "Texas" is the last word of the new "Wheeler, Texas"
    place, texas = new.triples[0][2], new.triples[4][2]
    assert new.triples[4][0] == place and place.endswith(",_" + texas)
    # a partial mention ("Bean left Texas") is renamed with the same words
    assert f"{subject.split('_')[1]} left {texas}." in new.text
    assert "Alan" not in new.text and "Wheeler" not in new.text and " US." in new.text


def test_every_copyable_entity_is_still_copyable_after_the_swap():
    swapper = EntitySwapper(POOL, seed=1)
    for _ in range(50):
        new = swapper.swap(BEAN, rate=0.5)
        for (old_s, _, old_o), (new_s, _, new_o) in zip(BEAN.triples, new.triples):
            for old, renamed in ((old_s, new_s), (old_o, new_o)):
                if is_verbatim(entity_surface(old), BEAN.text):
                    assert is_verbatim(entity_surface(renamed), new.text), (renamed, new.text)


def test_new_words_keep_the_look_of_the_old_ones():
    swapper = EntitySwapper(POOL, seed=2)
    for _ in range(200):
        assert swapper.new_word("1932").isdigit() and len(swapper.new_word("1932")) == 4
        acronym = swapper.new_word("FC")
        assert acronym.isupper() and len(acronym) == 2
        word = swapper.new_word("Texas")
        assert word[0].isupper() and word[1:].islower() and len(word) >= 4 and word.isalpha()


def test_same_seed_gives_the_same_renaming():
    first = EntitySwapper(POOL, seed=7).swap(BEAN, 1.0)
    second = EntitySwapper(POOL, seed=7).swap(BEAN, 1.0)
    other = EntitySwapper(POOL, seed=8).swap(BEAN, 1.0)
    assert first == second and first != other


def test_swapper_needs_capitalized_training_words():
    with pytest.raises(ValueError):
        EntitySwapper([Sample("x", "train", "a b", (("a", "p", "b"),), "c", "w")])


@pytest.mark.skipif(not parquet_path("train").exists(), reason="needs the parquet files (set KGT_DATA_DIR)")
def test_swap_on_real_training_data_keeps_copyable_entities_and_the_triple_structure():
    from kgt.data import load_samples

    train = load_samples("train", download=False)[::7]
    swapper = EntitySwapper(train, seed=0)
    changed = 0
    for sample in train:
        new = swapper.swap(sample, rate=1.0)
        changed += new != sample
        assert len(new.triples) == len(sample.triples)
        for old, renamed in zip(sample.triples, new.triples):
            assert renamed[1] == old[1]
            normalize_triple(renamed)                                         # still a well-formed triple
            assert "|" not in renamed[0] + renamed[2]
            for before, after in ((old[0], renamed[0]), (old[2], renamed[2])):
                if is_verbatim(entity_surface(before), sample.text):
                    assert is_verbatim(entity_surface(after), new.text), sample.sample_id
    assert changed > 0.8 * len(train)                                         # most texts spell out an entity
