import unittest

from src.data.canon import canon, canon_lenient, canon_triple, unique_triples
from src.data.linearize import linearize


class TestCanon(unittest.TestCase):
    def test_underscores_become_spaces(self):
        self.assertEqual(canon("La_Crosse,_Wisconsin"), "La Crosse, Wisconsin")

    def test_enclosing_quotes_removed(self):
        self.assertEqual(canon('"Aarhus, Denmark"'), "Aarhus, Denmark")
        self.assertEqual(canon('" padded "'), "padded")
        self.assertEqual(canon('""twice""'), "twice")

    def test_quotes_that_do_not_enclose_are_kept(self):
        # both forms occur in WebNLG train/val
        self.assertEqual(canon('"52.0"(minutes)'), '"52.0"(minutes)')
        self.assertEqual(canon("Officer's_Star_\"Parasol\""), "Officer's Star \"Parasol\"")

    def test_whitespace_collapsed(self):
        self.assertEqual(canon("  8514837.14  (square kilometres) "), "8514837.14 (square kilometres)")

    def test_case_and_camel_case_kept(self):
        self.assertEqual(canon("cityServed"), "cityServed")
        self.assertNotEqual(canon("Ireland"), canon("ireland"))

    def test_idempotent(self):
        for x in ['"Aarhus, Denmark"', "La_Crosse,_Wisconsin", '"52.0"(minutes)', '""x""', "  _a__b_ ", '"', ""]:
            self.assertEqual(canon(canon(x)), canon(x), x)

    def test_empty_values(self):
        self.assertEqual(canon('""'), "")
        self.assertEqual(canon(" _ "), "")

    def test_lenient(self):
        self.assertEqual(canon_lenient("Squeeze_(The_Velvet_Underground_album)"), "squeeze")
        self.assertEqual(canon_lenient('"100305.0"(minutes)'), "100305.0")
        self.assertEqual(canon_lenient("185.0 (centimetres)"), "185.0")
        self.assertEqual(canon_lenient("a (b (c)) d"), "a d")
        self.assertEqual(canon_lenient("Ireland"), canon_lenient("ireland"))

    def test_canon_triple(self):
        self.assertEqual(canon_triple(("Aarhus_Airport", "cityServed", '"Aarhus, Denmark"')),
                         ("Aarhus Airport", "cityServed", "Aarhus, Denmark"))

    def test_unique_triples(self):
        got = unique_triples([("A_b", "p", '"c"'), ("A b", "p", "c"), ("x", "p", '""'), ("d", "q", "e")])
        self.assertEqual(got, [("A b", "p", "c"), ("d", "q", "e")])


class TestLinearize(unittest.TestCase):
    def test_format(self):
        triples = [("Trane", "foundingDate", "1913-01-01"), ("Trane", "location", "Ireland")]
        self.assertEqual(linearize(triples),
                         "<S> Trane <P> foundingDate <O> 1913-01-01 <S> Trane <P> location <O> Ireland")

    def test_empty(self):
        self.assertEqual(linearize([]), "")


if __name__ == "__main__":
    unittest.main()
