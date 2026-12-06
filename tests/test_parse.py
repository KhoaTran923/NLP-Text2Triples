import unittest

from src.data.linearize import linearize
from src.eval.parse import parse


class TestParse(unittest.TestCase):
    def test_round_trip(self):
        triples = [("Trane", "foundingDate", "1913-01-01"),
                   ("Trane", "foundationPlace", "La Crosse, Wisconsin")]
        self.assertEqual(parse(linearize(triples)), (triples, True))

    def test_fields_are_canonicalised(self):
        self.assertEqual(parse('<S> Aarhus_Airport <P> cityServed <O> "Aarhus, Denmark"'),
                         ([("Aarhus Airport", "cityServed", "Aarhus, Denmark")], True))

    def test_empty_output(self):
        self.assertEqual(parse(""), ([], False))
        self.assertEqual(parse("   "), ([], False))
        self.assertEqual(parse(None), ([], False))

    def test_no_markers(self):
        self.assertEqual(parse("Trane is located in Ireland."), ([], False))

    def test_truncated_last_triple_keeps_valid_ones(self):
        self.assertEqual(parse("<S> a <P> b <O> c <S> d <P> e"), ([("a", "b", "c")], False))

    def test_empty_field(self):
        self.assertEqual(parse("<S> a <P>  <O> c <S> d <P> e <O> f"), ([("d", "e", "f")], False))

    def test_field_empty_after_canonicalisation(self):
        self.assertEqual(parse('<S> "" <P> b <O> c'), ([], False))

    def test_text_before_first_marker(self):
        self.assertEqual(parse("Triples: <S> a <P> b <O> c"), ([("a", "b", "c")], False))

    def test_repeated_marker(self):
        self.assertEqual(parse("<S> a <S> a <P> b <O> c"), ([("a", "b", "c")], False))

    def test_wrong_order_resyncs_at_next_subject(self):
        out = "<P> b <S> a <P> b <O> c <O> x <S> d <P> e <O> f"
        self.assertEqual(parse(out), ([("a", "b", "c"), ("d", "e", "f")], False))

    def test_duplicates_are_kept_for_the_metrics(self):
        self.assertEqual(parse("<S> a <P> b <O> c <S> a <P> b <O> c"),
                         ([("a", "b", "c"), ("a", "b", "c")], True))

    def test_lowercase_markers_are_not_markers(self):
        self.assertEqual(parse("<s> a <p> b <o> c"), ([], False))


if __name__ == "__main__":
    unittest.main()
