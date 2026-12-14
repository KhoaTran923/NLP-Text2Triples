"""Unit tests of the scratch Transformer (src/transformer); skipped without PyTorch. PyTorch's own layers
(F.scaled_dot_product_attention, nn.MultiheadAttention, F.layer_norm, F.cross_entropy) appear only here, as
references; test_model_uses_no_builtin_transformer_layers checks that the model never calls them."""

import ast
import importlib.util
import math
import random
import types
import unittest
from pathlib import Path
from unittest import mock

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.nn.functional as F
    from torch import nn

    from src.transformer.attention import MultiHeadAttention, scaled_dot_product_attention
    from src.transformer.data import Example, collate, encode_rows, example_cost, make_batches
    from src.transformer.decode import STOPPING, beam_hypotheses, beam_search, gnmt_length_penalty, greedy_decode
    from src.transformer.layers import FeedForward, LayerNorm, PositionalEncoding, Residual, TokenEmbedding
    from src.transformer.loss import label_smoothed_nll
    from src.transformer.masks import causal_mask, decoder_self_mask, padding_mask
    from src.transformer.model import Seq2SeqTransformer, TransformerConfig
    from src.transformer.schedule import noam_lr

ROOT = Path(__file__).resolve().parents[1]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
skip_no_torch = unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")


def tiny_model(seed: int = 0, **overrides) -> "Seq2SeqTransformer":
    cfg = dict(vocab_size=40, pad_id=PAD, d_model=32, n_heads=4, d_ff=64, n_encoder_layers=2,
               n_decoder_layers=2, dropout=0.0, attn_dropout=0.0, max_len=64)
    cfg.update(overrides)
    torch.manual_seed(seed)
    return Seq2SeqTransformer(TransformerConfig(**cfg)).eval()


def random_ids(rows: int, length: int, vocab: int = 40, low: int = 7) -> "torch.Tensor":
    """Ids of ordinary tokens (no pad/bos/eos/unk/markers)."""
    return torch.randint(low, vocab, (rows, length))


@skip_no_torch
class TestMasks(unittest.TestCase):
    def test_padding_mask(self):
        m = padding_mask(torch.tensor([[5, 6, PAD, PAD]]), PAD)
        self.assertEqual(tuple(m.shape), (1, 1, 1, 4))
        self.assertEqual(m.flatten().tolist(), [True, True, False, False])

    def test_causal_mask(self):
        self.assertEqual(causal_mask(3)[0, 0].int().tolist(), [[1, 0, 0], [1, 1, 0], [1, 1, 1]])

    def test_decoder_mask_is_causal_and_hides_padding(self):
        m = decoder_self_mask(torch.tensor([[BOS, 9, PAD]]), PAD)
        self.assertEqual(tuple(m.shape), (1, 1, 3, 3))
        self.assertEqual(m[0, 0].int().tolist(), [[1, 0, 0], [1, 1, 0], [1, 1, 0]])


@skip_no_torch
class TestAttention(unittest.TestCase):
    def test_matches_torch_scaled_dot_product_attention(self):
        torch.manual_seed(0)
        q, k, v = (torch.randn(2, 3, 5, 8, dtype=torch.float64) for _ in range(3))
        mask = torch.rand(2, 1, 5, 5) > 0.4
        mask |= torch.eye(5, dtype=torch.bool)  # every query keeps at least one key
        ours, _ = scaled_dot_product_attention(q, k, v, mask)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        torch.testing.assert_close(ours, ref)
        torch.testing.assert_close(scaled_dot_product_attention(q, k, v)[0], F.scaled_dot_product_attention(q, k, v))

    def test_future_positions_get_zero_weight(self):
        torch.manual_seed(0)
        mha = MultiHeadAttention(16, 4).eval()
        x = torch.randn(2, 6, 16)
        _, w = mha(x, x, x, causal_mask(6), need_weights=True)
        future = ~torch.ones(6, 6, dtype=torch.bool).tril()
        self.assertTrue(torch.all(w[..., future] == 0))
        torch.testing.assert_close(w.sum(-1), torch.ones(2, 4, 6))

    def test_padded_keys_get_zero_weight(self):
        torch.manual_seed(0)
        mha = MultiHeadAttention(16, 4).eval()
        ids = torch.tensor([[9, 9, 9, PAD, PAD], [9, 9, 9, 9, 9]])
        x = torch.randn(2, 5, 16)
        _, w = mha(x, x, x, padding_mask(ids, PAD), need_weights=True)
        self.assertTrue(torch.all(w[0, :, :, 3:] == 0))
        self.assertTrue(torch.all(w[1] > 0))

    def test_matches_torch_multihead_attention(self):
        torch.manual_seed(0)
        d, h = 16, 4
        ours = MultiHeadAttention(d, h).double().eval()
        ref = nn.MultiheadAttention(d, h, batch_first=True).double().eval()
        with torch.no_grad():
            ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
            ref.in_proj_bias.copy_(torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]))
            ref.out_proj.weight.copy_(ours.w_o.weight)
            ref.out_proj.bias.copy_(ours.w_o.bias)
        query = torch.randn(2, 4, d, dtype=torch.float64)
        memory = torch.randn(2, 7, d, dtype=torch.float64)
        mem_ids = torch.tensor([[9] * 7, [9] * 5 + [PAD] * 2])

        # cross-attention with padded keys (PyTorch's key_padding_mask is True where blocked)
        out, w = ours(query, memory, memory, padding_mask(mem_ids, PAD), need_weights=True)
        ref_out, ref_w = ref(query, memory, memory, key_padding_mask=mem_ids == PAD)
        torch.testing.assert_close(out, ref_out)
        torch.testing.assert_close(w.mean(dim=1), ref_w)

        # causal self-attention (PyTorch's attn_mask is True where blocked)
        out = ours(query, query, query, causal_mask(4))
        ref_out, _ = ref(query, query, query, attn_mask=~causal_mask(4)[0, 0])
        torch.testing.assert_close(out, ref_out)

    def test_heads_must_divide_d_model(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(10, 3)


@skip_no_torch
class TestLayers(unittest.TestCase):
    def test_layer_norm_matches_torch(self):
        torch.manual_seed(0)
        ln = LayerNorm(16)
        with torch.no_grad():
            ln.gamma.normal_()
            ln.beta.normal_()
        x = torch.randn(3, 4, 16) * 5 + 2
        torch.testing.assert_close(ln(x), F.layer_norm(x, (16,), ln.gamma, ln.beta, 1e-5))
        self.assertEqual(ln(x.bfloat16()).dtype, torch.bfloat16)

    def test_positional_encoding_formula(self):
        pe = PositionalEncoding(16, max_len=50)
        for pos in (0, 1, 7, 49):
            for i in range(8):
                angle = pos / 10000 ** (2 * i / 16)
                self.assertAlmostEqual(pe.pe[pos, 2 * i].item(), math.sin(angle), places=6)
                self.assertAlmostEqual(pe.pe[pos, 2 * i + 1].item(), math.cos(angle), places=6)
        torch.testing.assert_close(pe(torch.zeros(1, 3, 16), offset=5)[0], pe.pe[5:8])
        self.assertNotIn("pe", pe.state_dict())  # recomputed, never saved
        with self.assertRaises(ValueError):
            pe(torch.zeros(1, 51, 16))

    def test_embedding_is_scaled_and_tied(self):
        torch.manual_seed(0)
        emb = TokenEmbedding(10, 16, pad_id=PAD)
        self.assertTrue(torch.all(emb.weight[PAD] == 0))
        ids = torch.tensor([[1, 4, 0]])
        torch.testing.assert_close(emb(ids), emb.weight[ids] * 4.0)
        hidden, bias = torch.randn(2, 16), torch.randn(10)
        torch.testing.assert_close(emb.project(hidden, bias), hidden @ emb.weight.T + bias)

    def test_feed_forward(self):
        torch.manual_seed(0)
        ffn = FeedForward(16, 32).eval()
        x = torch.randn(2, 3, 16)
        torch.testing.assert_close(ffn(x), ffn.w2(torch.relu(ffn.w1(x))))
        self.assertEqual(tuple(ffn(x).shape), (2, 3, 16))

    def test_residual_post_ln_and_pre_ln(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 16)
        double = lambda h: 2 * h  # noqa: E731
        post, pre = Residual(16, 0.0, norm_first=False), Residual(16, 0.0, norm_first=True)
        torch.testing.assert_close(post(x, double), post.norm(3 * x))
        torch.testing.assert_close(pre(x, double), x + 2 * pre.norm(x))


@skip_no_torch
class TestModel(unittest.TestCase):
    def test_base_parameter_count(self):
        # embedding 8000*512 + output bias 8000 + 6 encoder layers * 3,152,384 + 6 decoder layers * 4,204,032
        self.assertEqual(Seq2SeqTransformer(TransformerConfig(vocab_size=8000)).num_parameters(), 48_242_496)
        pre_ln = Seq2SeqTransformer(TransformerConfig(vocab_size=8000, norm_first=True))
        self.assertEqual(pre_ln.num_parameters(), 48_242_496 + 2 * 1024)  # two final LayerNorms
        # copy: W_q and W_K of the copy attention 2 * (512 * 512 + 512), gate 3 * 512 + 1
        copy = Seq2SeqTransformer(TransformerConfig(vocab_size=8000, copy=True))
        self.assertEqual(copy.num_parameters(), 48_242_496 + 526_849)

    def test_output_projection_is_the_embedding(self):
        model = tiny_model()
        hidden = torch.randn(3, 32)
        torch.testing.assert_close(model.project(hidden), hidden @ model.embedding.weight.T + model.output_bias)
        shapes = [tuple(p.shape) for p in model.parameters()]
        self.assertEqual(shapes.count((40, 32)), 1)  # one vocab x d_model matrix in the whole model

    def test_forward_shape(self):
        logits = tiny_model()(random_ids(2, 7), random_ids(2, 5))
        self.assertEqual(tuple(logits.shape), (2, 5, 40))

    def test_decoder_cannot_see_future_tokens(self):
        for copy in (False, True):
            model = tiny_model(copy=copy)
            src, tgt = random_ids(2, 6), random_ids(2, 8)
            changed = tgt.clone()
            changed[:, 5:] = random_ids(2, 3)
            a, b = model(src, tgt), model(src, changed)
            torch.testing.assert_close(a[:, :5], b[:, :5])
            self.assertFalse(torch.allclose(a[:, 5:], b[:, 5:]))

    def test_padding_does_not_change_outputs(self):
        for copy in (False, True):
            model = tiny_model(copy=copy)
            src, tgt = random_ids(1, 5), random_ids(1, 4)
            alone = model(src, tgt)
            padded_src = torch.cat([src, torch.full((1, 4), PAD)], dim=1)
            padded_tgt = torch.cat([tgt, torch.full((1, 3), PAD)], dim=1)
            torch.testing.assert_close(model(padded_src, padded_tgt)[:, :4], alone, atol=1e-5, rtol=1e-5)
            batch_src = torch.cat([padded_src, random_ids(1, 9)])
            batch_tgt = torch.cat([padded_tgt, random_ids(1, 7)])
            torch.testing.assert_close(model(batch_src, batch_tgt)[:1, :4], alone, atol=1e-5, rtol=1e-5)

    def test_incremental_decoding_matches_forward(self):
        for norm_first in (False, True):
            for copy in (False, True):
                model = tiny_model(norm_first=norm_first, copy=copy)
                src = random_ids(3, 6)
                src[1, 4:] = PAD
                tgt = random_ids(3, 7)
                tgt[:, 0] = BOS
                src_mask = padding_mask(src, PAD)
                memory = model.encode(src, src_mask)
                with torch.no_grad():
                    full = model(src, tgt)
                    caches = model.init_decoder_cache(memory, tgt.size(1), src)
                    steps = [model.decode_step(tgt[:, t], t, caches, src_mask) for t in range(tgt.size(1))]
                for t, step in enumerate(steps):
                    torch.testing.assert_close(step, full[:, t], atol=1e-5, rtol=1e-5,
                                               msg=f"norm_first={norm_first} copy={copy} t={t}")
                with self.assertRaises(ValueError):
                    model.init_decoder_cache(memory, max_len=65, src_ids=src)  # beyond the positions
                if copy:
                    with self.assertRaises(ValueError):  # the copy layer needs the source ids
                        model.init_decoder_cache(memory, max_len=8)

    def test_dropout_only_in_training(self):
        model = tiny_model(dropout=0.3, attn_dropout=0.3)
        src, tgt = random_ids(2, 6), random_ids(2, 5)
        torch.testing.assert_close(model(src, tgt), model(src, tgt))
        model.train()
        self.assertFalse(torch.allclose(model(src, tgt), model(src, tgt)))

    def test_model_uses_no_builtin_transformer_layers(self):
        forbidden = {"Transformer", "TransformerEncoder", "TransformerDecoder", "TransformerEncoderLayer",
                     "TransformerDecoderLayer", "MultiheadAttention", "scaled_dot_product_attention",
                     "multi_head_attention_forward", "LayerNorm", "layer_norm"}
        for path in sorted((ROOT / "src" / "transformer").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Attribute):  # nn.MultiheadAttention, F.scaled_dot_product_attention, ...
                    self.assertNotIn(node.attr, forbidden, f"{path.name}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
                    self.assertFalse({a.name for a in node.names} & forbidden, f"{path.name}:{node.lineno}")
        builtin = (nn.Transformer, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer, nn.MultiheadAttention,
                   nn.LayerNorm)
        self.assertFalse([m for m in tiny_model().modules() if isinstance(m, builtin)])


@skip_no_torch
class TestLoss(unittest.TestCase):
    def test_matches_torch_cross_entropy(self):
        torch.manual_seed(0)
        logits = torch.randn(3, 5, 11)
        target = torch.randint(1, 11, (3, 5))
        target[0, 3:] = PAD
        target[2, 1:] = PAD
        loss, nll, n = label_smoothed_nll(logits, target, PAD, smoothing=0.1)
        flat_logits, flat_target = logits.reshape(-1, 11), target.reshape(-1)
        torch.testing.assert_close(loss, F.cross_entropy(flat_logits, flat_target, ignore_index=PAD,
                                                         label_smoothing=0.1))
        torch.testing.assert_close(nll, F.cross_entropy(flat_logits, flat_target, ignore_index=PAD))
        self.assertEqual(n.item(), 15 - 2 - 4)

    def test_only_padding(self):
        loss, nll, n = label_smoothed_nll(torch.randn(2, 3, 5), torch.full((2, 3), PAD), PAD, 0.1)
        self.assertEqual((loss.item(), nll.item(), n.item()), (0.0, 0.0, 0))

    def test_half_precision_logits_are_scored_in_float32(self):
        loss, _, _ = label_smoothed_nll(torch.randn(2, 3, 5).bfloat16(), torch.ones(2, 3, dtype=torch.long), PAD)
        self.assertEqual(loss.dtype, torch.float32)


@skip_no_torch
class TestGreedyDecode(unittest.TestCase):
    banned = (PAD, BOS, UNK)

    def test_matches_argmax_of_the_full_forward(self):
        """Every generated token is the argmax of forward() on the prefix before it."""
        for copy in (False, True):
            model = tiny_model(seed=1, copy=copy)
            src = random_ids(4, 6)
            src[2, 3:] = PAD
            out = greedy_decode(model, src, BOS, EOS, max_len=12, banned_ids=self.banned)
            tgt_in = torch.cat([torch.full((4, 1), BOS), out[:, :-1]], dim=1)
            with torch.no_grad():
                logits = model(src, tgt_in)
            logits[..., list(self.banned)] = float("-inf")
            expected = logits.argmax(-1)
            for row, ids in enumerate(out.tolist()):
                n = ids.index(EOS) + 1 if EOS in ids else len(ids)
                self.assertEqual(ids[:n], expected[row, :n].tolist(), f"copy={copy}")
                self.assertTrue(all(t == PAD for t in ids[n:]))

    def test_batch_gives_the_same_output_as_one_by_one(self):
        model = tiny_model(seed=2)
        lengths = [3, 7, 5]
        sources = [random_ids(1, n)[0] for n in lengths]
        batch = torch.full((3, 7), PAD)
        for k, s in enumerate(sources):
            batch[k, :len(s)] = s
        together = greedy_decode(model, batch, BOS, EOS, max_len=10, banned_ids=self.banned)
        for k, s in enumerate(sources):
            alone = greedy_decode(model, s[None], BOS, EOS, max_len=10, banned_ids=self.banned)[0].tolist()
            n = alone.index(EOS) + 1 if EOS in alone else len(alone)
            self.assertEqual(together[k, :n].tolist(), alone[:n])

    def test_banned_tokens_are_never_generated(self):
        model = tiny_model()
        with torch.no_grad():
            model.output_bias[UNK] = 1e4
        out = greedy_decode(model, random_ids(2, 5), BOS, EOS, max_len=6, banned_ids=self.banned)
        self.assertNotIn(UNK, out.flatten().tolist())

    def test_stops_when_every_row_has_ended(self):
        model = tiny_model()
        with torch.no_grad():
            model.output_bias[EOS] = 1e4
        out = greedy_decode(model, random_ids(3, 5), BOS, EOS, max_len=20)
        self.assertEqual(out.tolist(), [[EOS]] * 3)

    def test_respects_max_len(self):
        model = tiny_model()
        with torch.no_grad():
            model.output_bias[9] = 1e4
        out = greedy_decode(model, random_ids(2, 5), BOS, EOS, max_len=7)
        self.assertEqual(out.tolist(), [[9] * 7] * 2)


def batch_of(sources: list) -> "torch.Tensor":
    batch = torch.full((len(sources), max(len(s) for s in sources)), PAD)
    for k, s in enumerate(sources):
        batch[k, :len(s)] = s
    return batch


def up_to_eos(ids: list) -> list:
    return ids[:ids.index(EOS) + 1] if EOS in ids else ids


def reference_beam(next_log_probs, beam_size: int, alpha: float, max_len: int, banned=()) -> tuple:
    """Plain beam search of one text, to check beam_hypotheses against: no cache (next_log_probs(prefix)), the
    same candidate rules and no stopping rule. Returns every hypothesis as (score, ids, step it ended at or
    max_len if cut), best first, and the step at which beam_size of them had ended (None if never)."""
    beams, hyps, kth_step = [(0.0, [])], [], None
    for step in range(max_len):
        candidates = [(total + lp, prefix + [t]) for total, prefix in beams
                      for t, lp in enumerate(next_log_probs(prefix)) if t not in banned]
        candidates = sorted(candidates, key=lambda c: c[0], reverse=True)[:2 * beam_size]
        hyps += [(total / gnmt_length_penalty(step + 1, alpha), ids, step)
                 for total, ids in candidates[:beam_size] if ids[-1] == EOS]
        if kth_step is None and len(hyps) >= beam_size:
            kth_step = step
        beams = [c for c in candidates if c[1][-1] != EOS][:beam_size]
    hyps += [(total / gnmt_length_penalty(max_len, alpha), ids, max_len) for total, ids in beams]
    return sorted(hyps, key=lambda h: h[0], reverse=True), kth_step


class ScriptedModel:
    """Stands in for Seq2SeqTransformer in beam search: script[prefix] gives some next-token probabilities, the
    other tokens share the rest unequally (no ties). It reads the prefix from its decoder cache, so it sees
    the right one only if beam search reorders the cache correctly."""

    def __init__(self, script: dict, vocab_size: int):
        self.cfg = types.SimpleNamespace(pad_id=PAD)
        self.script, self.vocab_size, self.steps = script, vocab_size, 0

    def log_probs(self, prefix) -> list:
        given = self.script.get(tuple(prefix), {EOS: 0.5})
        others = [t for t in range(self.vocab_size) if t not in given]
        weight = {t: 1 / (t + 1) for t in others}
        rest = (1 - sum(given.values())) / sum(weight.values())
        return [math.log(given[t] if t in given else rest * weight[t]) for t in range(self.vocab_size)]

    def encode(self, src_ids, src_mask):
        return torch.zeros(src_ids.size(0), 1, 1)

    def init_decoder_cache(self, memory, max_len, src_ids=None):
        return [{key: torch.zeros(memory.size(0), 1, max_len, 1) for key in ("self_k", "self_v")}]

    def decode_step(self, ids, position, caches, src_mask):
        self.steps += 1
        cache = caches[0]["self_k"]
        cache[:, 0, position, 0] = ids.float()  # position 0 holds <bos>
        return torch.tensor([self.log_probs(cache[row, 0, 1:position + 1, 0].long().tolist())
                             for row in range(ids.size(0))])


@skip_no_torch
class TestBeamSearch(unittest.TestCase):
    banned = (PAD, BOS, UNK)

    def test_length_penalty(self):
        self.assertEqual(gnmt_length_penalty(1, 0.6), 1.0)
        self.assertAlmostEqual(gnmt_length_penalty(7, 0.6), 2 ** 0.6)
        self.assertEqual(gnmt_length_penalty(30, 0.0), 1.0)

    def test_beam_size_one_is_greedy(self):
        """Always with "first_k"; with "bound" when there is no length penalty (with
        one, an output found after greedy's <eos> may score better)."""
        for stopping, alpha in (("first_k", 0.6), ("bound", 0.0)):
            for seed, eos_bias in ((0, 0.0), (1, 1.5), (2, 1.5), (3, 2.5)):
                model = tiny_model(seed=seed)
                with torch.no_grad():
                    model.output_bias[EOS] = eos_bias  # rows then end at different steps
                src = random_ids(5, 6)
                src[1, 4:] = PAD
                greedy = greedy_decode(model, src, BOS, EOS, max_len=10, banned_ids=self.banned).tolist()
                beam = beam_search(model, src, BOS, EOS, max_len=10, beam_size=1, length_penalty=alpha,
                                   banned_ids=self.banned, stopping=stopping).tolist()
                for g, b in zip(greedy, beam):
                    self.assertEqual(up_to_eos(b), up_to_eos(g), f"{stopping} seed {seed}")
                    self.assertTrue(all(t == PAD for t in b[len(up_to_eos(b)):]))

    def test_large_beam_finds_the_best_hypothesis(self):
        """Allowed tokens 7, 8 and <eos>, max_len 3: 15 hypotheses in all. A beam of 16
        keeps every one, so it must return the best under the length penalty, found
        here by brute force with the full (uncached) forward pass."""
        banned = [t for t in range(40) if t not in (7, 8, EOS)]
        model = tiny_model(seed=3)
        with torch.no_grad():
            model.output_bias[EOS] = 1.0  # make <eos> competitive
        src = random_ids(1, 5)

        def next_log_probs(prefix):
            with torch.no_grad():
                return torch.log_softmax(model(src, torch.tensor([[BOS] + prefix]))[0, -1], dim=-1).tolist()

        def hypotheses(prefix, total, alpha):
            lp = next_log_probs(prefix)
            n = len(prefix) + 1
            yield (total + lp[EOS]) / gnmt_length_penalty(n, alpha), prefix + [EOS]
            for t in (7, 8):
                if n == 3:  # cut at max_len without <eos>
                    yield (total + lp[t]) / gnmt_length_penalty(3, alpha), prefix + [t]
                else:
                    yield from hypotheses(prefix + [t], total + lp[t], alpha)

        winners = set()
        for alpha in (0.0, 0.6, 3.0):
            expected = sorted(hypotheses([], 0.0, alpha), reverse=True)
            self.assertEqual(len(expected), 15)
            got = beam_hypotheses(model, src, BOS, EOS, max_len=3, beam_size=16, length_penalty=alpha,
                                  banned_ids=banned)[0]
            self.assertEqual(sorted(tuple(ids) for _, ids in got), sorted(tuple(ids) for _, ids in expected))
            scores = {tuple(ids): s for s, ids in got}
            for s, ids in expected:
                self.assertAlmostEqual(scores[tuple(ids)], s, places=5, msg=f"alpha {alpha} {ids}")
            out = beam_search(model, src, BOS, EOS, max_len=3, beam_size=16, length_penalty=alpha,
                              banned_ids=banned)[0].tolist()
            self.assertEqual(up_to_eos(out), expected[0][1], f"alpha {alpha}")
            winners.add(tuple(expected[0][1]))
        self.assertGreater(len(winners), 1)  # the length penalty changes the winner

    def test_hypothesis_scores_match_the_full_forward(self):
        """Every hypothesis must score sum(log p) / lp under the uncached forward pass. Two settings: <eos> never
        wins (all hypotheses run 12 steps while beams move between cache rows), and <eos> wins early (many
        lengths, so the length penalty matters)."""
        alpha, max_len = 0.6, 12
        for seed, eos_bias in ((4, 1.0), (1, 2.5)):
            model = tiny_model(seed=seed)
            with torch.no_grad():
                model.output_bias[EOS] = eos_bias
            src = random_ids(3, 7)
            src[0, 3:] = PAD
            ended = []  # (length, ends with <eos>) of every hypothesis checked
            for row, hyps in enumerate(beam_hypotheses(model, src, BOS, EOS, max_len=max_len, beam_size=4,
                                                       length_penalty=alpha, banned_ids=self.banned)):
                self.assertGreaterEqual(len(hyps), 4)
                self.assertEqual([s for s, _ in hyps], sorted((s for s, _ in hyps), reverse=True))
                for score, ids in hyps:
                    with torch.no_grad():  # banned tokens are removed after the softmax, as in beam search
                        log_p = torch.log_softmax(model(src[row:row + 1], torch.tensor([[BOS] + ids[:-1]]))[0], -1)
                    total = sum(log_p[t, i].item() for t, i in enumerate(ids))
                    self.assertAlmostEqual(score, total / gnmt_length_penalty(len(ids), alpha), places=4,
                                           msg=f"seed {seed} row {row} {ids}")
                    ended.append((len(ids), ids[-1] == EOS))
            if eos_bias == 1.0:  # the settings really cover what they are meant to
                self.assertEqual(set(ended), {(max_len, False)})
            else:
                self.assertGreaterEqual(len({n for n, eos in ended if eos}), 4)

    def assert_matches_reference(self, got, reference, kth_step, k, stopping, msg):
        """With "bound" the k best of the full run; with "first_k" the k best of the
        hypotheses that had ended by the step at which k had ended."""
        if stopping == "first_k" and kth_step is not None:
            reference = [h for h in reference if h[2] <= kth_step]
        self.assertEqual([ids for _, ids in got], [ids for _, ids, _ in reference[:k]], msg)
        for (score, _), (expected, _, _) in zip(got, reference):
            self.assertAlmostEqual(score, expected, places=4, msg=msg)

    def test_stopping_rules_against_a_plain_beam_search(self):
        """Tiny models against reference_beam: "bound" must stop early in some setting and still return the k best
        of the full run. Seed 0 makes hypotheses that end after the best one enter the k best, and texts of one
        batch stop at different steps."""
        alpha, max_len, k = 0.6, 12, 3
        stopped_early = 0
        for seed, eos_bias in ((0, 2.0), (1, 2.5), (5, 1.5)):
            model = tiny_model(seed=seed)
            with torch.no_grad():
                model.output_bias[EOS] = eos_bias
            src = random_ids(3, 6)
            src[1, 4:] = PAD
            references = []
            for row in range(3):
                def next_log_probs(prefix, row=row):
                    with torch.no_grad():
                        logits = model(src[row:row + 1], torch.tensor([[BOS] + prefix]))[0, -1]
                    return torch.log_softmax(logits, dim=-1).tolist()
                references.append(reference_beam(next_log_probs, k, alpha, max_len, self.banned))
            for stopping in STOPPING:
                with mock.patch.object(model, "decode_step", wraps=model.decode_step) as step:
                    got = beam_hypotheses(model, src, BOS, EOS, max_len, k, alpha, self.banned, stopping)
                stopped_early += stopping == "bound" and step.call_count < max_len
                for row, (reference, kth_step) in enumerate(references):
                    self.assert_matches_reference(got[row], reference, kth_step, k, stopping,
                                                  f"seed {seed} {stopping} row {row}")
        self.assertGreater(stopped_early, 0)

    def test_first_k_stops_before_a_longer_better_output(self):
        """The failure seen on val: openings "7 8" and "9 8" reach a triple boundary where <eos> (0.5) competes with
        "<S> 7 8" (0.45, then near certain). Their two <eos> fill k = 2, so "first_k" returns "7 8 <eos>";
        "bound" finds the better-scoring "7 8 <S> 7 8 <eos>" and stops right after it ends."""
        S = 4
        script = {(): {7: 0.5, 9: 0.48}, (7,): {8: 0.97}, (9,): {8: 0.97},
                  (7, 8): {EOS: 0.5, S: 0.45}, (9, 8): {EOS: 0.5, S: 0.45},
                  (7, 8, S): {7: 0.99}, (7, 8, S, 7): {8: 0.99}, (7, 8, S, 7, 8): {EOS: 0.99}}
        model = ScriptedModel(script, vocab_size=10)
        best, steps = {}, {}
        for stopping in STOPPING:
            model.steps = 0
            got = beam_hypotheses(model, random_ids(1, 4, vocab=10), BOS, EOS, max_len=10, beam_size=2,
                                  length_penalty=0.6, banned_ids=self.banned, stopping=stopping)[0]
            reference, kth_step = reference_beam(model.log_probs, 2, 0.6, 10, self.banned)
            self.assert_matches_reference(got, reference, kth_step, 2, stopping, stopping)
            best[stopping], steps[stopping] = got[0][1], model.steps
        self.assertEqual(best, {"first_k": [7, 8, EOS], "bound": [7, 8, S, 7, 8, EOS]})
        self.assertEqual(steps, {"first_k": 3, "bound": 6})

    def test_unknown_stopping_rule(self):
        with self.assertRaises(ValueError):
            beam_hypotheses(tiny_model(), random_ids(1, 4), BOS, EOS, max_len=5, stopping="never")

    def test_batch_gives_the_same_output_as_one_by_one(self):
        model = tiny_model(seed=2)
        with torch.no_grad():
            model.output_bias[EOS] = 1.5
        sources = [random_ids(1, n)[0] for n in (3, 7, 5)]
        together = beam_search(model, batch_of(sources), BOS, EOS, max_len=10, beam_size=3,
                               banned_ids=self.banned).tolist()
        for k, s in enumerate(sources):
            alone = beam_search(model, s[None], BOS, EOS, max_len=10, beam_size=3, banned_ids=self.banned)
            self.assertEqual(up_to_eos(together[k]), up_to_eos(alone[0].tolist()))

    def test_banned_tokens_eos_and_max_len(self):
        model = tiny_model()
        with torch.no_grad():
            model.output_bias[UNK] = 1e4
        out = beam_search(model, random_ids(2, 5), BOS, EOS, max_len=6, beam_size=4, banned_ids=self.banned)
        self.assertNotIn(UNK, out.flatten().tolist())
        with torch.no_grad():
            model.output_bias[UNK] = 0.0
            model.output_bias[EOS] = 1e4
        out = beam_search(model, random_ids(3, 5), BOS, EOS, max_len=20, beam_size=4)
        self.assertEqual(out.tolist(), [[EOS]] * 3)
        with torch.no_grad():
            model.output_bias[EOS] = -1e4  # <eos> never wins: every output is cut at max_len
        out = beam_search(model, random_ids(2, 5), BOS, EOS, max_len=7, beam_size=4, banned_ids=self.banned)
        self.assertEqual(tuple(out.shape), (2, 7))
        self.assertNotIn(EOS, out.flatten().tolist())


@skip_no_torch
class TestCopy(unittest.TestCase):
    banned = (PAD, BOS, UNK)

    def test_mixture_matches_the_formula(self):
        """P(w) = p_gen softmax(logits)(w) + (1 - p_gen) * copy attention summed over the source positions holding w,
        recomputed here one position at a time, without padding, from the model's own layers."""
        model = tiny_model(seed=3, copy=True).double()
        src = torch.tensor([[9, 12, 9, 30, PAD, PAD], [15, 16, 17, 18, 19, 16]])
        tgt = torch.tensor([[BOS, 9, 12, 30], [BOS, 20, 16, 21]])
        ptr = model.pointer
        with torch.no_grad():
            got = model(src, tgt).exp()
            src_mask = padding_mask(src, PAD)
            memory = model.encode(src, src_mask)
            dec_input = model.embed(tgt)
            hidden = model.decoder(dec_input, memory, src_mask, decoder_self_mask(tgt, PAD))
            vocab = torch.softmax(model.project(hidden), dim=-1)
            for b in range(2):
                n = int((src[b] != PAD).sum())
                for t in range(tgt.size(1)):
                    attn = torch.softmax(ptr.w_k(memory[b, :n]) @ ptr.w_q(hidden[b, t]) / math.sqrt(32), dim=0)
                    context = attn @ memory[b, :n]
                    p_gen = torch.sigmoid(ptr.gate(torch.cat([hidden[b, t], context, dec_input[b, t]])))[0]
                    expected = p_gen * vocab[b, t]
                    for i in range(n):
                        expected[src[b, i]] += (1 - p_gen) * attn[i]
                    torch.testing.assert_close(got[b, t], expected, msg=f"row {b} position {t}")
            _, _, weights = ptr.mix(model.project(hidden), hidden, dec_input, ptr.keys(memory), memory, src, src_mask)
        self.assertTrue(torch.all(weights[0, :, 4:] == 0))  # padding is never copied

    def test_distribution_and_gradients(self):
        """Log-probabilities that sum to 1 (also under bf16 autocast, computed in float32) and finite gradients,
        although tokens absent from the source have copy probability 0."""
        model = tiny_model(seed=1, copy=True, dropout=0.1, attn_dropout=0.1).train()
        src = random_ids(3, 6)
        src[1, 4:] = PAD
        tgt_in = random_ids(3, 5)
        tgt_in[:, 0] = BOS
        log_p = model(src, tgt_in)
        torch.testing.assert_close(log_p.exp().sum(-1), torch.ones(3, 5))
        loss, _, _ = label_smoothed_nll(log_p, random_ids(3, 5), PAD, smoothing=0.1)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(model.pointer.gate.weight.grad.abs().sum().item(), 0)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            log_p = model.eval()(src, tgt_in)
        self.assertEqual(log_p.dtype, torch.float32)
        torch.testing.assert_close(log_p.exp().sum(-1), torch.ones(3, 5))

    def test_copies_a_token_the_vocabulary_layer_cannot_produce(self):
        """With tokens 30-39 suppressed in the vocabulary layer and p_gen near 0, every output token is copied."""
        model = tiny_model(seed=0, copy=True)
        with torch.no_grad():
            model.output_bias[30:] = -1e4
            model.pointer.gate.bias.fill_(-30.0)
        src = torch.tensor([[30, 31, 32, PAD], [33, 34, 35, 36]])
        out = greedy_decode(model, src, BOS, EOS, max_len=5, banned_ids=self.banned)
        for row in range(2):
            self.assertLessEqual(set(out[row].tolist()), set(src[row].tolist()) - {PAD})

    def test_beam_search_with_copy(self):
        """Hypothesis scores are sum(log P) / lp under the full forward pass; beam size 1 without length penalty
        gives the greedy output."""
        model = tiny_model(seed=2, copy=True)
        with torch.no_grad():
            model.output_bias[EOS] = 2.0
        src = random_ids(3, 6)
        src[1, 4:] = PAD
        for row, hyps in enumerate(beam_hypotheses(model, src, BOS, EOS, max_len=10, beam_size=3, length_penalty=0.6,
                                                   banned_ids=self.banned)):
            self.assertEqual(len(hyps), 3)
            for score, ids in hyps:
                with torch.no_grad():
                    log_p = torch.log_softmax(model(src[row:row + 1], torch.tensor([[BOS] + ids[:-1]]))[0], -1)
                total = sum(log_p[t, i].item() for t, i in enumerate(ids))
                self.assertAlmostEqual(score, total / gnmt_length_penalty(len(ids), 0.6), places=4)
        greedy = greedy_decode(model, src, BOS, EOS, max_len=10, banned_ids=self.banned).tolist()
        beam = beam_search(model, src, BOS, EOS, max_len=10, beam_size=1, length_penalty=0.0,
                           banned_ids=self.banned).tolist()
        self.assertEqual([up_to_eos(b) for b in beam], [up_to_eos(g) for g in greedy])


@skip_no_torch
class TestOverfit(unittest.TestCase):
    def test_tiny_model_memorises_a_small_batch(self):
        """Learn to reverse 8 random sequences; greedy decoding must then reproduce them."""
        rng = random.Random(0)
        examples = []
        for k in range(8):
            src = [rng.randrange(7, 40) for _ in range(rng.randint(3, 8))]
            examples.append(Example(str(k), src, src[::-1]))
        src, tgt_in, tgt_out = collate(examples, PAD, BOS, EOS)
        for copy in (False, True):
            model = tiny_model(seed=0, copy=copy)
            model.train()
            opt = torch.optim.Adam(model.parameters(), lr=3e-3, betas=(0.9, 0.98), eps=1e-9)
            for _ in range(300):
                loss, _, _ = label_smoothed_nll(model(src, tgt_in), tgt_out, PAD)
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            self.assertLess(loss.item(), 0.05)
            out = greedy_decode(model, src, BOS, EOS, max_len=12, banned_ids=(PAD, BOS, UNK))
            for k, e in enumerate(examples):
                self.assertEqual(out[k, :len(e.tgt) + 1].tolist(), e.tgt + [EOS], f"copy={copy}")


@skip_no_torch
class TestSchedule(unittest.TestCase):
    def test_noam(self):
        peak = noam_lr(4000, 512, 4000)
        self.assertAlmostEqual(peak, (512 * 4000) ** -0.5)
        self.assertAlmostEqual(noam_lr(2000, 512, 4000), peak / 2)  # linear warm-up
        self.assertAlmostEqual(noam_lr(16000, 512, 4000), peak / 2)  # then step^-0.5
        self.assertEqual(noam_lr(0, 512, 4000), noam_lr(1, 512, 4000))
        self.assertAlmostEqual(noam_lr(100, 512, 4000, scale=2.0), 2 * noam_lr(100, 512, 4000))


class _StubTokenizer:
    """encode_sources / encode_targets of a character-level stand-in."""

    def encode_sources(self, texts):
        return [[ord(c) for c in t] for t in texts]

    def encode_targets(self, targets):
        return [[ord(c) for c in t] for t in targets]


@skip_no_torch
class TestBatching(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.examples = [Example(str(k), [9] * rng.randint(1, 40), [9] * rng.randint(1, 60)) for k in range(500)]

    def test_every_example_once_and_within_budget(self):
        for rng in (None, random.Random(1)):
            batches = make_batches(self.examples, max_tokens=256, rng=rng)
            self.assertEqual(sorted(i for b in batches for i in b), list(range(500)))
            for b in batches:
                cost = len(b) * max(example_cost(self.examples[i]) for i in b)
                self.assertTrue(cost <= 256 or len(b) == 1)

    def test_shuffling_is_seeded(self):
        a = make_batches(self.examples, 256, random.Random(5))
        self.assertEqual(a, make_batches(self.examples, 256, random.Random(5)))
        self.assertNotEqual(a, make_batches(self.examples, 256, random.Random(6)))

    def test_example_longer_than_the_budget_gets_its_own_batch(self):
        examples = [Example("a", [9] * 50, [9]), Example("b", [9] * 2, [9])]
        self.assertEqual(sorted(map(sorted, make_batches(examples, max_tokens=10))), [[0], [1]])

    def test_collate_teacher_forcing(self):
        src, tgt_in, tgt_out = collate([Example("a", [7, 8], [10, 11, 12]), Example("b", [9], [13])], PAD, BOS, EOS)
        self.assertEqual(src.tolist(), [[7, 8], [9, PAD]])
        self.assertEqual(tgt_in.tolist(), [[BOS, 10, 11, 12], [BOS, 13, PAD, PAD]])
        self.assertEqual(tgt_out.tolist(), [[10, 11, 12, EOS], [13, EOS, PAD, PAD]])

    def test_encode_rows_truncates_and_counts(self):
        rows = [{"id": "1", "text": "abcdef", "target": "xyz"}, {"id": "2", "text": "ab", "target": "x"}]
        examples, cut = encode_rows(rows, _StubTokenizer(), max_src_len=4, max_tgt_len=3)
        self.assertEqual([len(e.src) for e in examples], [4, 2])
        self.assertEqual([len(e.tgt) for e in examples], [2, 1])  # room left for <eos>
        self.assertEqual(cut, {"truncated_sources": 1, "truncated_targets": 1})


if __name__ == "__main__":
    unittest.main()
