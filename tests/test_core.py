import random
import unittest

from copytok_lab.core import (
    BPE, ByteConstraint, NoConstraint, SAM, TokenConstraint, ToyModel,
    VocabTrie, admitted_token_sequences, all_tokenisations,
    compile_naive, compile_token_transitions, count_tokenisations, decode,
    evaluate, gold_producible, make_anchor_like, make_corpus,
    make_legal_like, make_squad_like, pretokens, span_aligned,
)


class TestBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bpe = BPE.train(make_corpus(random.Random(0)), 200)

    def test_roundtrip(self):
        for text in ["James Smith travelled to Paris in 1900.",
                     "Xin chào Đồng Tháp, năm 2026!",
                     "a  b\tc\n", ""]:
            joined = b"".join(self.bpe.encode(text))
            self.assertEqual(joined, text.encode())

    def test_pretoken_space_sticks_to_word(self):
        self.assertEqual(pretokens("to Paris now"), ["to", " Paris", " now"])

    def test_leading_space_misalignment_exists(self):
        # The canonical first token of a standalone answer differs from the
        # token covering it inside the context (space merged in).
        ctx = "James Smith travelled to Paris."
        start = ctx.index("Paris")
        covering = [sp for sp in self.bpe.token_spans(ctx)
                    if sp[0] < start < sp[1]]
        self.assertTrue(covering)  # a token straddles the answer start
        self.assertFalse(gold_producible(self.bpe, ctx, "Paris"))

    def test_no_merges_is_byte_level(self):
        bpe = BPE.train(make_corpus(random.Random(0)), 0)
        self.assertEqual(bpe.encode("Paris"),
                         [bytes([b]) for b in b"Paris"])

    def test_token_spans_tile_text(self):
        text = "Mary Johnson wrote about the river."
        spans = self.bpe.token_spans(text)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(text.encode()))
        for (_, e1), (s2, _) in zip(spans, spans[1:]):
            self.assertEqual(e1, s2)

    def test_all_tokenisations_oracle(self):
        toks = all_tokenisations(self.bpe, b"Paris")
        self.assertIn(tuple(self.bpe.encode("Paris")), toks)
        for seq in toks:
            self.assertEqual(b"".join(seq), b"Paris")
        self.assertEqual(len(toks), count_tokenisations(self.bpe, b"Paris"))


class TestSAM(unittest.TestCase):
    def test_accepts_exactly_substrings(self):
        data = b"banana bandana"
        sam = SAM(data)
        subs = {data[i:j] for i in range(len(data))
                for j in range(i + 1, len(data) + 1)}
        for s in subs:
            self.assertTrue(sam.accepts(s), s)
        for s in [b"bananas", b"xyz", b"band", b"nab"]:
            self.assertEqual(sam.accepts(s), s in subs, s)

    def test_state_bound_2n(self):
        rng = random.Random(3)
        for n in (1, 5, 50, 500):
            data = bytes(rng.choice(b"abcd ") for _ in range(n))
            self.assertLessEqual(SAM(data).num_states, max(2, 2 * n - 1))

    def test_compiled_transitions_match_naive(self):
        bpe = BPE.train(make_corpus(random.Random(0)), 120)
        sam = SAM(b"James Smith travelled to Paris in 1900.")
        trie = VocabTrie(bpe.vocab)
        self.assertEqual(compile_token_transitions(sam, trie),
                         compile_naive(sam, bpe.vocab))

    def test_byte_constraint_admits_every_tokenisation(self):
        bpe = BPE.train(make_corpus(random.Random(0)), 120)
        ctx = "to Paris now"
        constraint = ByteConstraint(ctx.encode(), bpe)
        admitted = admitted_token_sequences(constraint, 4)
        for seq in all_tokenisations(bpe, b"Paris"):
            if len(seq) <= 4:
                self.assertIn(seq, admitted)
        for seq in admitted:
            self.assertIn(b"".join(seq), ctx.encode())

    def test_token_constraint_is_strict_subset(self):
        bpe = BPE.train(make_corpus(random.Random(0)), 200)
        ctx = "James Smith travelled to Paris in 1900."
        token_seqs = admitted_token_sequences(
            TokenConstraint(bpe.encode(ctx)), 3)
        byte_seqs = admitted_token_sequences(
            ByteConstraint(ctx.encode(), bpe), 3)
        self.assertTrue(token_seqs < byte_seqs)
        # The standalone answer tokenisation is blocked by token constraint.
        answer_seq = tuple(bpe.encode("Paris"))
        self.assertNotIn(answer_seq, token_seqs)
        self.assertIn(answer_seq, byte_seqs)


class TestProducibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bpe = BPE.train(make_corpus(random.Random(0)), 200)

    def test_quoted_term_producible(self):
        for ctx, ans in make_legal_like(random.Random(1), 20):
            self.assertTrue(gold_producible(self.bpe, ctx, ans))

    def test_squad_like_mostly_blocked(self):
        tasks = make_squad_like(random.Random(1), 80)
        rate = sum(gold_producible(self.bpe, c, a) for c, a in tasks) / 80
        self.assertLess(rate, 0.35)

    def test_span_aligned_boundaries(self):
        ctx = "James Smith travelled to Paris."
        start = ctx.index("Paris")
        self.assertFalse(span_aligned(self.bpe, ctx, start, start + 5))
        self.assertTrue(span_aligned(self.bpe, ctx, start - 1, start + 5))

    def test_more_merges_never_help_producibility_much(self):
        corpus = make_corpus(random.Random(0))
        tasks = make_squad_like(random.Random(1), 60)
        rates = []
        for merges in (0, 100, 300):
            bpe = BPE.train(corpus, merges)
            rates.append(sum(gold_producible(bpe, c, a)
                             for c, a in tasks) / len(tasks))
        self.assertEqual(rates[0], 1.0)
        self.assertLess(rates[2], rates[0])


class TestDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bpe = BPE.train(make_corpus(random.Random(0)), 200)

    def test_constrained_output_always_substring(self):
        tasks = make_squad_like(random.Random(2), 30)
        trie = VocabTrie(self.bpe.vocab)
        for i, (ctx, ans) in enumerate(tasks):
            model = ToyModel(self.bpe, ctx, ans, seed=i)
            for constraint in (TokenConstraint(self.bpe.encode(ctx)),
                               ByteConstraint(ctx.encode(), self.bpe, trie)):
                out = decode(model, constraint)
                self.assertTrue(out and out in ctx.encode(), out)

    def test_byte_fix_recovers_exact_match(self):
        tasks = make_squad_like(random.Random(1), 80)
        result = evaluate(tasks, self.bpe)
        self.assertGreater(result["byte"]["em"], result["token"]["em"] + 0.2)
        self.assertGreaterEqual(result["byte"]["em"],
                                result["free"]["em"] - 0.05)
        self.assertEqual(result["token"]["sub"], 1.0)
        self.assertEqual(result["byte"]["sub"], 1.0)

    def test_legal_like_fix_does_not_matter(self):
        tasks = make_legal_like(random.Random(1), 40)
        result = evaluate(tasks, self.bpe)
        self.assertEqual(result["producible"], 1.0)
        self.assertAlmostEqual(result["token"]["em"],
                               result["byte"]["em"], delta=0.15)

    def test_perfect_model_still_blocked_by_token_constraint(self):
        # Even a model that knows the answer perfectly cannot emit a gold
        # answer the token constraint makes unproducible; byte fix can.
        tasks = make_squad_like(random.Random(1), 40)
        result = evaluate(tasks, self.bpe, knowledge=8.0, canon_bonus=4.0,
                          noise=0.0, distractor=0.0)
        self.assertLessEqual(result["token"]["em"],
                             result["producible"] + 1e-9)
        self.assertEqual(result["byte"]["em"], 1.0)
        self.assertEqual(result["free"]["em"], 1.0)

    def test_guidance_eos_stops_early(self):
        tasks = make_squad_like(random.Random(1), 40)
        trie = VocabTrie(self.bpe.vocab)
        normal = guided = 0
        for i, (ctx, ans) in enumerate(tasks):
            model = ToyModel(self.bpe, ctx, ans, seed=i)
            constraint = ByteConstraint(ctx.encode(), self.bpe, trie)
            normal += decode(model, constraint) == ans.encode()
            guided += decode(model, constraint,
                             guidance_eos=True) == ans.encode()
        self.assertLessEqual(guided, normal)

    def test_anchor_gold_is_substring(self):
        for ctx, anchor, gold in make_anchor_like(random.Random(4), 20):
            self.assertIn(anchor, gold)
            self.assertIn(gold, ctx)


if __name__ == "__main__":
    unittest.main()
