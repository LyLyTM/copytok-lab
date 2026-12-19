"""Benchmarks for copytok-lab: 15 tables, exact oracles + toy decoding.

Run:  PYTHONPATH=. python3 benchmarks/bench_copytok.py
"""

import random
import time
from collections import Counter

from copytok_lab.core import (
    BPE, ByteConstraint, NoConstraint, SAM, TokenConstraint, ToyModel,
    VocabTrie, admitted_token_sequences, count_tokenisations, decode,
    evaluate, gold_producible, make_anchor_like, make_corpus,
    make_legal_like, make_squad_like, span_aligned,
)

CORPUS = make_corpus(random.Random(0))
BPE200 = BPE.train(CORPUS, 200)


def table(title, header, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


def f(x):
    return f"{x:.3f}"


# 1 ---------------------------------------------------------------------
def t1_headline():
    rows = []
    for name, tasks in [("SQuAD-like (span, no leading space)",
                         make_squad_like(random.Random(1), 120)),
                        ("LegalBench-like (quoted term)",
                         make_legal_like(random.Random(1), 80))]:
        r = evaluate(tasks, BPE200)
        rows.append([name, f(r["producible"]),
                     f(r["free"]["em"]), f(r["token"]["em"]),
                     f(r["byte"]["em"]),
                     f(r["free"]["sub"]), f(r["token"]["sub"]),
                     f(r["byte"]["sub"])])
    table("1. Headline: EM / substring rate by constraint (greedy)",
          ["task", "gold producible (token)", "EM free", "EM token",
           "EM byte (fix)", "sub free", "sub token", "sub byte"], rows)


# 2 ---------------------------------------------------------------------
def t2_merges():
    tasks = make_squad_like(random.Random(1), 80)
    rows = []
    for merges in (0, 20, 50, 80, 100, 150, 200, 300, 600):
        bpe = BPE.train(CORPUS, merges)
        r = evaluate(tasks, bpe)
        rows.append([merges, len(bpe.vocab), f(r["producible"]),
                     f(r["free"]["em"]), f(r["token"]["em"]),
                     f(r["byte"]["em"])])
    table("2. BPE merges: bigger vocabulary, worse misalignment",
          ["merges", "vocab", "producible", "EM free", "EM token",
           "EM byte"], rows)


# 3 ---------------------------------------------------------------------
def t3_span_length():
    rng = random.Random(5)
    rows = []
    contexts = [c for c, _ in make_squad_like(rng, 40)]
    for length in (2, 4, 6, 8, 12, 16, 24, 40):
        total = aligned = producible = 0
        for ctx in contexts:
            data = ctx.encode()
            for start in range(0, len(data) - length, 7):
                span = data[start:start + length].decode(errors="ignore")
                if len(span.encode()) != length or not span.strip():
                    continue
                total += 1
                aligned += span_aligned(BPE200, ctx, start, start + length)
                producible += gold_producible(BPE200, ctx, span)
        rows.append([length, total, f(aligned / total),
                     f(producible / total)])
    table("3. Random spans by byte length: aligned / producible share",
          ["span bytes", "spans", "boundary-aligned", "gold producible"],
          rows)


# 4 ---------------------------------------------------------------------
def t4_boundaries():
    rng = random.Random(6)
    counts = Counter()
    prod = Counter()
    for ctx, _ in make_squad_like(rng, 60):
        bounds = {0}
        for s, e in BPE200.token_spans(ctx):
            bounds.add(s)
            bounds.add(e)
        data = ctx.encode()
        for _ in range(30):
            start = rng.randrange(len(data) - 10)
            end = start + rng.randrange(3, 15)
            span = data[start:end].decode(errors="ignore")
            if len(span.encode()) != end - start:
                continue
            key = (start in bounds, end in bounds)
            counts[key] += 1
            prod[key] += gold_producible(BPE200, ctx, span)
    rows = []
    for key in [(True, True), (True, False), (False, True), (False, False)]:
        rows.append([f"start {'aligned' if key[0] else 'inside token'}",
                     f"end {'aligned' if key[1] else 'inside token'}",
                     counts[key], f(prod[key] / counts[key])])
    table("4. Producibility by which span ends hit token boundaries",
          ["start", "end", "spans", "producible"], rows)


# 5 ---------------------------------------------------------------------
def t5_domains():
    rng = random.Random(7)
    domains = {
        "english name": make_squad_like(rng, 60),
        "quoted term": make_legal_like(rng, 60),
        "date/number": [
            (f"The treaty was signed on {d} in the capital city.", d)
            for d in ["17 December 2026", "3 March 1901", "25/12/2026",
                      "1,024 pages", "3.14159", "42 percent"] * 10],
        "code identifier": [
            (f"Call {fn} with the config to start the server.", fn)
            for fn in ["load_config_file", "getUserById", "MAX_RETRY_COUNT",
                       "parseHTTPResponse", "train_model_v2",
                       "compute_loss"] * 10],
        "url / id": [
            (f"See https://example.org/papers/{i} for the full text.",
             f"papers/{i}") for i in range(60)],
        "vietnamese": [
            (f"Trường Đại học Đồng Tháp nằm ở thành phố {c}.", c)
            for c in ["Cao Lãnh", "Sa Đéc", "Hồng Ngự", "Châu Thành",
                      "Tháp Mười", "Lấp Vò"] * 10],
    }
    rows = []
    for name, tasks in domains.items():
        prod = sum(gold_producible(BPE200, c, a) for c, a in tasks) / len(tasks)
        r = evaluate(tasks, BPE200)
        rows.append([name, f(prod), f(r["free"]["em"]), f(r["token"]["em"]),
                     f(r["byte"]["em"])])
    table("5. Domains (BPE trained on English toy corpus only)",
          ["domain", "producible", "EM free", "EM token", "EM byte"], rows)


# 6 ---------------------------------------------------------------------
def t6_tokenisations():
    rows = []
    for ctx, ans in make_squad_like(random.Random(1), 12)[:6]:
        total = count_tokenisations(BPE200, ans.encode())
        token_seqs = admitted_token_sequences(
            TokenConstraint(BPE200.encode(ctx)), 6)
        admitted = sum(1 for s in token_seqs if b"".join(s) == ans.encode())
        rows.append([repr(ans), len(ans.encode()), total, admitted,
                     f(admitted / total) if total else "-"])
    table("6. Tokenisations of the gold answer: how many the token "
          "constraint admits (byte constraint admits all)",
          ["answer", "bytes", "all tokenisations", "admitted by token",
           "share"], rows)


# 7 ---------------------------------------------------------------------
def t7_sam_scaling():
    rows = []
    base = " ".join(CORPUS)
    trie = VocabTrie(BPE200.vocab)
    for n in (100, 500, 2000, 8000, 32000):
        data = (base * (n // len(base) + 1))[:n].encode()
        t0 = time.perf_counter()
        sam = SAM(data)
        t_sam = time.perf_counter() - t0
        from copytok_lab.core import compile_token_transitions, compile_naive
        t0 = time.perf_counter()
        compiled = compile_token_transitions(sam, trie)
        t_trie = time.perf_counter() - t0
        t0 = time.perf_counter()
        compile_naive(sam, BPE200.vocab)
        t_naive = time.perf_counter() - t0
        rows.append([n, sam.num_states, f(sam.num_states / n),
                     sam.num_transitions,
                     sum(len(d) for d in compiled),
                     f"{t_sam * 1000:.1f}", f"{t_trie * 1000:.1f}",
                     f"{t_naive * 1000:.1f}"])
    table("7. SAM + compilation scaling (ms)",
          ["input bytes", "SAM states", "states/byte", "byte transitions",
           "token transitions", "SAM ms", "compile trie ms",
           "compile naive ms"], rows)


# 8 ---------------------------------------------------------------------
def t8_mask_cost():
    ctx, ans = make_squad_like(random.Random(1), 1)[0]
    trie = VocabTrie(BPE200.vocab)
    constraints = {"free": NoConstraint(BPE200),
                   "token": TokenConstraint(BPE200.encode(ctx)),
                   "byte": ByteConstraint(ctx.encode(), BPE200, trie)}
    rows = []
    for name, constraint in constraints.items():
        state = constraint.initial()
        sizes = []
        t0 = time.perf_counter()
        for _ in range(200):
            allowed = constraint.allowed(state)
            sizes.append(len(allowed))
        elapsed = (time.perf_counter() - t0) / 200 * 1e6
        rows.append([name, int(sum(sizes) / len(sizes)), f"{elapsed:.1f}"])
    table("8. Decoding mask: allowed tokens at the first step, cost/call",
          ["constraint", "allowed tokens", "microseconds/call"], rows)


# 9 ---------------------------------------------------------------------
def t9_canon_bonus():
    tasks = make_squad_like(random.Random(1), 80)
    rows = []
    for bonus in (0.0, 0.5, 1.0, 1.5, 2.5, 4.0):
        r = evaluate(tasks, BPE200, canon_bonus=bonus)
        rows.append([bonus, f(r["free"]["em"]), f(r["token"]["em"]),
                     f(r["byte"]["em"])])
    table("9. Model's preference for its own canonical tokenisation",
          ["canon bonus", "EM free", "EM token", "EM byte"], rows)


# 10 --------------------------------------------------------------------
def t10_knowledge_noise():
    tasks = make_squad_like(random.Random(1), 80)
    rows = []
    for knowledge, noise in [(8.0, 0.0), (3.0, 1.0), (2.0, 1.5),
                             (1.6, 1.6), (1.2, 2.0), (0.8, 2.5)]:
        r = evaluate(tasks, BPE200, knowledge=knowledge, noise=noise)
        rows.append([knowledge, noise, f(r["free"]["em"]),
                     f(r["token"]["em"]), f(r["byte"]["em"]),
                     f(r["free"]["sub"])])
    table("10. Model knowledge vs noise (perfect model still blocked)",
          ["knowledge", "noise", "EM free", "EM token", "EM byte",
           "sub free"], rows)


# 11 --------------------------------------------------------------------
def t11_beam():
    tasks = make_squad_like(random.Random(1), 60)
    rows = []
    for width in (1, 2, 4, 8):
        r = evaluate(tasks, BPE200, beam_width=width)
        rows.append([width, f(r["free"]["em"]), f(r["token"]["em"]),
                     f(r["byte"]["em"])])
    table("11. Beam width does not rescue the token constraint",
          ["beam", "EM free", "EM token", "EM byte"], rows)


# 12 --------------------------------------------------------------------
def t12_guidance_eos():
    tasks = make_squad_like(random.Random(1), 80)
    trie = VocabTrie(BPE200.vocab)
    rows = []
    for name, make in [("byte (renormalise)",
                        lambda c: ByteConstraint(c.encode(), BPE200, trie)),
                       ("token (renormalise)",
                        lambda c: TokenConstraint(BPE200.encode(c)))]:
        for guidance in (False, True):
            em = empty = sub = 0
            for i, (ctx, ans) in enumerate(tasks):
                model = ToyModel(BPE200, ctx, ans, seed=i)
                out = decode(model, make(ctx), guidance_eos=guidance)
                em += out == ans.encode()
                empty += not out
                sub += bool(out) and out in ctx.encode()
            rows.append([name, "EOS-on-forbidden" if guidance else "mask",
                         f(em / len(tasks)), f(sub / len(tasks)),
                         f(empty / len(tasks))])
    table("12. Guidance-style EOS substitution vs renormalising mask",
          ["constraint", "enforcement", "EM", "substring", "empty"], rows)


# 13 --------------------------------------------------------------------
def t13_anchors():
    rows = []
    base = make_anchor_like(random.Random(9), 60)
    variants = []
    # Gold span starts at the very beginning of the context (token-aligned
    # start) vs in the middle of a sentence (start token carries a space).
    variants.append(("gold starts at context start",
                     [(ctx, ctx.split(" ")[5],
                       " ".join(ctx.split(" ")[:11])) for ctx, _, _ in base]))
    variants.append(("gold starts mid-sentence", base))
    for label, tasks in variants:
        trie = VocabTrie(BPE200.vocab)
        stats = {k: Counter() for k in ("free", "token", "byte")}
        for i, (ctx, anchor, gold) in enumerate(tasks):
            model = ToyModel(BPE200, ctx, gold, seed=i)
            for name, constraint in {
                    "free": NoConstraint(BPE200),
                    "token": TokenConstraint(BPE200.encode(ctx)),
                    "byte": ByteConstraint(ctx.encode(), BPE200, trie)}.items():
                out = decode(model, constraint).decode(errors="ignore")
                stats[name]["hit"] += anchor in out
                stats[name]["exact"] += out == gold
        rows.append([label] + [f(stats[k]["hit"] / len(tasks)) for k in
                               ("free", "token", "byte")]
                    + [f(stats[k]["exact"] / len(tasks)) for k in
                       ("free", "token", "byte")])
    table("13. Anchor copying (gold = anchor +- 5 words): Hit / exact",
          ["gold position", "Hit free", "Hit token", "Hit byte",
           "exact free", "exact token", "exact byte"], rows)


# 14 --------------------------------------------------------------------
def t14_ambiguity():
    rows = []
    rng = random.Random(11)
    for repeats in (1, 2, 4, 8):
        tasks = []
        for ctx, ans in make_squad_like(rng, 60):
            extra = " ".join(
                f"{rng.choice(['Mary', 'John', 'Sarah'])} "
                f"{rng.choice(['Smith', 'Brown', 'Taylor'])} also "
                f"visited {rng.choice(['Paris', 'London', 'Rome'])}."
                for _ in range(repeats - 1))
            tasks.append(((ctx + " " + extra).strip(), ans))
        r = evaluate(tasks, BPE200)
        rows.append([repeats, f(r["free"]["em"]), f(r["token"]["em"]),
                     f(r["byte"]["em"]), f(r["byte"]["sub"])])
    table("14. More distractor spans in context: verbatim != correct",
          ["similar sentences", "EM free", "EM token", "EM byte",
           "sub byte"], rows)


# 15 --------------------------------------------------------------------
def t15_long_context():
    rows = []
    rng = random.Random(13)
    base_tasks = make_squad_like(rng, 40)
    for extra_sentences in (0, 5, 20, 40):
        tasks = []
        for ctx, ans in base_tasks:
            filler = " ".join(make_corpus(rng, extra_sentences))
            tasks.append(((filler + " " + ctx).strip(), ans))
        t0 = time.perf_counter()
        r = evaluate(tasks, BPE200)
        elapsed = time.perf_counter() - t0
        rows.append([extra_sentences,
                     len(tasks[0][0].encode()),
                     f(r["producible"]), f(r["token"]["em"]),
                     f(r["byte"]["em"]), f"{elapsed:.2f}"])
    table("15. Longer context: producibility stable, compile cost grows",
          ["filler sentences", "context bytes", "producible", "EM token",
           "EM byte", "eval seconds (40 tasks)"], rows)


if __name__ == "__main__":
    start = time.perf_counter()
    for fn in (t1_headline, t2_merges, t3_span_length, t4_boundaries,
               t5_domains, t6_tokenisations, t7_sam_scaling, t8_mask_cost,
               t9_canon_bonus, t10_knowledge_noise, t11_beam,
               t12_guidance_eos, t13_anchors, t14_ambiguity,
               t15_long_context):
        fn()
    print(f"\nTotal: {time.perf_counter() - start:.1f}s")
