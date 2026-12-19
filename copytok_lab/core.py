"""Toy simulation of token misalignment in substring-constrained decoding.

Paper: "Copying Verbatim Is Not Trivial: Token Misalignment in
Substring-Constrained Decoding" (Docekal, Fajcik & Smrz, arXiv:2612.28536).

Mechanism reproduced here, with exact oracles instead of real LLMs:

* a byte-level BPE tokenizer trained from scratch on a toy corpus
  (GPT-style pre-tokenisation: a leading space joins the following word);
* the *token constraint*: generation may only emit contiguous subsequences
  of the input's own canonical token sequence;
* the *byte constraint*: a byte-level suffix automaton (SAM) of the input
  compiled into token transitions (vocabulary prefix tree walked through
  the SAM from every state), which admits every tokenisation of every
  substring;
* exact enumeration oracles: all substrings, all tokenisations of a byte
  string, all token sequences the two constraints admit;
* a toy "model" that knows the target span but prefers its own canonical
  tokenisation of it, decoded greedily / with beam search under each
  constraint, so the cost of blocking its preferred tokens is measurable.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

# --------------------------------------------------------------------------
# Byte-level BPE
# --------------------------------------------------------------------------

_PRETOKEN = re.compile(r" ?[^\s]+|\s+")


def pretokens(text: str) -> list[str]:
    """GPT-style pre-tokenisation: a single leading space sticks to a word."""
    return _PRETOKEN.findall(text)


class BPE:
    """Byte-level BPE.  Tokens are ``bytes``; merges are learned in order."""

    def __init__(self, merges: list[tuple[bytes, bytes]]):
        self.merges = merges
        self.rank = {pair: i for i, pair in enumerate(merges)}
        vocab = {bytes([b]) for b in range(256)}
        for a, b in merges:
            vocab.add(a + b)
        self.vocab: list[bytes] = sorted(vocab, key=lambda t: (len(t), t))
        self.vocab_set = set(self.vocab)
        self.max_token_len = max(len(t) for t in self.vocab)

    # -- training ---------------------------------------------------------
    @classmethod
    def train(cls, corpus: list[str], num_merges: int) -> "BPE":
        words: Counter[tuple[bytes, ...]] = Counter()
        for text in corpus:
            for piece in pretokens(text):
                words[tuple(bytes([b]) for b in piece.encode())] += 1
        merges: list[tuple[bytes, bytes]] = []
        for _ in range(num_merges):
            pairs: Counter[tuple[bytes, bytes]] = Counter()
            for word, count in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
            merges.append(best)
            new_words: Counter[tuple[bytes, ...]] = Counter()
            for word, count in words.items():
                merged: list[bytes] = []
                i = 0
                while i < len(word):
                    if i + 1 < len(word) and (word[i], word[i + 1]) == best:
                        merged.append(word[i] + word[i + 1])
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                new_words[tuple(merged)] += count
            words = new_words
        return cls(merges)

    # -- encoding ---------------------------------------------------------
    def encode_piece(self, data: bytes) -> list[bytes]:
        symbols = [bytes([b]) for b in data]
        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for pair in zip(symbols, symbols[1:]):
                rank = self.rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged: list[bytes] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best_pair:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols

    def encode(self, text: str) -> list[bytes]:
        out: list[bytes] = []
        for piece in pretokens(text):
            out.extend(self.encode_piece(piece.encode()))
        return out

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Byte span [start, end) of every canonical token of ``text``."""
        spans, pos = [], 0
        for tok in self.encode(text):
            spans.append((pos, pos + len(tok)))
            pos += len(tok)
        return spans


def all_tokenisations(bpe: BPE, data: bytes) -> list[tuple[bytes, ...]]:
    """Oracle: every way to cut ``data`` into vocabulary tokens."""
    if not data:
        return [()]
    out = []
    for tok in bpe.vocab:
        if data.startswith(tok):
            for rest in all_tokenisations(bpe, data[len(tok):]):
                out.append((tok,) + rest)
    return out


def count_tokenisations(bpe: BPE, data: bytes) -> int:
    dp = [0] * (len(data) + 1)
    dp[0] = 1
    for i in range(len(data)):
        if dp[i]:
            for tok in bpe.vocab:
                if data.startswith(tok, i):
                    dp[i + len(tok)] += dp[i]
    return dp[len(data)]


# --------------------------------------------------------------------------
# Suffix automaton over bytes + compilation to token transitions
# --------------------------------------------------------------------------

class SAM:
    """Byte-level suffix automaton: paths from state 0 spell substrings."""

    def __init__(self, data: bytes):
        self.next: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        last = 0
        for byte in data:
            last = self._extend(byte, last)

    def _extend(self, byte: int, last: int) -> int:
        cur = len(self.next)
        self.next.append({})
        self.length.append(self.length[last] + 1)
        self.link.append(0)
        p = last
        while p != -1 and byte not in self.next[p]:
            self.next[p][byte] = cur
            p = self.link[p]
        if p == -1:
            self.link[cur] = 0
        else:
            q = self.next[p][byte]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = len(self.next)
                self.next.append(dict(self.next[q]))
                self.length.append(self.length[p] + 1)
                self.link.append(self.link[q])
                while p != -1 and self.next[p].get(byte) == q:
                    self.next[p][byte] = clone
                    p = self.link[p]
                self.link[q] = self.link[cur] = clone
        return cur

    def walk(self, state: int, data: bytes) -> int | None:
        for byte in data:
            nxt = self.next[state].get(byte)
            if nxt is None:
                return None
            state = nxt
        return state

    def accepts(self, data: bytes) -> bool:
        return self.walk(0, data) is not None

    @property
    def num_states(self) -> int:
        return len(self.next)

    @property
    def num_transitions(self) -> int:
        return sum(len(d) for d in self.next)


class VocabTrie:
    def __init__(self, vocab: list[bytes]):
        self.children: list[dict[int, int]] = [{}]
        self.token_at: list[bytes | None] = [None]
        for tok in vocab:
            node = 0
            for byte in tok:
                nxt = self.children[node].get(byte)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][byte] = nxt
                    self.children.append({})
                    self.token_at.append(None)
                node = nxt
            self.token_at[node] = tok


def compile_token_transitions(sam: SAM, trie: VocabTrie) -> list[dict[bytes, int]]:
    """Paper's compilation: from every SAM state, walk the vocabulary
    prefix tree through the SAM; every vocabulary token reached becomes a
    token transition to the SAM state after its bytes."""
    compiled: list[dict[bytes, int]] = []
    for state in range(sam.num_states):
        transitions: dict[bytes, int] = {}
        stack = [(0, state)]  # (trie node, sam state)
        while stack:
            node, sam_state = stack.pop()
            tok = trie.token_at[node]
            if tok is not None:
                transitions[tok] = sam_state
            for byte, child in trie.children[node].items():
                nxt = sam.next[sam_state].get(byte)
                if nxt is not None:
                    stack.append((child, nxt))
        compiled.append(transitions)
    return compiled


def compile_naive(sam: SAM, vocab: list[bytes]) -> list[dict[bytes, int]]:
    """Baseline compilation: try every vocabulary token from every state."""
    compiled = []
    for state in range(sam.num_states):
        transitions = {}
        for tok in vocab:
            dest = sam.walk(state, tok)
            if dest is not None:
                transitions[tok] = dest
        compiled.append(transitions)
    return compiled


# --------------------------------------------------------------------------
# The two constraints as decoding masks
# --------------------------------------------------------------------------

class ByteConstraint:
    """SAM compiled to token transitions (the paper's fix)."""

    def __init__(self, context: bytes, bpe: BPE, trie: VocabTrie | None = None):
        self.sam = SAM(context)
        self.transitions = compile_token_transitions(
            self.sam, trie or VocabTrie(bpe.vocab))

    def initial(self) -> int:
        return 0

    def allowed(self, state: int) -> dict[bytes, int]:
        return self.transitions[state]


class TokenConstraint:
    """Only contiguous subsequences of the input's canonical tokens.

    State = frozenset of input token positions the output could end at
    (subset construction over "next input token" choices)."""

    def __init__(self, context_tokens: list[bytes]):
        self.tokens = context_tokens

    def initial(self) -> frozenset:
        return frozenset(range(len(self.tokens)))

    def allowed(self, state: frozenset) -> dict[bytes, frozenset]:
        out: dict[bytes, set] = defaultdict(set)
        for pos in state:
            if pos < len(self.tokens):
                out[self.tokens[pos]].add(pos + 1)
        return {tok: frozenset(s) for tok, s in out.items()}


class NoConstraint:
    def __init__(self, bpe: BPE):
        self.vocab = bpe.vocab

    def initial(self) -> None:
        return None

    def allowed(self, state) -> dict[bytes, None]:
        return {tok: None for tok in self.vocab}


# --------------------------------------------------------------------------
# Producibility oracles
# --------------------------------------------------------------------------

def span_aligned(bpe: BPE, context: str, start: int, end: int) -> bool:
    """True iff byte span [start, end) of context starts and ends on
    canonical token boundaries (so the token constraint can emit exactly
    those bytes, in the input's own segmentation)."""
    boundaries = {0}
    for s, e in bpe.token_spans(context):
        boundaries.add(s)
        boundaries.add(e)
    return start in boundaries and end in boundaries


def gold_producible(bpe: BPE, context: str, answer: str) -> bool:
    """Paper's diagnostic: can the token constraint produce the gold answer
    at all?  Its canonical tokenisation must occur as a contiguous
    subsequence of the context's canonical token sequence."""
    ctx = bpe.encode(context)
    ans = bpe.encode(answer)
    if not ans:
        return False
    return any(ctx[i:i + len(ans)] == ans
               for i in range(len(ctx) - len(ans) + 1))


def admitted_token_sequences(constraint, max_tokens: int) -> set[tuple[bytes, ...]]:
    """Oracle: every token sequence of length <= max_tokens a constraint
    admits (non-empty)."""
    out: set[tuple[bytes, ...]] = set()
    frontier = [(constraint.initial(), ())]
    for _ in range(max_tokens):
        nxt = []
        for state, seq in frontier:
            for tok, dest in constraint.allowed(state).items():
                new_seq = seq + (tok,)
                out.add(new_seq)
                nxt.append((dest, new_seq))
        frontier = nxt
    return out


# --------------------------------------------------------------------------
# Toy model + constrained decoding
# --------------------------------------------------------------------------

class ToyModel:
    """Knows the target span; prefers its own canonical tokenisation.

    Score of a candidate token given the bytes generated so far:
    +knowledge if it continues the target, +canon_bonus if it is exactly
    the next token of the target's standalone canonical encoding,
    +distractor if it continues some *other* occurrence / span of the
    context, plus a fixed pseudo-random preference per (offset, token)
    and a small per-byte length term.  EOS scores ``eos_score`` once the
    target is complete, and is heavily penalised before that.
    """

    def __init__(self, bpe: BPE, context: str, answer: str, *,
                 knowledge: float = 2.0, canon_bonus: float = 1.5,
                 distractor: float = 1.8, noise: float = 1.5,
                 seed: int = 0):
        self.bpe = bpe
        self.context = context.encode()
        self.answer = answer.encode()
        self.canon = bpe.encode(answer)
        self.canon_bounds: dict[int, bytes] = {}
        pos = 0
        for tok in self.canon:
            self.canon_bounds[pos] = tok
            pos += len(tok)
        self.knowledge = knowledge
        self.canon_bonus = canon_bonus
        self.distractor = distractor
        self.noise = noise
        self.rng = random.Random(seed)
        self._noise_cache: dict[tuple[int, bytes], float] = {}

    def _noise(self, offset: int, tok: bytes) -> float:
        key = (offset, tok)
        if key not in self._noise_cache:
            self._noise_cache[key] = self.rng.uniform(-self.noise, self.noise)
        return self._noise_cache[key]

    def score(self, generated: bytes, tok: bytes) -> float:
        offset = len(generated)
        s = -3.0 + self._noise(offset, tok) + 0.05 * len(tok)
        if self.answer.startswith(generated + tok):
            s += self.knowledge
            if self.canon_bounds.get(offset) == tok:
                s += self.canon_bonus
        elif (generated + tok) in self.context and generated:
            # Continuing some other verbatim span of the context.
            s += self.distractor
        elif tok in self.context and not generated:
            s += self.distractor
        return s

    def eos_score(self, generated: bytes) -> float:
        if generated == self.answer:
            return 4.0
        if self.answer.startswith(generated) and generated:
            return -2.0  # stopping early: possible but disliked
        return -6.0


def decode(model: ToyModel, constraint, *, beam_width: int = 1,
           max_tokens: int = 40, guidance_eos: bool = False) -> bytes:
    """Greedy (beam_width=1) or beam decoding under a constraint mask.

    ``guidance_eos`` mimics the Guidance behaviour the paper reports: if
    the model's unconstrained favourite token is forbidden and stopping is
    legal, it emits EOS instead of renormalising over allowed tokens."""
    # beam entries: (score, generated bytes, constraint state)
    beam = [(0.0, b"", constraint.initial())]
    finished: list[tuple[float, bytes]] = []
    for _ in range(max_tokens):
        candidates: list[tuple[float, bytes, object]] = []
        for score, generated, state in beam:
            allowed = constraint.allowed(state)
            if guidance_eos and generated:
                favourite = max(model.bpe.vocab,
                                key=lambda t: model.score(generated, t))
                if favourite not in allowed:
                    finished.append((score + model.eos_score(generated),
                                     generated))
                    continue
            finished.append((score + model.eos_score(generated), generated))
            for tok, dest in allowed.items():
                if len(generated) + len(tok) > len(model.answer) + 24:
                    continue
                candidates.append((score + model.score(generated, tok),
                                   generated + tok, dest))
        if not candidates:
            break
        candidates.sort(key=lambda c: -c[0])
        # Deduplicate identical byte strings, keep the best state per bytes.
        seen: set[bytes] = set()
        beam = []
        for cand in candidates:
            if cand[1] in seen:
                continue
            seen.add(cand[1])
            beam.append(cand)
            if len(beam) >= beam_width:
                break
        # Early exit: best finished beats every live beam's ceiling.
        best_finished = max(finished)[0]
        if beam and best_finished > beam[0][0] + 6.0:
            break
    for score, generated, _ in beam:
        finished.append((score + model.eos_score(generated), generated))
    finished = [(s, g) for s, g in finished if g] or finished
    return max(finished)[1]


# --------------------------------------------------------------------------
# Toy corpus / tasks
# --------------------------------------------------------------------------

FIRST = ["James", "Mary", "John", "Patricia", "Robert", "Jennifer",
         "Michael", "Linda", "William", "Elizabeth", "David", "Barbara",
         "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah"]
LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
        "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez",
        "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore"]
CITIES = ["Paris", "London", "Berlin", "Madrid", "Rome", "Vienna",
          "Warsaw", "Prague", "Budapest", "Lisbon", "Dublin", "Oslo",
          "Stockholm", "Helsinki", "Athens", "Cairo", "Nairobi", "Tokyo"]
TOPICS = ["the river", "the treaty", "the museum", "the railway",
          "the harvest", "the festival", "the library", "the harbour",
          "the university", "the cathedral", "the market", "the bridge"]


def make_corpus(rng: random.Random, n: int = 400) -> list[str]:
    corpus = []
    for _ in range(n):
        corpus.append(
            f"{rng.choice(FIRST)} {rng.choice(LAST)} travelled to "
            f"{rng.choice(CITIES)} in {rng.randint(1800, 2024)} and wrote "
            f"about {rng.choice(TOPICS)} near {rng.choice(CITIES)}. "
            f"The report by {rng.choice(FIRST)} {rng.choice(LAST)} "
            f"described {rng.choice(TOPICS)} in detail.")
    return corpus


def make_squad_like(rng: random.Random, n: int) -> list[tuple[str, str]]:
    """(context, answer): answer is a name/city/date span inside context,
    written without a leading space -- the SQuAD setup."""
    tasks = []
    for _ in range(n):
        kind = rng.randrange(3)
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        city = rng.choice(CITIES)
        year = str(rng.randint(1800, 2024))
        context = (f"In {year}, {name} travelled to {city} and wrote "
                   f"about {rng.choice(TOPICS)}. The journey of {name} "
                   f"ended in {rng.choice(CITIES)}.")
        answer = [name, city, year][kind]
        tasks.append((context, answer))
    return tasks


def make_legal_like(rng: random.Random, n: int) -> list[tuple[str, str]]:
    """Answer is a quoted defined term: tokenised the same way inside the
    context and standalone -- the LegalBench setup."""
    terms = ["Effective Date", "Termination Fee", "Confidential Information",
             "Intellectual Property", "Governing Law", "Force Majeure",
             "Material Breach", "Service Level", "Data Controller",
             "Permitted Use", "Change of Control", "Representations"]
    tasks = []
    for _ in range(n):
        term = rng.choice(terms)
        context = (f'This agreement defines "{term}" as the date on which '
                   f'the obligations commence, and "{term}" shall be '
                   f'construed accordingly by the parties.')
        tasks.append((context, f'"{term}"'))
    return tasks


def make_anchor_like(rng: random.Random, n: int, words_each_side: int = 5
                     ) -> list[tuple[str, str, str]]:
    """(context, anchor, gold): copy the anchor extended by words on both
    sides.  The anchor may start/end inside a word (character-level)."""
    tasks = []
    for _ in range(n):
        sentences = []
        for _ in range(6):
            sentences.append(
                f"{rng.choice(FIRST)} {rng.choice(LAST)} travelled to "
                f"{rng.choice(CITIES)} in {rng.randint(1800, 2024)} and "
                f"wrote about {rng.choice(TOPICS)} near "
                f"{rng.choice(CITIES)}.")
        context = " ".join(sentences)
        words = context.split(" ")
        centre = rng.randrange(words_each_side, len(words) - words_each_side)
        gold = " ".join(words[centre - words_each_side:
                               centre + words_each_side + 1])
        anchor_word = words[centre]
        cut_l = rng.randrange(0, max(1, len(anchor_word) // 2))
        cut_r = rng.randrange(max(cut_l + 2, len(anchor_word) // 2),
                              len(anchor_word) + 1)
        anchor = anchor_word[cut_l:cut_r]
        tasks.append((context, anchor, gold))
    return tasks


def evaluate(tasks: list[tuple[str, str]], bpe: BPE, *,
             beam_width: int = 1, seed: int = 0, **model_kw) -> dict:
    """Exact-match / substring / producible rates for the three decoders."""
    trie = VocabTrie(bpe.vocab)
    stats = {name: Counter() for name in ("free", "token", "byte")}
    producible = 0
    for i, (context, answer) in enumerate(tasks):
        producible += gold_producible(bpe, context, answer)
        model = ToyModel(bpe, context, answer, seed=seed + i, **model_kw)
        constraints = {
            "free": NoConstraint(bpe),
            "token": TokenConstraint(bpe.encode(context)),
            "byte": ByteConstraint(context.encode(), bpe, trie),
        }
        for name, constraint in constraints.items():
            out = decode(model, constraint, beam_width=beam_width)
            stats[name]["em"] += out == answer.encode()
            stats[name]["sub"] += bool(out) and out in context.encode()
            stats[name]["empty"] += not out
            stats[name]["len"] += len(out)
    n = len(tasks)
    result = {"producible": producible / n}
    for name, counter in stats.items():
        result[name] = {k: counter[k] / n for k in ("em", "sub", "empty")}
        result[name]["mean_len"] = counter["len"] / n
    return result
