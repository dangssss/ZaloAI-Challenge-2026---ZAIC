"""Mend unreadable words by their neighbours (a noisy-channel speller over the whole question).

The word rules mend a slip one word at a time, by how often the mended word is asked. That
leaves "táhng 9" unread ("tháng" or "tăng"?) and reads "trkng bình" as "trong bình". This
pass weighs every reading of the question at once:

    score(reading) = sum of log P(word | previous word)   (pairs of well-typed questions)
                   - cost of the slips the reading assumes (one edit, Telex keys, words run together)

and keeps the best one (Viterbi). Pairs come from resources/question_bigrams.json (train-split
shops only, see training_code/data_generation/build_question_bigrams.py); words of the shop's
own data (`protected`) count as known and are never changed.

Which words are looked at: a word the rules left unknown, a word the rules mended as a slip
(their mend is weighed again), and a rare known word ("hạt" in "thuốc hạt chất"), which must
gain far more from its neighbours to change. A mend is kept only when it is clearly better
than every other reading of that word; otherwise an unknown word stays unknown, so the
question stays doubtful and P0 is not trusted on it.

DATAMATE_CONTEXT_SPELL=0 turns the pass off.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Iterable, Optional

from datamate.paths import RESOURCES

BIGRAMS_PATH = RESOURCES / "question_bigrams.json"
NUM = "<n>"
WORD = re.compile(r"[^\W_]+", re.UNICODE)

EDIT = 4.0       # log cost of one typing slip
TELEX = 2.0      # Telex keys left in ("dduowcj")
GLUED = 3.0      # two words typed as one
KNOWN_SWAP = 6.0  # extra cost to replace a word that is itself a known word
UNKNOWN = 12.0    # log cost of a word no question uses (kept as typed)
MARGIN = 1.5      # the kept reading of a word must beat the next one by e^1.5
SHORT_MARGIN = 4.0  # ... and a word of three letters or fewer by e^4
RARE = 30         # known words asked fewer times than this may be a slip of another word
SMOOTH = 5.0      # Witten-Bell style weight of the pair counts
NAME_PAIR = 0.3   # P(next word | word) for two words next to each other in one of the shop's names
NAME_SIMILAR = 0.35  # least character-trigram cosine between a slip and a word of the shop's names


def _fold(text: str) -> str:
    from datamate.question.normalizer import fold
    return fold(text)


def sentence_tokens(text: str) -> list[str]:
    """Folded tokens of a text, any token with a digit as "<n>"."""
    from datamate.question.normalizer import fold_tokens
    return [NUM if any(c.isdigit() for c in t) else t for t in fold_tokens(text)]


def enabled() -> bool:
    return os.environ.get("DATAMATE_CONTEXT_SPELL", "1") != "0" and BIGRAMS_PATH.is_file()


class Model:
    def __init__(self, data: dict):
        self.unigrams: dict[str, int] = data["unigrams"]
        self.bigrams: dict[str, int] = data["bigrams"]
        self.marked: dict[str, str] = data["marked"]
        self.retone: dict[str, str] = data.get("retone", {})
        self.spelled: frozenset[str] = frozenset(data.get("spelled", ()))
        self.toned_pairs: frozenset[str] = frozenset(data.get("toned_pairs", ()))
        self.total = sum(self.unigrams.values())
        self.left: dict[str, int] = {}
        self.types: dict[str, int] = {}
        for pair, n in self.bigrams.items():
            first = pair.split(" ", 1)[0]
            self.left[first] = self.left.get(first, 0) + n
            self.types[first] = self.types.get(first, 0) + 1
        self.after: dict[str, Counter] = {}   # after[a][b]: questions with "a b"
        self.before: dict[str, Counter] = {}  # before[b][a]
        for pair, n in self.bigrams.items():
            first, second = pair.split(" ", 1)
            self.after.setdefault(first, Counter())[second] += n
            self.before.setdefault(second, Counter())[first] += n
        self.words = [w for w in self.unigrams if w != NUM and w.isalpha()]
        self.deletes: dict[str, set[str]] = {}
        for word in self.words:
            for key in _deletes(word, 2 if len(word) >= 5 else 1):
                self.deletes.setdefault(key, set()).add(word)

    def unigram(self, word: str, shop: frozenset[str]) -> float:
        n = self.unigrams.get(word, 0)
        if n == 0 and word in shop:
            n = 3
        return (n + 0.1) / (self.total + 0.1 * len(self.unigrams))

    def logp(self, first: str, second: str, shop: frozenset[str]) -> float:
        """log P(second | first), the pair counts smoothed with the word counts."""
        base = self.unigram(second, shop)
        count = self.left.get(first, 0)
        if not count:
            return math.log(base)
        weight = count / (count + SMOOTH * self.types.get(first, 1))
        return math.log(weight * self.bigrams.get(f"{first} {second}", 0) / count + (1 - weight) * base)

    def near(self, token: str) -> set[str]:
        """Known words within Damerau distance 1 (2 for words of five letters or more)."""
        limit = 2 if len(token) >= 5 else 1
        found: set[str] = set()
        for key in _deletes(token, limit):
            found |= self.deletes.get(key, set())
        return {w for w in found if w != token and _distance(token, w) <= limit}


@lru_cache(maxsize=1)
def load_model() -> Optional[Model]:
    if not BIGRAMS_PATH.is_file():
        return None
    return Model(json.loads(BIGRAMS_PATH.read_text(encoding="utf-8")))


def _deletes(word: str, limit: int) -> set[str]:
    out, frontier = {word}, {word}
    for _ in range(limit):
        frontier = {w[:i] + w[i + 1:] for w in frontier for i in range(len(w))}
        out |= frontier
    return out


def _distance(a: str, b: str) -> int:
    """Damerau-Levenshtein distance (optimal string alignment)."""
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[-1][-1]


def _trigrams(word: str) -> Counter:
    padded = f"#{word}#"
    return Counter(padded[i:i + 3] for i in range(len(padded) - 2))


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(n * b.get(g, 0) for g, n in a.items())
    return dot / math.sqrt(sum(n * n for n in a.values()) * sum(n * n for n in b.values())) if dot else 0.0


def name_near(token: str, names: Iterable[str]) -> list[tuple[str, int]]:
    """(word, edits) of the shop's names a slip may be: close as character-trigram vectors
    (an embedding of spelling: "tgier" ~ "tiger", "smecat" ~ "smecta") and one edit away,
    two for a word of six letters or more."""
    if len(token) < 4:
        return []
    limit = 2 if len(token) >= 6 else 1
    grams = _trigrams(token)
    out = []
    for word in names:
        if word == token or len(word) < 4 or abs(len(word) - len(token)) > limit or not word.isalpha():
            continue
        edits = _distance(token, word)
        if edits <= limit and (edits == 1 or _cosine(grams, _trigrams(word)) >= NAME_SIMILAR):
            out.append((word, edits))
    return out


def _candidates(token: str, model: Model, shop: frozenset[str], open_: bool,
                names: frozenset[str] = frozenset(), names_only: bool = False) -> list[tuple[tuple[str, ...], float]]:
    """(reading, slip cost) of one folded token; the token as typed comes first.

    names_only: a capitalised word, which can only be a slip in one of the shop's names."""
    known = token in model.unigrams or token in shop
    out: list[tuple[tuple[str, ...], float]] = [((token,), 0.0 if known else UNKNOWN)]
    if not open_:
        return out
    if not known:
        out += [((word,), EDIT * edits) for word, edits in name_near(token, names)]
    if names_only:
        return out
    extra = KNOWN_SWAP if known else 0.0
    from datamate.question.normalizer import telex_decode
    decoded = telex_decode(token)
    if decoded != token and decoded in model.unigrams:
        out.append(((decoded,), TELEX + extra))
    for word in model.near(token):
        out.append(((word,), EDIT * _distance(token, word) + extra))
    for word in shop:
        if abs(len(word) - len(token)) <= 1 and word != token and len(token) >= 4 and _distance(token, word) == 1:
            out.append(((word,), EDIT + extra))
    if not known and len(token) >= 4:  # two words typed as one: "bantai", "naofcao" (Telex left in)
        for i in range(1, len(token)):
            halves = []
            for half in (token[:i], token[i:]):
                if model.unigrams.get(half, 0) >= 3 and half.isalpha():
                    halves.append((half, 0.0))
                elif telex_decode(half) != half and model.unigrams.get(telex_decode(half), 0) >= 3:
                    halves.append((telex_decode(half), TELEX))
            if len(halves) == 2:
                out.append(((halves[0][0], halves[1][0]), GLUED + halves[0][1] + halves[1][1]))
    seen, unique = set(), []
    for reading, cost in out:
        if reading not in seen:
            seen.add(reading)
            unique.append((reading, cost))
    return unique


def _logp(model: Model, first: str, second: str, shop: frozenset[str], name_pairs: frozenset[str]) -> float:
    """The question model's log P(second | first), or the pair's place in one of the shop's names."""
    score = model.logp(first, second, shop)
    return max(score, math.log(NAME_PAIR)) if f"{first} {second}" in name_pairs else score


def _path_score(reading: tuple[str, ...], previous: str, model: Model, shop: frozenset[str],
                name_pairs: frozenset[str] = frozenset()) -> float:
    score, last = 0.0, previous
    for word in reading:
        score += _logp(model, last, word, shop, name_pairs)
        last = word
    return score


def correct(text: str, unknown: Iterable[str], mended: Iterable[tuple[str, str]], protected: Iterable[str] = (),
            solid: Iterable[str] = (), name_pairs: Iterable[str] = ()) -> tuple[str, list[tuple[str, str, str]], list[str]]:
    """(text, changes, still unknown): `text` with unreadable words mended by their neighbours.

    `unknown`: words the rules could not read; `mended`: (typed, mended) words the rules changed
    as a slip; the mend is weighed again from what was typed ("trkng" -> "trong" or "trung").
    Rare known words are weighed too, but never a `solid` word (one of the question vocabulary
    or a counting unit: "ship" and "bịch" are rare here, yet real) nor a word of the shop.
    name_pairs: word pairs inside the shop's names ("bia tiger"): a slip in a name ("Bia Tgier
    330ml") is read by the name's other words; a capitalised word may only become a name's word.
    """
    model = load_model()
    unknown = list(unknown)
    if model is None:
        return text, [], unknown
    names = frozenset(protected)
    shop = names | frozenset(solid)
    pairs = frozenset(name_pairs)
    unknown_folded = {_fold(w) for w in unknown}
    typed_as = {_fold(after): _fold(before) for before, after in mended
                if len(_fold(after).split()) == 1 and _fold(before).isalpha()}
    matches = list(WORD.finditer(text))
    tokens: list[str] = []
    slots: list[list[tuple[tuple[str, ...], float]]] = []
    real_marked: set[int] = set()
    real_bare: set[int] = set()
    for index, match in enumerate(matches):
        word = match.group(0)
        folded = _fold(word)
        token = NUM if any(c.isdigit() for c in folded) else folded
        tokens.append(token)
        name = index > 0 and word != word.lower()
        if token in typed_as and not name:  # a rule's mend: weigh the readings of what was typed
            typed = typed_as[token]
            readings = _candidates(typed, model, shop, True)[1:]
            own = [c for r, c in readings if r == (token,)]
            others = [(r, c) for r, c in readings if r != (token,)]
            slots.append([((token,), own[0] if own else EDIT * max(_distance(typed, token), 1)), *others])
            continue
        from datamate.question.normalizer import is_syllable
        real = is_syllable(token) and token not in unknown_folded  # a whole syllable the rules let pass
        if real and word.lower() != folded:
            real_marked.add(index)  # typed with marks as a real syllable ("nhiệt", "gái"): a word, not a slip
        elif real:
            real_bare.add(index)    # a bare syllable ("ua"): mended only when both neighbours vouch
        if name:  # capitalised: a name; only a slip in one of the shop's names is mended
            open_ = (bool(pairs) and token.isalpha() and token not in shop and token not in model.unigrams
                     and index not in real_marked)
            slots.append(_candidates(token, model, shop, open_, names, names_only=True))
            continue
        open_ = (token != NUM and token.isalpha() and token not in shop and index not in real_marked
                 and (token in unknown_folded or token not in model.unigrams
                      or model.unigrams.get(token, 0) < RARE))
        slots.append(_candidates(token, model, shop, open_, names if pairs else frozenset()))
    if not any(len(s) > 1 for s in slots):
        text, real = mend_real_words(text, pairs)
        text, toned = _retone(text, model, names)
        return text, real + toned, unknown
    # Viterbi over readings: state = index of the reading chosen at each position.
    best: list[list[float]] = []
    back: list[list[int]] = []
    for i, slot in enumerate(slots):
        row, links = [], []
        for reading, cost in slot:
            if i == 0:
                row.append(_path_score(reading, "<s>", model, shop, pairs) - cost)
                links.append(-1)
                continue
            options = [best[i - 1][k] + _path_score(reading, slots[i - 1][k][0][-1], model, shop, pairs)
                       for k in range(len(slots[i - 1]))]
            k = max(range(len(options)), key=options.__getitem__)
            row.append(options[k] - cost)
            links.append(k)
        best.append(row)
        back.append(links)
    end = [best[-1][k] + _logp(model, slots[-1][k][0][-1], "</s>", shop, pairs) for k in range(len(slots[-1]))]
    choice = [0] * len(slots)
    choice[-1] = max(range(len(end)), key=end.__getitem__)
    for i in range(len(slots) - 1, 0, -1):
        choice[i - 1] = back[i][choice[i]]
    # Keep a mend only when it clearly beats every other reading of that word in place.
    changes: list[tuple[str, str, str]] = []
    out, position, still = [], 0, set(unknown_folded)
    for i, match in enumerate(matches):
        out.append(text[position:match.start()])
        position = match.end()
        word, slot, k = match.group(0), slots[i], choice[i]
        reading = slot[k][0]
        if k == 0 or len(slot) == 1:
            out.append(word)
            continue
        before = slots[i - 1][choice[i - 1]][0][-1] if i else "<s>"
        after = slots[i + 1][choice[i + 1]][0][0] if i + 1 < len(slots) else "</s>"
        local = [_path_score(r, before, model, shop, pairs) + _logp(model, r[-1], after, shop, pairs) - c
                 for r, c in slot]
        rivals = [s for j, s in enumerate(local) if j != k]
        # "hny": hnay? huỷ? too short to tell; a bare syllable ("nhiet") is a word unless far outweighed
        margin = MARGIN if len(tokens[i]) > 3 and i not in real_bare else SHORT_MARGIN
        # a neighbour must vouch for the mend: "tháng 9" is a pair of well-typed questions,
        # "phí shop" is not, so "Phí ship" is left as written (a word may be a name or a loan)
        left = model.bigrams.get(f"{before} {reading[0]}", 0) > 0 or f"{before} {reading[0]}" in pairs
        right = model.bigrams.get(f"{reading[-1]} {after}", 0) > 0 or f"{reading[-1]} {after}" in pairs
        vouched = (left and right) if i in real_bare else (left or right)
        if local[k] - max(rivals) < margin or not vouched:
            out.append(word)
            continue
        # a word of the shop's names stays bare: names are matched folded, and marks guessed
        # from questions may be another word's ("chay" of "cháy cạnh" is not "chạy")
        new = " ".join(w if w in names else model.marked.get(w, w) for w in reading)
        if word[:1].isupper():
            new = new[:1].upper() + new[1:]
        changes.append((word, new, "context"))
        still.discard(tokens[i])
        out.append(new)
    out.append(text[position:])
    text, real = mend_real_words("".join(out), pairs)  # before the marks are set: "lã gộp" is "lãi", not "là"
    text, toned = _retone(text, model, names)
    return text, changes + real + toned, [w for w in unknown if _fold(w) in still]


COLLOCATION_SHARE = 0.3  # a neighbour "calls for" a word it goes with in this share of questions or more
COLLOCATION_MIN = 5      # ... and in this many questions at least
END_SHARE = 0.8          # a word read at the end of a question needs a neighbour this sure


def _ends(model: Model, word: str) -> bool:
    """A word questions nearly always end with ("vậy", "nha", "không"): the question ends there."""
    n = sum(model.after.get(word, Counter()).values())
    return n >= 5 and model.after[word].get("</s>", 0) / n >= 0.5


def _one_dropped(short: str, long: str) -> bool:
    return len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def mend_real_words(text: str, name_pairs: Iterable[str] = ()) -> tuple[str, list[tuple[str, str, str]]]:
    """(text, changes): real words typed for another word, read by a neighbour that calls for that word.

    A slip may give a real word: "bị huynh" for "bị huỷ", "lã gộp" for "lãi gộp", "thuốc hạt
    chất" for "hoạt chất", "phần tăm" for "phần trăm". `correct` never swaps a word of the
    question vocabulary or of the shop; this pass does, only when all of these hold:
    - a neighbour calls for another word: it goes with that word in three in ten questions
      or more ("gộp" follows "lãi", "chất" follows "hoạt"), and the typed word never stands
      next to it in a question;
    - the typed word is that word through one slip: one edit (two in a word of five letters),
      or, for a word typed with marks no question uses ("lã", "hạt", "gày"), that word with
      one letter left out;
    - the other neighbour is no evidence against it: it stands next to the new word in
      questions, or is the question's start, end or a number;
    - a word typed without marks stands next to neither neighbour in any question (at the
      end of a question, the calling neighbour must be eight in ten sure); a word typed with
      the marks questions write it with ("tiền trừ bằng điểm") is meant and left;
    - no word next to it in one of the shop's names ("Bia Tiger lon") or next to a
      capitalised name ("một con Cá lóc"), no capitalised word, no counting unit typed as
      such ("một con", "bao nhiêu nồi").
    Run before the marks are set (`_retone`), which would read "lã gộp" as "là gộp". Over the 3000
    train questions and the synthetic, canon and perturbed sets it changed no word.
    """
    model = load_model()
    if model is None:
        return text, []
    pairs = frozenset(name_pairs)
    from datamate.question.normalizer import UNIT_WORDS
    matches = list(WORD.finditer(text))
    tokens = [NUM if any(c.isdigit() for c in _fold(m.group(0))) else _fold(m.group(0)) for m in matches]

    def seen(a: str, b: str) -> bool:
        return model.bigrams.get(f"{a} {b}", 0) > 0 or f"{a} {b}" in pairs

    changes: list[tuple[str, str, str]] = []
    out, position = [], 0
    for i, match in enumerate(matches):
        out.append(text[position:match.start()])
        position = match.end()
        word = match.group(0)
        lower, token = word.lower(), tokens[i]
        out.append(word)
        odd = lower != token and lower not in model.spelled  # marks no question writes this word with
        if lower != token and not odd:
            continue  # typed with the marks questions write it with ("tiền trừ bằng điểm"): meant
        if token == NUM or not token.isalpha() or (token in UNIT_WORDS and not odd) or (i > 0 and word != lower):
            continue
        before = tokens[i - 1] if i else "<s>"
        after = tokens[i + 1] if i + 1 < len(tokens) else "</s>"
        if f"{before} {token}" in pairs or f"{token} {after}" in pairs:
            continue  # a word of one of the shop's names
        if (i > 1 and matches[i - 1].group(0)[:1].isupper()) or (i + 1 < len(matches) and matches[i + 1].group(0)[:1].isupper()):
            continue  # next to a name: "một con Cá lóc nướng" counts the name's unit
        if _ends(model, after):
            after = "</s>"
        left = before in ("<s>", NUM) or seen(before, token)
        right = after in ("</s>", NUM) or seen(token, after)
        if left and right:
            continue
        if not odd and (left or (right and after != "</s>")):
            continue  # a well-marked word one neighbour vouches for
        at_end = not odd and right  # a bare word read at the end of the question
        best: Optional[tuple[float, str]] = None
        for side, neighbour, other, table, free in (("left", before, after, model.after, not left),
                                                    ("right", after, before, model.before, not right)):
            if neighbour in ("<s>", "</s>", NUM) or not free:
                continue
            calls = table.get(neighbour, Counter())
            total = sum(calls.values())
            for new, n in calls.items():
                share = n / total
                if new in (token, NUM, "<s>", "</s>") or n < COLLOCATION_MIN or share < COLLOCATION_SHARE:
                    continue
                if at_end and share < END_SHARE:
                    continue
                if odd:
                    if not _one_dropped(token, new):
                        continue
                elif _distance(token, new) > (2 if len(token) >= 5 else 1):
                    continue
                if other not in ("<s>", "</s>", NUM) and not (seen(new, other) if side == "left" else seen(other, new)):
                    continue
                if best is None or (share, new) > best:
                    best = (share, new)
        if best is None:
            continue
        new = model.marked.get(best[1], best[1])
        if word[:1].isupper():
            new = new[:1].upper() + new[1:]
        out[-1] = new
        tokens[i] = best[1]  # the next word is read beside the mended one
        changes.append((word, new, "real_word"))
    out.append(text[position:])
    return "".join(out), changes


def _retone(text: str, model: Model, names: frozenset[str]) -> tuple[str, list[tuple[str, str, str]]]:
    """Marks no well-typed question puts on a word, set right: "thạng 3" -> "tháng 3", "quỷ 1" -> "quý 1".

    Only a spelling never seen with those marks, and only toward the spelling questions use
    for that word most of the time; names of the shop and capitalised words are left."""
    changes, out, position = [], [], 0
    matches = list(WORD.finditer(text))
    neighbours = [NUM if any(c.isdigit() for c in m.group(0)) else _fold(m.group(0)) for m in matches]
    for index, match in enumerate(matches):
        out.append(text[position:match.start()])
        position = match.end()
        word = match.group(0)
        lower, folded = word.lower(), _fold(word)
        target = model.retone.get(folded)
        # a neighbour must vouch for the marks: "tháng <n>" is written so, "tận tính" is not
        vouched = target and ((index + 1 < len(matches) and f"{target} {neighbours[index + 1]}" in model.toned_pairs)
                              or (index > 0 and f"{neighbours[index - 1]} {target}" in model.toned_pairs))
        if (vouched and lower != folded and lower != target and lower not in model.spelled
                and model.unigrams.get(folded, 0) >= RARE  # a common word ("thán" may be "tháng", not "thân")
                and folded not in names and not (index > 0 and word != lower)):
            new = target[:1].upper() + target[1:] if word[:1].isupper() else target
            changes.append((word, new, "tone"))
            out.append(new)
        else:
            out.append(word)
    out.append(text[position:])
    return "".join(out), changes
