"""Result objects."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Iterable, List, Optional


@dataclass
class TokenLabel:
    token: str
    label: Optional[str]
    start: Optional[int] = None
    end: Optional[int] = None
    source: str = "model"  # "model", "rule" or "failed"


@dataclass
class TagResult:
    tokens: List[TokenLabel]
    text: Optional[str]
    provider: str
    model: str
    non_language: frozenset = field(default_factory=frozenset, repr=False)
    raw_responses: List[str] = field(default_factory=list, repr=False)

    @property
    def words(self) -> list:
        return [t.token for t in self.tokens]

    @property
    def labels(self) -> list:
        return [t.label for t in self.tokens]

    def pairs(self) -> list:
        return [(t.token, t.label) for t in self.tokens]

    def _language_positions(self, ignore: Optional[Iterable[str]]):
        skip = set(self.non_language if ignore is None else ignore)
        return [(i, t.label) for i, t in enumerate(self.tokens) if t.label is not None and t.label not in skip]

    def switch_points(self, ignore: Optional[Iterable[str]] = None) -> list:
        """Indices of tokens whose language differs from the previous language-bearing token."""
        seq = self._language_positions(ignore)
        return [i for (i, lab), (_, prev) in zip(seq[1:], seq) if lab != prev]

    def _matrix(self, ignore: Optional[Iterable[str]]):
        """(matrix language, its token count, N). The matrix language is the most frequent one;
        on a tie, the one that occurs first. (None, 0, 0) if there are no language tokens."""
        langs = [lab for _, lab in self._language_positions(ignore)]
        if not langs:
            return None, 0, 0
        lang, top = Counter(langs).most_common(1)[0]
        return lang, top, len(langs)

    def cmi(self, ignore: Optional[Iterable[str]] = None) -> float:
        """Code-Mixing Index (Das and Gamback, 2014): 100 * (1 - max_lang / (n - u))."""
        _, top, n = self._matrix(ignore)
        return 100.0 * (1 - top / n) if n else 0.0

    def cu(self, ignore: Optional[Iterable[str]] = None, wm: float = 0.5, wp: float = 0.5) -> float:
        """Utterance-level code-switching measure C_u (Gamback and Das, 2016, Eq. 4).

        100 * (wm * (N - max_lang) + wp * P) / N, where N is the number of language tokens and
        P the number of switch points. The default equal weights give Eq. 11. 0 when N is 0.
        """
        _check_weights(wm, wp)
        _, top, n = self._matrix(ignore)
        if not n:
            return 0.0
        return 100.0 * (wm * (n - top) + wp * len(self.switch_points(ignore))) / n

    def spans(self) -> list:
        """Runs of consecutive tokens with the same label."""
        out = []
        for i, t in enumerate(self.tokens):
            if out and out[-1]["label"] == t.label:
                out[-1]["end_token"] = i
                out[-1]["tokens"].append(t.token)
            else:
                out.append({"label": t.label, "start_token": i, "end_token": i, "tokens": [t.token]})
        return out

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "tokens": [asdict(t) for t in self.tokens],
        }

    def to_conll(self) -> str:
        return "\n".join(f"{t.token}\t{t.label}" for t in self.tokens)


def _check_weights(wm: float, wp: float) -> None:
    if abs(wm + wp - 1) > 1e-9:
        raise ValueError(f"wm and wp must add up to 1, got {wm} + {wp}.")


def cc(
    results: Iterable[TagResult],
    ignore: Optional[Iterable[str]] = None,
    wm: float = 0.5,
    wp: float = 0.5,
    ws: float = 5 / 6,
) -> float:
    """Corpus-level code-switching measure C_c (Gamback and Das, 2016, Eq. 10).

    results: one TagResult per utterance, in corpus order.

    100/U * [sum over utterances of (wm * fm + wp * (fp + delta)) + ws * S], where
    fm = (N - max_lang) / N, fp = P / N, delta = 1 if the utterance's matrix language differs
    from the previous utterance's, and S is the number of utterances with code-switching.
    The default weights give Eq. 12. delta is 0 when either utterance has no language tokens.
    The value is not capped at 100.
    """
    _check_weights(wm, wp)
    results = list(results)
    if not results:
        return 0.0
    total, switched, prev = 0.0, 0, None
    for r in results:
        lang, top, n = r._matrix(ignore)
        if n:
            total += (wm * (n - top) + wp * len(r.switch_points(ignore))) / n
            switched += top < n
        if prev is not None and lang is not None and lang != prev:
            total += wp
        prev = lang
    return 100.0 * (total + ws * switched) / len(results)
