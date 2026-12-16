"""R/Y (purine/pyrimidine) profile matching against DNA sequences.

Used by ChimeraX BaseHunter Align tab and offline tools. DNA: A/G = R, T/C = Y.
Query ``N`` is a wildcard. BaseHunter typo ``U`` is read as ``R``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

DNA_COMP = str.maketrans("ACGTacgt", "TGCAtgca")

ORIENTATION_LABELS = {
    "forward_53": "forward strand 5'→3' (reference as stored)",
    "forward_35": "forward strand 3'→5' (segment reversed)",
    "reverse_53": "reverse (complement) strand 5'→3'",
    "reverse_35": "reverse strand 3'→5' (revcomp segment reversed)",
}


def reverse_complement(dna: str) -> str:
    return dna.translate(DNA_COMP)[::-1]


def dna_to_ry(dna: str) -> str:
    out: List[str] = []
    for b in dna.upper():
        if b in "AG":
            out.append("R")
        elif b in "TC":
            out.append("Y")
        else:
            raise ValueError(f"Invalid DNA base: {b!r}")
    return "".join(out)


def dna_to_ry_if_valid(dna: str) -> Optional[str]:
    try:
        return dna_to_ry(dna)
    except ValueError:
        return None


def normalize_ry(s: str) -> str:
    t = s.upper().replace(" ", "").replace("\n", "").replace("\t", "")
    t = t.replace("U", "R")
    for c in t:
        if c not in "RYN":
            raise ValueError(f"Invalid R/Y symbol: {c!r}")
    return t


def normalize_dna(s: str) -> str:
    t = s.upper().replace(" ", "").replace("\n", "").replace("\t", "")
    for c in t:
        if c not in "ACGT":
            raise ValueError(f"Invalid DNA base: {c!r}")
    return t


def prepare_reference_dna(s: str) -> Tuple[str, bool]:
    """Uppercase reference; ``has_ambiguous`` when non-ACGT letters are present."""
    t = s.upper().replace(" ", "").replace("\n", "").replace("\t", "")
    has_ambiguous = any(c not in "ACGT" for c in t)
    return t, has_ambiguous


def ry_match_stats(query_ry: str, segment_ry: str) -> Tuple[int, float]:
    if len(query_ry) != len(segment_ry):
        raise ValueError("Length mismatch")
    n = len(query_ry)
    matches = sum(1 for a, b in zip(query_ry, segment_ry) if a == "N" or a == b)
    return matches, matches / n if n else 0.0


def binomial_match_pvalue(query_ry: str, segment_ry: str) -> Tuple[int, int, float, float]:
    """
    Coin-flip null for an R/Y match (paper-style binomial approximation).

    Only non-``N`` query sites count as independent trials with success probability 1/2.
    Returns ``(n_trials, k_successes, p_value, neglog10_p)`` where
    ``p_value = P(X >= k)`` for ``X ~ Binomial(n, 0.5)``.
    """
    if len(query_ry) != len(segment_ry):
        raise ValueError("Length mismatch")
    n = 0
    k = 0
    for a, b in zip(query_ry.upper(), segment_ry.upper()):
        if a == "N":
            continue
        n += 1
        if a == b:
            k += 1
    if n == 0:
        return 0, 0, 1.0, 0.0
    # P(X >= k) = sum_{i=k}^n C(n,i) / 2^n
    total = 0
    for i in range(k, n + 1):
        total += math.comb(n, i)
    p_value = total / float(1 << n) if n <= 1023 else total / (2.0**n)
    p_value = float(min(1.0, max(p_value, 0.0)))
    # Floor for -log10 so perfect short matches stay finite in UI.
    neglog10 = 0.0 if p_value <= 0.0 else -math.log10(max(p_value, 1e-300))
    return n, k, p_value, float(neglog10)


@dataclass(frozen=True)
class Hit:
    start_0: int
    orientation: str
    match_count: int
    score: float
    ref_segment: str

    def end_0_exclusive(self) -> int:
        return self.start_0 + len(self.ref_segment)

    @property
    def hit_id(self) -> str:
        return f"{self.start_0}:{self.orientation}:{self.match_count}"


def hit_binomial_stats(query_ry: str, hit: Hit) -> Dict[str, float]:
    """Binomial score for one hit vs query (uses DNA segment R/Y in hit reading direction)."""
    seg_ry = dna_to_ry(hit.ref_segment)
    n, k, p_value, neglog10 = binomial_match_pvalue(query_ry, seg_ry)
    return {
        "n_trials": float(n),
        "k_successes": float(k),
        "p_value": float(p_value),
        "neglog10_p": float(neglog10),
        "match_rate": float(hit.score),
    }


def _swap_ry(symbol: str) -> str:
    if symbol == "R":
        return "Y"
    if symbol == "Y":
        return "R"
    return symbol


def query_ry_on_forward(query_ry: str, orientation: str) -> str:
    if orientation == "forward_53":
        return query_ry
    if orientation == "forward_35":
        return query_ry[::-1]
    if orientation == "reverse_53":
        return "".join(_swap_ry(c) for c in query_ry[::-1])
    if orientation == "reverse_35":
        return "".join(_swap_ry(c) for c in query_ry)
    raise ValueError(f"Unknown orientation: {orientation!r}")


def enumerate_hits(ref_dna: str, query_ry: str) -> List[Hit]:
    n = len(query_ry)
    L = len(ref_dna)
    if n == 0:
        raise ValueError("Query must be non-empty")
    if L < n:
        return []

    out: List[Hit] = []
    for i in range(0, L - n + 1):
        seg = ref_dna[i : i + n]
        seg_rc = reverse_complement(seg)
        seg_f35 = seg[::-1]
        seg_r35 = seg_rc[::-1]
        trials = [
            ("forward_53", seg, dna_to_ry_if_valid(seg)),
            ("forward_35", seg_f35, dna_to_ry_if_valid(seg_f35)),
            ("reverse_53", seg_rc, dna_to_ry_if_valid(seg_rc)),
            ("reverse_35", seg_r35, dna_to_ry_if_valid(seg_r35)),
        ]
        for orient, ref_seg, seg_ry in trials:
            if seg_ry is None:
                continue
            mc, s = ry_match_stats(query_ry, seg_ry)
            out.append(
                Hit(
                    start_0=i,
                    orientation=orient,
                    match_count=mc,
                    score=s,
                    ref_segment=ref_seg,
                )
            )
    return out


def best_hits(all_hits: Sequence[Hit]) -> Tuple[List[Hit], float]:
    if not all_hits:
        return [], 0.0
    best_score = max(h.score for h in all_hits)
    return [h for h in all_hits if h.score == best_score], best_score


def ranked_hits(all_hits: Sequence[Hit], query_ry: Optional[str] = None) -> List[Hit]:
    """Rank hits best-first. If ``query_ry`` is given, sort by −log10(binomial p), then match rate."""
    if not query_ry:
        return sorted(all_hits, key=lambda h: (-h.score, h.start_0, h.orientation))

    def key(h: Hit) -> Tuple[float, float, int, str]:
        stats = hit_binomial_stats(query_ry, h)
        return (-stats["neglog10_p"], -h.score, h.start_0, h.orientation)

    return sorted(all_hits, key=key)


def place_on_full_sequence(query_ry: str, ref_dna: str, hit: Hit) -> Tuple[str, str]:
    L = len(ref_dna)
    n = len(query_ry)
    if len(hit.ref_segment) != n:
        raise ValueError("Hit window length does not match query")
    if hit.start_0 < 0 or hit.start_0 + n > L:
        raise ValueError("Hit window outside reference")
    placed = query_ry_on_forward(query_ry, hit.orientation)
    full_ry = ["N"] * L
    full_dna = ["N"] * L
    for k in range(n):
        i = hit.start_0 + k
        full_ry[i] = placed[k]
        full_dna[i] = ref_dna[i]
    return "".join(full_ry), "".join(full_dna)


def site_comparison(query_ry: str, hit: Hit) -> List[dict]:
    """Per-site query R/Y vs DNA-derived R/Y in the hit reading direction."""
    seg_ry = dna_to_ry(hit.ref_segment)
    rows: List[dict] = []
    for i, (q, d) in enumerate(zip(query_ry, seg_ry)):
        rows.append(
            {
                "index": i,
                "query": q,
                "dna_ry": d,
                "dna_base": hit.ref_segment[i],
                "match": q == "N" or q == d,
            }
        )
    return rows


def letters_from_hit(
    hit: Hit,
    *,
    site_exclude: Optional[Sequence[int]] = None,
) -> Tuple[str, str]:
    """
    Map a hit window to strand letters for Build.

    Returns (strand_a_letters, strand_b_letters) each length = query/window.
    Excluded or query-N sites become ``N`` on both strands.
    Complement of A/T/G/C is used for the opposite strand of the reading-direction DNA.
    """
    exclude = set(int(x) for x in (site_exclude or []))
    dna = hit.ref_segment.upper()
    comp = {"A": "T", "T": "A", "G": "C", "C": "G"}
    a_letters: List[str] = []
    b_letters: List[str] = []
    for i, base in enumerate(dna):
        if i in exclude or base not in comp:
            a_letters.append("N")
            b_letters.append("N")
            continue
        a_letters.append(base)
        b_letters.append(comp[base])
    return "".join(a_letters), "".join(b_letters)


def marker_letters_from_hit(
    hit: Hit,
    *,
    query_strand: str = "A",
    site_exclude: Optional[Sequence[int]] = None,
) -> Tuple[str, str]:
    """
    Map a hit onto Marker A / Marker B letters.

    ``letters_from_hit`` puts the query-strand DNA on the first string.
    ``query_strand`` is the strand used for the Align R/Y profile (``A`` or ``B``).
    """
    query_letters, partner_letters = letters_from_hit(hit, site_exclude=site_exclude)
    if str(query_strand or "A").strip().upper() == "B":
        return partner_letters, query_letters
    return query_letters, partner_letters
