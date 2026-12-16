from __future__ import annotations

import math

from cryomodel.nucleotide.ry_match import (
    best_hits,
    binomial_match_pvalue,
    dna_to_ry,
    enumerate_hits,
    hit_binomial_stats,
    letters_from_hit,
    marker_letters_from_hit,
    normalize_ry,
    ranked_hits,
    ry_match_stats,
    site_comparison,
)


def test_normalize_ry_accepts_u_as_r():
    assert normalize_ry("RUYN") == "RRYN"


def test_dna_to_ry():
    assert dna_to_ry("ATGC") == "RYRY"


def test_n_is_wildcard():
    matches, rate = ry_match_stats("RNN", "RYY")
    assert matches == 3
    assert rate == 1.0


def test_enumerate_exact_forward_hit():
    query = "RYRY"
    ref = "XXXXATGCXXXX"
    # replace X with A so normalize isn't needed — use pure ACGT
    ref = "AAAAATGCAAAA"
    hits = enumerate_hits(ref, query)
    assert hits
    best, score = best_hits(hits)
    assert score == 1.0
    assert any(h.orientation == "forward_53" and h.ref_segment == "ATGC" for h in best)


def test_ranked_and_site_comparison():
    query = "RYRY"
    ref = "AAAAATGCAAAA"
    hits = ranked_hits(enumerate_hits(ref, query))
    top = hits[0]
    rows = site_comparison(query, top)
    assert len(rows) == 4
    assert all(r["match"] for r in rows)


def test_letters_from_hit_with_exclude():
    query = "RYRY"
    ref = "AAAAATGCAAAA"
    hit = best_hits(enumerate_hits(ref, query))[0][0]
    a, b = letters_from_hit(hit, site_exclude=[1])
    assert len(a) == 4
    assert a[1] == "N" and b[1] == "N"
    assert a[0] in "ATGC"


def test_marker_letters_from_hit_strand_b_swaps_chains():
    query = "RYRY"
    ref = "AAAAATGCAAAA"
    hit = best_hits(enumerate_hits(ref, query))[0][0]
    a, b = letters_from_hit(hit)
    ma, mb = marker_letters_from_hit(hit, query_strand="A")
    assert (ma, mb) == (a, b)
    mb_a, mb_b = marker_letters_from_hit(hit, query_strand="B")
    assert mb_a == b and mb_b == a


def test_binomial_perfect_match_length_4():
    n, k, p, neg = binomial_match_pvalue("RYRY", "RYRY")
    assert n == 4 and k == 4
    assert abs(p - 1.0 / 16.0) < 1e-12
    assert abs(neg - math.log10(16.0)) < 1e-9


def test_binomial_half_match():
    # k=2 of n=4 → P(X>=2) = (6+4+1)/16 = 11/16
    n, k, p, neg = binomial_match_pvalue("RYRY", "RYYR")
    assert n == 4 and k == 2
    assert abs(p - 11.0 / 16.0) < 1e-12
    assert neg < 1.0


def test_binomial_all_n_query():
    n, k, p, neg = binomial_match_pvalue("NNNN", "RYRY")
    assert n == 0 and k == 0
    assert p == 1.0 and neg == 0.0


def test_binomial_n_excluded_from_trials():
    n, k, p, neg = binomial_match_pvalue("RNYN", "RYYY")
    # informative sites: R and Y (positions 0,2) → both match → k=2,n=2 → p=0.25
    assert n == 2 and k == 2
    assert abs(p - 0.25) < 1e-12


def test_ranked_hits_uses_binomial_when_query_given():
    query = "RYRY"
    ref = "AAAAATGCAAAA"
    hits = ranked_hits(enumerate_hits(ref, query), query_ry=query)
    assert hits
    top = hit_binomial_stats(query, hits[0])
    assert top["neglog10_p"] >= hit_binomial_stats(query, hits[-1])["neglog10_p"]
