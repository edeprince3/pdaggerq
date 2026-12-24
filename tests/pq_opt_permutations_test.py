# -*- coding: utf-8 -*-
"""
Tests of what pq_opt's level 4 gains by putting an equation under one permutation operator.

tests/pq_opt_equivalence_test.py checks that the rewritten equations are right. These tests check
that the rewrite happens where it should: the number of contractions that build a tensor of the
lhs's shape is what sets the run time of the CCSDT t3 residual, far more than the flops do.
"""

import re

import pytest

import pdaggerq

SIZES = {"o": 6, "v": 82}


def optimized(left, T, order, paired=True, right=(("1",),), **options):
    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(paired)
    pq.set_left_operators([[left]])
    pq.set_right_operators([list(r) for r in right])
    for operator in ("f", "v"):
        pq.add_st_operator(1.0, [operator], T)
    pq.simplify()
    opt = pdaggerq.pq_opt({"opt_level": 4, "sizes": SIZES, **options})
    opt.add(pq, "residual", order)
    return opt


def lhs_sized(code, rank):
    """how many contractions and permuted copies give a tensor with the lhs's rank"""
    outputs = re.findall(r"einsum\('([A-Za-z,]+)->([A-Za-z]*)'", code)
    contractions = sum("," in inputs and len(output) == rank for inputs, output in outputs)
    copies = sum("," not in inputs and len(output) == rank for inputs, output in outputs)
    return contractions, copies


@pytest.mark.parametrize("paired", [True, False])
def test_ccsdt_triples(paired):
    # t3 with F_ae, F_mi, W_abef, W_mnij, W_mbej, and t2 with W_abei, W_mbij: seven contractions,
    # then the antisymmetrizer over a,b,c and over i,j,k (five permuted copies each)
    opt = optimized("e3(i,j,k,c,b,a)", ["t1", "t2", "t3"], ["a", "b", "c", "i", "j", "k"], paired)
    contractions, copies = lhs_sized(opt.str("python"), 6)
    assert contractions == 7
    assert copies == 10


@pytest.mark.parametrize("left, T, order", [
    ("e2(i,j,b,a)", ["t1", "t2"], ["a", "b", "i", "j"]),
    ("e3(i,j,k,c,b,a)", ["t1", "t2", "t3"], ["a", "b", "c", "i", "j", "k"]),
])
def test_paired_permutations_do_not_change_the_cost(left, T, order):
    # pdaggerq's choice of operators is a matter of notation once they are all one
    paired, unpaired = (optimized(left, T, order, p).costs()["per_call"] for p in (True, False))
    assert paired == pytest.approx(unpaired)


@pytest.mark.parametrize("sizes", [{"o": 6, "v": 82}, {"o": 20, "v": 100}, {"o": 20, "v": 212}])
def test_ccsd_reads_the_vvvv_integrals_once(sizes):
    # <ab||cd> is contracted as it is, with t2 + t1 t1. adding T1 terms to a copy of it takes fewer
    # flops, but copying it costs more time than that saves
    opt = optimized("e2(i,j,b,a)", ["t1", "t2"], ["a", "b", "i", "j"], sizes=sizes)
    code = opt.str("python")
    assert len(re.findall(r'eri\["vvvv"\]', code)) == 1
    assert not re.search(r'tmps_\["\w*_vvvv"\]', code)


def test_counting_elements_does_not_pick_worse_merges():
    # merges are chosen one at a time. with elements counted, that path alone gave the spin-blocked
    # t3 residual twice the contractions, more flops, and more elements moved
    pq = pdaggerq.pq_helper("fermi")
    pq.set_left_operators([["e3(i,j,k,c,b,a)"]])
    for operator in ("f", "v"):
        pq.add_st_operator(1.0, [operator], ["t1", "t2", "t3"])
    pq.simplify()
    counts = []
    for element_cost in (0, 150):
        opt = pdaggerq.pq_opt({"opt_level": 4, "sizes": {"o": 10, "v": 100}, "element_cost": element_cost})
        for spins in ("aaa", "aab", "abb", "bbb"):
            pq.block_by_spin(dict(zip("abcijk", spins + spins)))
            opt.add(pq, "residual_" + spins, ["a", "b", "c", "i", "j", "k"])
        counts.append(lhs_sized(opt.str("python"), 6)[0])
    assert counts[1] <= counts[0]


def test_no_antisymmetry_keeps_the_operators():
    opt = optimized("e3(i,j,k,c,b,a)", ["t1", "t2", "t3"], ["a", "b", "c", "i", "j", "k"], use_antisymmetry=False)
    assert '"q0001' not in opt.str("python")


def test_partly_antisymmetric_equation():
    # <ia| H |mn,ef> is antisymmetric in e,f and in m,n but not in a,e: only e,f and m,n may be
    # antisymmetrized
    opt = optimized("e1(i,a)", ["t1", "t2"], ["a", "i", "e", "f", "m", "n"], right=(("e2(e,f,n,m)",),))
    code = opt.str("python")
    assert '"q0001' in code
    copied = {(i, o) for i, o in re.findall(r"einsum\('([a-z]{6})->([a-z]{6})', perm_tmp\)", code)}
    assert copied
    for source, target in copied:
        assert source[:2] == target[:2]


if __name__ == "__main__":
    print("Please use pytest to run the tests")
