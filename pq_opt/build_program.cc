//
// pdaggerq - A code for bringing strings of creation / annihilation operators to normal order.
// Filename: build_program.cc
// Copyright (C) 2020 A. Eugene DePrince III
//
// Author: A. Eugene DePrince III <adeprince@fsu.edu>
//
// This file is part of the pdaggerq package.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

#include "passes.h"

#include <map>
#include <set>

#include <cstdio>

namespace pdaggerq::opt {

namespace {

// the intermediates a tree reads that are freed after their last use: tmps_, and the
// reused_ ones listed in free_reused
void intermediates_read(const ExprPtr &e, const std::set<std::string> &free_reused, std::vector<TensorRef> &found) {
    if (!e) return;
    if (e->is_leaf()) {
        const TensorRef &t = *e->leaf;
        if (t.name == "tmps_" || (t.name == "reused_" && free_reused.count(t.key))) found.push_back(t);
        return;
    }
    for (const ExprPtr &arg : e->args) intermediates_read(arg, free_reused, found);
}

// "tmps_[0001_ov](k,i)"-style lhs text for comments; just the name for an equation
std::string lhs_text(const TensorRef &lhs) {
    if (lhs.key.empty()) return lhs.name;
    std::string s = lhs.name + "[" + lhs.key + "](";
    for (size_t i = 0; i < lhs.idx.size(); i++) s += (i ? "," : "") + lhs.idx[i].label;
    return s + ")";
}

bool same_perms(const std::vector<PermTerm> &a, const std::vector<PermTerm> &b) {
    if (a.size() != b.size()) return false;
    for (size_t n = 0; n < a.size(); n++)
        if (a[n].sign != b[n].sign || a[n].swaps != b[n].swaps) return false;
    return true;
}

// the sum of an equation's terms that share one permutation operator: tmps_["p0001_vvvooo"],
// with the lhs's indices (and their blocks in the key, as for other intermediates)
TensorRef permutation_sum(size_t id, const TensorRef &lhs) {
    char number[16];
    std::snprintf(number, sizeof number, "p%04zu", id);
    std::string spaces, blocks;
    for (const Index &i : lhs.idx) {
        spaces += i.space;
        if (i.block) blocks += i.block;
    }
    return TensorRef{"tmps_", std::string(number) + (blocks.empty() ? "" : "_" + blocks) + "_" + spaces, lhs.idx};
}

} // namespace

Program build_program(const std::vector<Equation> &eqs, bool reorder, const Sizes &sizes,
                      const std::set<std::string> &free_reused, bool group_permutations) {
    Program program;
    size_t sums = 0;
    for (const Equation &eq : eqs) {
        // terms that share a permutation operator are summed first and permuted once: P[x] + P[y]
        // = P[x + y]. Applying P costs a pass over the lhs per permutation term (36 for
        // P(ijk)P(abc)), so for e.g. CCSDT's t3 residual this replaces hundreds of such passes
        // with a handful. group[n] lists the terms that share term n's operator, at its first
        // term; a term whose operator no other term has is left alone
        const size_t nterms = eq.terms.size();
        std::vector<std::vector<size_t>> group(nterms);
        std::vector<bool> grouped(nterms, false);
        for (size_t n = 0; n < nterms; n++) {
            if (!group_permutations || grouped[n] || eq.terms[n].perms.empty()) continue;
            std::vector<size_t> members = {n};
            for (size_t m = n + 1; m < nterms; m++)
                if (!grouped[m] && same_perms(eq.terms[n].perms, eq.terms[m].perms)) members.push_back(m);
            if (members.size() < 2) continue;
            for (size_t m : members) grouped[m] = true;
            group[n] = members;
        }

        bool first = true;
        auto term_stmt = [&](const Term &term, const TensorRef &target, bool assign, bool permuted) {
            Stmt stmt;
            stmt.target = target;
            stmt.assign = assign;
            stmt.coeff = term.coeff;
            stmt.rhs = reorder ? optimal_expr(term, eq.lhs.idx, sizes) : flat_expr(term, eq.lhs.idx);
            if (permuted) stmt.perms = term.perms;
            stmt.comment = lhs_text(target) + (assign ? "  = " : " += ") + term.comment;
            program.stmts.push_back(std::move(stmt));
        };
        for (size_t n = 0; n < nterms; n++) {
            if (grouped[n] && group[n].empty()) continue; // emitted with its group
            if (group[n].empty()) {
                term_stmt(eq.terms[n], eq.lhs, first, true);
                first = false;
                continue;
            }
            TensorRef sum = permutation_sum(++sums, eq.lhs);
            for (size_t k = 0; k < group[n].size(); k++) term_stmt(eq.terms[group[n][k]], sum, k == 0, false);

            Stmt stmt;
            stmt.target = eq.lhs;
            stmt.assign = first;
            stmt.coeff = 1.0;
            auto leaf = std::make_shared<Expr>();
            leaf->leaf = std::make_shared<const TensorRef>(sum);
            leaf->idx = sum.idx;
            stmt.rhs = leaf;
            stmt.perms = eq.terms[n].perms;
            stmt.comment = lhs_text(eq.lhs) + (first ? "  = " : " += ") + "P[" + lhs_text(sum) + "]";
            program.stmts.push_back(std::move(stmt));
            first = false;
        }
    }

    // free each intermediate after the last statement that reads it
    std::map<std::string, std::pair<size_t, TensorRef>> last_read;
    for (size_t n = 0; n < program.stmts.size(); n++) {
        std::vector<TensorRef> read;
        intermediates_read(program.stmts[n].rhs, free_reused, read);
        for (const TensorRef &t : read) last_read[t.key] = {n, t};
    }
    for (const auto &[key, entry] : last_read) program.stmts[entry.first].free_after.push_back(entry.second);

    return program;
}

} // namespace pdaggerq::opt
