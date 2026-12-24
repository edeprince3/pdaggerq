//
// pdaggerq - A code for bringing strings of creation / annihilation operators to normal order.
// Filename: permutations.cc
// Copyright (C) 2020 A. Eugene DePrince III
//
// Author: A. Eugene DePrince III <adeprince@fsu.edu>
// Maintainer: DePrince group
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

// One permutation operator for a whole equation (opt_level 4).
//
// pdaggerq writes each term with the smallest permutation operator that works for it: P(i,j),
// PP3, PP6, ... Terms under different operators cannot be merged as they stand, although they
// may hold the same contraction; e.g. the W_mbej t3 part of the CCSDT t3 residual is split
// between PP3 and PP6 terms.
//
// Let A be the full antisymmetrizer over the lhs labels, the sum of all |G| signed
// permutations. If the equation R = sum_k c_k P_k[X_k] is antisymmetric in those labels, then
// R = A[R] / |G|. Each P_k is a sum of |P_k| signed permutations, and A absorbs any signed
// permutation (A p = sign(p) A), so
//
//     R = A[ sum_k c_k |P_k| / |G| X_k ]
//
// Every term now carries the same operator, and the lhs labels inside it are names only: they
// may be renamed, with the sign of the permutation. The merging passes use both.
//
// This holds only for an equation that is antisymmetric, so that is checked first, on the
// terms themselves: swapping two lhs labels must turn their sum into minus itself.

#include "passes.h"
#include "printer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace pdaggerq::opt {

namespace {

// a product of tensors in canonical form: product = sign * (what text describes). sign is 0
// if the product equals minus itself
struct CanonicalProduct {
    std::string text;
    int sign = 0;
};

/**
 * the canonical form of a product of tensors, up to the names of summed labels, the order of the
 * tensors, and the tensors' antisymmetry
 *
 * the order of the indices in an antisymmetric group only matters for the sign, so a summed
 * label is described by the slots it sits in, where a slot is a tensor and either an
 * antisymmetric group or a single position. two labels in the same slots are interchangeable:
 * swapping them flips the sign of both groups. sorting each group by these descriptions
 * therefore gives one form per order of the tensors, with no search over arrangements; only
 * tensors with the same name and block need to be tried in every order
 */
CanonicalProduct canonical_product(std::vector<TensorRef> tensors, const std::set<std::string> &external) {
    auto kind_of = [](const TensorRef &t) { return t.name + "[" + t.key + "]" + std::to_string(t.rank()); };
    std::stable_sort(tensors.begin(), tensors.end(),
                     [&](const TensorRef &x, const TensorRef &y) { return kind_of(x) < kind_of(y); });
    std::vector<std::string> kind;
    for (const TensorRef &t : tensors) kind.push_back(kind_of(t));

    std::vector<size_t> order(tensors.size());
    for (size_t n = 0; n < order.size(); n++) order[n] = n;

    CanonicalProduct best;
    bool found = false;
    do {
        // only orders that keep tensors of different kinds in place
        bool sorted = true;
        for (size_t n = 0; n < order.size() && sorted; n++) sorted = kind[order[n]] == kind[n];
        if (!sorted) continue;

        // the slots of each summed label
        std::map<std::string, std::string> description;
        for (size_t n = 0; n < order.size(); n++) {
            const TensorRef &t = tensors[order[n]];
            for (size_t p = 0; p < t.idx.size(); p++) {
                std::string slot = "p" + std::to_string(p);
                for (size_t g = 0; g < t.antisymmetric.size(); g++)
                    for (size_t q : t.antisymmetric[g])
                        if (q == p) slot = "g" + std::to_string(g);
                const Index &i = t.idx[p];
                if (external.count(i.label)) description[i.label] = "=" + i.label;
                else description[i.label] += "#" + std::to_string(n) + slot;
            }
        }

        std::map<std::string, size_t> met; // summed labels, in order of appearance (breaks ties)
        CanonicalProduct form;
        form.sign = 1;
        for (size_t n : order) {
            const TensorRef &t = tensors[n];
            std::vector<std::string> labels;
            for (const Index &i : t.idx) {
                labels.push_back(i.label);
                met.emplace(i.label, met.size());
            }
            auto before = [&](const std::string &x, const std::string &y) {
                const std::string &dx = description.at(x), &dy = description.at(y);
                return dx != dy ? dx < dy : met.at(x) < met.at(y);
            };
            for (const std::vector<size_t> &group : t.antisymmetric)
                for (size_t a = 0; a < group.size(); a++)
                    for (size_t b = 0; b + 1 < group.size() - a; b++)
                        if (before(labels[group[b + 1]], labels[group[b]])) {
                            std::swap(labels[group[b]], labels[group[b + 1]]);
                            form.sign = -form.sign;
                        }
            form.text += kind[n] + "(";
            for (const std::string &label : labels) form.text += description.at(label) + ",";
            form.text += ")";
        }
        if (!found || form.text < best.text) {
            best = form;
            found = true;
        } else if (form.text == best.text && form.sign != best.sign) {
            best.sign = 0;
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return best;
}

// the lhs labels in which the equation is antisymmetric, as groups of two or more
std::vector<std::vector<std::string>> antisymmetric_labels(const Equation &eq) {
    std::set<std::string> external;
    for (const Index &i : eq.lhs.idx) external.insert(i.label);

    // the terms with their permutation operators written out, equal products collected
    struct Product {
        std::vector<TensorRef> tensors; // the first of its kind
        int sign;                       // ... and its sign relative to the canonical form
        double coeff;                   // of the canonical form
    };
    std::map<std::string, Product> sum;
    double largest = 0.0;
    for (const Term &term : eq.terms) {
        std::vector<PermTerm> perms = term.perms;
        if (perms.empty()) perms.push_back({});
        for (const PermTerm &perm : perms) {
            std::vector<TensorRef> tensors = term.tensors;
            for (TensorRef &t : tensors) t.idx = permuted(t.idx, perm);
            CanonicalProduct form = canonical_product(tensors, external);
            if (form.sign == 0) continue;
            auto it = sum.emplace(form.text, Product{tensors, form.sign, 0.0}).first;
            it->second.coeff += form.sign * perm.sign * term.coeff;
            largest = std::max(largest, std::fabs(term.coeff));
        }
    }

    // does swapping x and y change the sign of the sum?
    auto antisymmetric = [&](const std::string &x, const std::string &y) {
        std::map<std::string, double> total; // the sum plus its swapped self
        for (const auto &[text, product] : sum) {
            total[text] += product.coeff;
            std::vector<TensorRef> tensors = product.tensors;
            for (TensorRef &t : tensors) t.idx = permuted(t.idx, {1, {{x, y}}});
            CanonicalProduct form = canonical_product(tensors, external);
            total[form.text] += form.sign * product.sign * product.coeff;
        }
        for (const auto &[text, coeff] : total)
            if (std::fabs(coeff) > 1e-10 * largest) return false;
        return true;
    };

    // if (x y) and (y z) change the sign, so does (x z): each label joins the first group with a
    // label it can be swapped with. trial-vector and boson labels never take part
    std::vector<std::vector<Index>> groups;
    for (const Index &i : eq.lhs.idx) {
        if (i.space == 'L' || i.space == 'b') continue;
        auto home = std::find_if(groups.begin(), groups.end(), [&](const std::vector<Index> &g) {
            return g[0].space == i.space && g[0].block == i.block && antisymmetric(g[0].label, i.label);
        });
        if (home == groups.end()) groups.push_back({i});
        else home->push_back(i);
    }

    std::vector<std::vector<std::string>> labels;
    for (const std::vector<Index> &g : groups) {
        if (g.size() < 2) continue;
        labels.emplace_back();
        for (const Index &i : g) labels.back().push_back(i.label);
    }
    return labels;
}

// the antisymmetrizer over a group of labels: every permutation, with its sign, as label swaps
std::vector<PermTerm> antisymmetrizer(const std::vector<std::string> &labels) {
    std::vector<PermTerm> perms = {{1, {}}};
    // (all permutations of k labels) x (1 - (0 k) - (1 k) - ...) = all permutations of k + 1
    for (size_t k = 1; k < labels.size(); k++) {
        std::vector<PermTerm> more = perms;
        for (size_t j = 0; j < k; j++)
            for (PermTerm p : perms) {
                p.sign = -p.sign;
                p.swaps.push_back({labels[j], labels[k]});
                more.push_back(p);
            }
        perms = std::move(more);
    }
    return perms;
}

// is the operator a sum of permutations within the groups of labels, each with the sign of the
// permutation? then the antisymmetrizer over the groups absorbs it
bool is_absorbed(const std::vector<PermTerm> &perms, const std::vector<std::vector<std::string>> &groups) {
    for (const PermTerm &perm : perms) {
        int sign = 1;
        for (const auto &[x, y] : perm.swaps) {
            bool within = false;
            for (const std::vector<std::string> &g : groups)
                within |= std::find(g.begin(), g.end(), x) != g.end() && std::find(g.begin(), g.end(), y) != g.end();
            if (!within) return false;
            if (x != y) sign = -sign;
        }
        if (sign != perm.sign) return false;
    }
    return true;
}

} // namespace

bool unify_permutations(std::vector<Equation> &eqs) {
    bool changed = false;
    for (Equation &eq : eqs) {
        if (eq.terms.size() < 2) continue;
        eq.antisymmetric = antisymmetric_labels(eq);
        for (const Term &term : eq.terms)
            if (!is_absorbed(term.perms, eq.antisymmetric)) eq.antisymmetric.clear();
        if (eq.antisymmetric.empty()) continue;
        changed = true;

        // the full antisymmetrizer, one group after the other. it stays whole until
        // split_permutations so that all terms carry the same operator
        std::vector<PermTerm> full = {{1, {}}};
        for (const std::vector<std::string> &labels : eq.antisymmetric) {
            std::vector<PermTerm> product;
            for (const PermTerm &a : full)
                for (const PermTerm &b : antisymmetrizer(labels)) {
                    PermTerm ab{a.sign * b.sign, a.swaps};
                    ab.swaps.insert(ab.swaps.end(), b.swaps.begin(), b.swaps.end());
                    product.push_back(ab);
                }
            full = std::move(product);
        }
        for (Term &term : eq.terms) {
            term.coeff *= static_cast<double>(std::max<size_t>(term.perms.size(), 1)) / full.size();
            term.perms = full;
        }
    }
    return changed;
}

std::vector<Equation> split_permutations(std::vector<Equation> eqs, const std::string &key_prefix) {
    std::vector<Equation> split;
    size_t count = 0;
    for (Equation &eq : eqs) {
        if (eq.antisymmetric.empty()) {
            split.push_back(std::move(eq));
            continue;
        }

        // the terms under the antisymmetrizer go through one equation per group of labels, each
        // reading the one before; terms without it (e.g. a hoisted constant) are added at the end
        Equation last;
        last.lhs = eq.lhs;
        std::vector<Term> inside;
        for (Term &term : eq.terms) (term.perms.empty() ? last.terms : inside).push_back(std::move(term));
        for (size_t g = 0; g < eq.antisymmetric.size() && !inside.empty(); g++) {
            for (Term &term : inside) term.perms = antisymmetrizer(eq.antisymmetric[g]);
            if (g + 1 == eq.antisymmetric.size()) {
                last.terms.insert(last.terms.begin(), inside.begin(), inside.end());
                break;
            }
            char number[16];
            std::snprintf(number, sizeof number, "q%04zu", ++count);
            std::string spaces, blocks;
            for (const Index &i : eq.lhs.idx) {
                spaces += i.space;
                if (i.block) blocks += i.block;
            }
            Equation step;
            step.lhs = {"tmps_", key_prefix + number + (blocks.empty() ? "" : "_" + blocks) + "_" + spaces, eq.lhs.idx};
            step.terms = std::move(inside);
            Term read;
            read.tensors = {step.lhs};
            read.comment = "antisymmetrized " + step.lhs.key;
            inside = {read};
            split.push_back(std::move(step));
        }
        split.push_back(std::move(last));
    }
    return split;
}

} // namespace pdaggerq::opt
