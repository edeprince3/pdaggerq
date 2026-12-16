//
// pdaggerq - A code for bringing strings of creation / annihilation operators to normal order.
// Filename: pq_helper.cc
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

#ifndef _python_api2_h_
#define _python_api2_h_

#include <tuple>
#include <utility>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include <cctype>
#include <algorithm>
#include <unordered_map>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pq_helper.h"
#include "pq_utils.h"
#include "pq_bernoulli.h"
#include "pq_string.h"
#include "pq_add_label_ranges.h"
#include "pq_add_spin_labels.h"
#include "pq_cumulant_expansion.h"
#include "pq_swap_operators.h"

// include omp only if defined
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_max_threads() 1
#endif
#include "../pq_graph/include/pq_graph.h"
#include "../pq_opt/pq_opt.h"

namespace py = pybind11;
using namespace pybind11::literals;

namespace pdaggerq {

std::vector<int> empty_list = {};

void export_pq_helper(py::module& m) {
    py::class_<pdaggerq::pq_helper, std::shared_ptr<pdaggerq::pq_helper> >(m, "pq_helper")
        .def(py::init< std::string >())
        .def("set_print_level", &pq_helper::set_print_level)
        .def("set_unitary_cc", &pq_helper::set_unitary_cc)
        .def("set_hamiltonian_normal_ordered", &pq_helper::set_hamiltonian_normal_ordered)
        .def("set_bernoulli_excitation_level", &pq_helper::set_bernoulli_excitation_level)
        .def("set_left_operators", &pq_helper::set_left_operators)
        .def("set_right_operators", &pq_helper::set_right_operators)
        .def("set_left_operators_type", &pq_helper::set_left_operators_type)
        .def("set_right_operators_type", &pq_helper::set_right_operators_type)
        .def("get_right_operators_type", &pq_helper::get_right_operators_type)
        .def("get_left_operators_type", &pq_helper::get_left_operators_type)
        .def("set_find_paired_permutations", &pq_helper::set_find_paired_permutations)
        .def("simplify", &pq_helper::simplify)
        .def("clear", &pq_helper::clear)
        .def("clone", &pq_helper::clone)
        .def("save", &pq_helper::serialize)
        .def("load", &pq_helper::deserialize)
        .def("set_use_rdms",
            [](pq_helper& self, const bool & do_use_rdms, const std::vector<int> & ignore_cumulant) {
                return self.set_use_rdms(do_use_rdms, ignore_cumulant);
            },
            py::arg("do_use_rdms"), py::arg("ignore_cumulant") = empty_list )
        .def("strings", 
            [](pq_helper& self, 
                const std::unordered_map<std::string, std::string> &spin_labels, 
                const std::unordered_map<std::string, std::vector<std::string> > &label_ranges) {

                bool has_spin_labels = spin_labels.find("DUMMY") == spin_labels.end();
                bool has_label_ranges = label_ranges.find("DUMMY") == label_ranges.end();

                if ( has_spin_labels && has_label_ranges ) {
                    printf("\n");
                    printf("    error: cannot simultaneously block by spin and by range\n");
                    printf("\n");
                    exit(1);
                }
                
                if ( has_spin_labels ) {
                
                    // spin blocking 
                    self.block_by_spin(spin_labels);
                    return self.strings();
                
                } else if ( has_label_ranges ) {
                
                    // range labels
                   self.block_by_range(label_ranges);
                   return self.strings();

                   // no blocking
                } else return self.strings();

            },
            py::arg("spin_labels") = std::unordered_map<std::string, std::string>{{"DUMMY",""}},
            py::arg("label_ranges") = std::unordered_map<std::string, std::vector<std::string>>{{"DUMMY",{""}}} )
        .def("block_by_spin",
            [](pq_helper& self, const std::unordered_map<std::string, std::string> &spin_labels) {
                self.block_by_spin(spin_labels);
            },
            py::arg("spin_labels") = std::unordered_map<std::string, std::string>() )
        .def("block_by_range",
            [](pq_helper& self, const std::unordered_map<std::string, std::vector<std::string> > &label_ranges) {
                self.block_by_range(label_ranges);
            },
            py::arg("spin_labels") = std::unordered_map<std::string, std::string>() )
        .def("remove_gep_reference_traces", &pq_helper::remove_gep_reference_traces)
        .def("add_st_operator",
            [](pq_helper& self, double factor,
                                const std::vector<std::string> &targets,
                                const std::vector<std::string> &ops,
                                bool do_operators_commute,
                                int max_order) {
                return self.add_st_operator(factor, targets, ops, do_operators_commute, max_order);
            },
            py::arg("factor"), py::arg("targets"), py::arg("ops"), py::arg("do_operators_commute") = true,
            py::arg("max_order") = 4 )
        .def("get_st_operator_terms", &pq_helper::get_st_operator_terms)
        .def("add_bernoulli_operator", &pq_helper::add_bernoulli_operator)
        .def("add_anticommutator", &pq_helper::add_anticommutator)
        .def("add_commutator", &pq_helper::add_commutator)
        .def("add_double_commutator", &pq_helper::add_double_commutator)
        .def("add_triple_commutator", &pq_helper::add_triple_commutator)
        .def("add_quadruple_commutator", &pq_helper::add_quadruple_commutator)
        .def("add_quintuple_commutator", &pq_helper::add_quintuple_commutator)
        .def("add_hextuple_commutator", &pq_helper::add_hextuple_commutator)
        .def("add_operator_product", &pq_helper::py_add_operator_product);

    py::class_<pdaggerq::pq_operator_terms>(m, "pq_operator_terms")
        .def(py::init<double, std::vector<std::string>>())
        .def("factor", &pq_operator_terms::get_factor)
        .def("operators", &pq_operator_terms::get_operators);

    // add pq graph class for optimizing, visualizing, and generating code from pq_helper
    PQGraph::export_pq_graph(m);
    pdaggerq::opt::PQOpt::export_pq_opt(m);
}

PYBIND11_MODULE(_pdaggerq, m) {
    m.doc() = "Python API of pdaggerq: A code for bringing strings of creation / annihilation operators to normal order.";
    export_pq_helper(m);
}

pq_helper::pq_helper(const std::string &vacuum_type)
{

    if ( vacuum_type.empty() ) {
        vacuum = "TRUE";
    }else if ( vacuum_type == "TRUE" || vacuum_type == "true" ) {
        vacuum = "TRUE";
    }else if ( vacuum_type == "FERMI" || vacuum_type == "fermi" ) {
        vacuum = "FERMI";
    }else {
        printf("\n");
        printf("    error: invalid vacuum type (%s)\n", vacuum_type.c_str());
        printf("\n");
        exit(1);
    }

    use_rdms = false;

    print_level = 0;

    // assume cluster operator is not antihermitian by default
    is_unitary_cc = false;

    // default maximum excitation order for "N" type operators in Bernoulli expansion for UCC
    bernoulli_excitation_level = 2;

    // by default, do not look for paired permutations (until parsers catch up)
    find_paired_permutations = false;

    /// right operators type (EE, IP, EA)
    right_operators_type = "EE";

    /// left operators type (EE, IP, EA)
    left_operators_type = "EE";

    // is_spin_blocked / is_range_blocked are process-global (static on pq_string) but
    // only reset by clear(); a fresh helper must start unblocked so that a prior
    // block_by_spin/block_by_range on a *different* helper cannot leak in and make
    // strings() read the (empty) blocked equations of this one.
    pq_string::is_spin_blocked = false;
    pq_string::is_range_blocked = false;

}

pq_helper::pq_helper(const pq_helper &other) {

    // copy data
    this->vacuum                    = other.vacuum;
    this->print_level               = other.print_level;
    this->use_rdms                  = other.use_rdms;
    this->ignore_cumulant_rdms      = other.ignore_cumulant_rdms;
    this->left_operators            = other.left_operators;
    this->right_operators           = other.right_operators;
    this->right_operators_type      = other.right_operators_type;
    this->left_operators_type       = other.left_operators_type;
    this->find_paired_permutations  = other.find_paired_permutations;

    // deep copy pointers to pq_strings
    ordered.clear();
    ordered.reserve(other.ordered.size());
    for (const std::shared_ptr<pq_string> & pq_str : other.ordered) {
        this->ordered.push_back(std::make_shared<pq_string>(*pq_str));
    }

    ordered_blocked.clear();
    ordered_blocked.reserve(other.ordered_blocked.size());
    for (const std::shared_ptr<pq_string> & pq_str : other.ordered_blocked) {
        this->ordered_blocked.push_back(std::make_shared<pq_string>(*pq_str));
    }
}

pq_helper &pq_helper::operator=(const pq_helper &other) {
    // check for self-assignment
    if (this == &other) {
        return *this;
    }

    // construct deep copy and move to this
    *this = std::move(pq_helper(other));
    return *this;

}


void pq_helper::set_find_paired_permutations(bool do_find_paired_permutations) {
    find_paired_permutations = do_find_paired_permutations;
}

void pq_helper::set_print_level(int level) {
    print_level = level;
}
void pq_helper::set_use_rdms(bool do_use_rdms, std::vector<int> ignore_cumulant = {}) {
    use_rdms = do_use_rdms;
    ignore_cumulant_rdms = ignore_cumulant;
}


void pq_helper::set_right_operators(const std::vector<std::vector<std::string>> &in) {

    right_operators.clear();
    for (const std::vector<std::string> & ops : in) {
        right_operators.push_back(ops);
    }
}

void pq_helper::set_left_operators(const std::vector<std::vector<std::string>> &in) {

    left_operators.clear();
    for (const std::vector<std::string> & ops : in) {
        left_operators.push_back(ops);
    }
}

void pq_helper::set_left_operators_type(const  std::string &type) {
    if ( type == "EE" || type == "IP" || type == "EA" || type == "DIP" || type == "DEA" ) {
        left_operators_type = type;
    }else {
        printf("\n");
        printf("    error: invalid left-hand operator type (%s)\n", type.c_str());
        printf("\n");
        exit(1);
    }
}

void pq_helper::set_right_operators_type(const std::string &type) {
    if ( type == "EE" || type == "IP" || type == "EA" || type == "DIP" || type == "DEA" ) {
        right_operators_type = type;
    }else {
        printf("\n");
        printf("    error: invalid right-hand operator type (%s)\n", type.c_str());
        printf("\n");
        exit(1);
    }
}

// use the normal ordered form of the hamiltonian operator? default false
void pq_helper::set_hamiltonian_normal_ordered(bool is_normal_ordered) {
    is_hamiltonian_normal_ordered = is_normal_ordered;
}

// is the cluster operator antihermitian for ucc? default false
void pq_helper::set_unitary_cc(bool is_unitary) {
    is_unitary_cc = is_unitary;
}

// is the cluster operator antihermitian for ucc? default false
void pq_helper::set_bernoulli_excitation_level(int excitation_level) {
    bernoulli_excitation_level = excitation_level;
}

void pq_helper::add_anticommutator(double factor,
                                   const std::vector<std::string> &op0,
                                   const std::vector<std::string> &op1){

    std::vector<pq_operator_terms> ops;
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op0, op1}) ));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op1, op0}) ));
    process_operator_products(ops);
}

void pq_helper::add_commutator(double factor,
                               const std::vector<std::string> &op0,
                               const std::vector<std::string> &op1){

    std::vector<pq_operator_terms> ops = get_commutator_terms(factor, op0, op1);
    process_operator_products(ops);
}

std::vector<pq_operator_terms> pq_helper::get_commutator_terms(double factor,
                                                               const std::vector<std::string> &op0,
                                                               const std::vector<std::string> &op1){

    std::vector<pq_operator_terms> ops;

    ops.push_back(pq_operator_terms( factor, concatinate_operators({op0, op1})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op1, op0})));

    return ops;  
}

void pq_helper::add_double_commutator(double factor,
                                      const std::vector<std::string> &op0,
                                      const std::vector<std::string> &op1,
                                      const std::vector<std::string> &op2){

    std::vector<pq_operator_terms> ops = get_double_commutator_terms(factor, op0, op1, op2);
    process_operator_products(ops);
}

std::vector<pq_operator_terms> pq_helper::get_double_commutator_terms(double factor,
                                                                      const std::vector<std::string> &op0,
                                                                      const std::vector<std::string> &op1,
                                                                      const std::vector<std::string> &op2){

    std::vector<pq_operator_terms> ops;

    ops.push_back(pq_operator_terms( factor, concatinate_operators({op0, op1, op2})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op1, op0, op2})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op2, op0, op1})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op2, op1, op0})));

    return ops;  
}

void pq_helper::add_triple_commutator(double factor,
                                        const std::vector<std::string> &op0,
                                        const std::vector<std::string> &op1,
                                        const std::vector<std::string> &op2,
                                        const std::vector<std::string> &op3){

    std::vector<pq_operator_terms> ops = get_triple_commutator_terms(factor, op0, op1, op2, op3);
    process_operator_products(ops);
}

std::vector<pq_operator_terms> pq_helper::get_triple_commutator_terms(double factor,
                                                                      const std::vector<std::string> &op0,
                                                                      const std::vector<std::string> &op1,
                                                                      const std::vector<std::string> &op2,
                                                                      const std::vector<std::string> &op3){

    std::vector<pq_operator_terms> ops;

    ops.push_back(pq_operator_terms( factor, concatinate_operators({op0, op1, op2, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op1, op0, op2, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op2, op0, op1, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op2, op1, op0, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op0, op1, op2})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op1, op0, op2})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op2, op0, op1})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op2, op1, op0})));

    return ops;  
}

void pq_helper::add_quadruple_commutator(double factor,
                                         const std::vector<std::string> &op0,
                                         const std::vector<std::string> &op1,
                                         const std::vector<std::string> &op2,
                                         const std::vector<std::string> &op3,
                                         const std::vector<std::string> &op4){

    std::vector<pq_operator_terms> ops = get_quadruple_commutator_terms(factor, op0, op1, op2, op3, op4);
    process_operator_products(ops);
}

std::vector<pq_operator_terms> pq_helper::get_quadruple_commutator_terms(double factor,
                                                                         const std::vector<std::string> &op0,
                                                                         const std::vector<std::string> &op1,
                                                                         const std::vector<std::string> &op2,
                                                                         const std::vector<std::string> &op3,
                                                                         const std::vector<std::string> &op4){

    std::vector<pq_operator_terms> ops;

    ops.push_back(pq_operator_terms( factor, concatinate_operators({op0, op1, op2, op3, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op1, op0, op2, op3, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op2, op0, op1, op3, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op2, op1, op0, op3, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op0, op1, op2, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op1, op0, op2, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op2, op0, op1, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op2, op1, op0, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op0, op1, op2, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op1, op0, op2, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op2, op0, op1, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op2, op1, op0, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op3, op0, op1, op2})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op3, op1, op0, op2})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op3, op2, op0, op1})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op3, op2, op1, op0})));

    return ops;  
}

std::vector<pq_operator_terms> pq_helper::get_quintuple_commutator_terms(double factor,
                                                                         const std::vector<std::string> &op0,
                                                                         const std::vector<std::string> &op1,
                                                                         const std::vector<std::string> &op2,
                                                                         const std::vector<std::string> &op3,
                                                                         const std::vector<std::string> &op4,
                                                                         const std::vector<std::string> &op5){

    std::vector<pq_operator_terms> ops;

    ops.push_back(pq_operator_terms( factor, concatinate_operators({op0, op1, op2, op3, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op1, op0, op2, op3, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op2, op0, op1, op3, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op2, op1, op0, op3, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op0, op1, op2, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op1, op0, op2, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op2, op0, op1, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op2, op1, op0, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op0, op1, op2, op3, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op1, op0, op2, op3, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op2, op0, op1, op3, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op2, op1, op0, op3, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op3, op0, op1, op2, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op3, op1, op0, op2, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op3, op2, op0, op1, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op3, op2, op1, op0, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op0, op1, op2, op3, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op1, op0, op2, op3, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op2, op0, op1, op3, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op2, op1, op0, op3, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op3, op0, op1, op2, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op3, op1, op0, op2, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op3, op2, op0, op1, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op3, op2, op1, op0, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op0, op1, op2, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op1, op0, op2, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op2, op0, op1, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op2, op1, op0, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op3, op0, op1, op2})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op3, op1, op0, op2})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op3, op2, op0, op1})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op3, op2, op1, op0})));

    return ops;  
}

void pq_helper::add_quintuple_commutator(double factor,
                                         const std::vector<std::string> &op0,
                                         const std::vector<std::string> &op1,
                                         const std::vector<std::string> &op2,
                                         const std::vector<std::string> &op3,
                                         const std::vector<std::string> &op4,
                                         const std::vector<std::string> &op5){

    std::vector<pq_operator_terms> ops = get_quintuple_commutator_terms(factor, op0, op1, op2, op3, op4, op5);
    process_operator_products(ops);
}

std::vector<pq_operator_terms> pq_helper::get_hextuple_commutator_terms(double factor,
                                                                        const std::vector<std::string> &op0,
                                                                        const std::vector<std::string> &op1,
                                                                        const std::vector<std::string> &op2,
                                                                        const std::vector<std::string> &op3,
                                                                        const std::vector<std::string> &op4,
                                                                        const std::vector<std::string> &op5,
                                                                        const std::vector<std::string> &op6){

    std::vector<pq_operator_terms> ops;

    ops.push_back(pq_operator_terms( factor, concatinate_operators({op0, op1, op2, op3, op4, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op1, op0, op2, op3, op4, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op2, op0, op1, op3, op4, op5, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op2, op1, op0, op3, op4, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op0, op1, op2, op4, op5, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op1, op0, op2, op4, op5, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op3, op2, op0, op1, op4, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op3, op2, op1, op0, op4, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op0, op1, op2, op3, op5, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op1, op0, op2, op3, op5, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op2, op0, op1, op3, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op2, op1, op0, op3, op5, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op3, op0, op1, op2, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op3, op1, op0, op2, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op4, op3, op2, op0, op1, op5, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op4, op3, op2, op1, op0, op5, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op0, op1, op2, op3, op4, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op1, op0, op2, op3, op4, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op2, op0, op1, op3, op4, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op2, op1, op0, op3, op4, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op3, op0, op1, op2, op4, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op3, op1, op0, op2, op4, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op3, op2, op0, op1, op4, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op3, op2, op1, op0, op4, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op0, op1, op2, op3, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op1, op0, op2, op3, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op2, op0, op1, op3, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op2, op1, op0, op3, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op3, op0, op1, op2, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op3, op1, op0, op2, op6})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op5, op4, op3, op2, op0, op1, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op5, op4, op3, op2, op1, op0, op6})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op0, op1, op2, op3, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op1, op0, op2, op3, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op2, op0, op1, op3, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op2, op1, op0, op3, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op3, op0, op1, op2, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op3, op1, op0, op2, op4, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op3, op2, op0, op1, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op3, op2, op1, op0, op4, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op4, op0, op1, op2, op3, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op4, op1, op0, op2, op3, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op4, op2, op0, op1, op3, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op4, op2, op1, op0, op3, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op4, op3, op0, op1, op2, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op4, op3, op1, op0, op2, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op4, op3, op2, op0, op1, op5})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op4, op3, op2, op1, op0, op5})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op0, op1, op2, op3, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op1, op0, op2, op3, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op2, op0, op1, op3, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op2, op1, op0, op3, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op3, op0, op1, op2, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op3, op1, op0, op2, op4})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op3, op2, op0, op1, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op3, op2, op1, op0, op4})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op4, op0, op1, op2, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op4, op1, op0, op2, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op4, op2, op0, op1, op3})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op4, op2, op1, op0, op3})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op4, op3, op0, op1, op2})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op4, op3, op1, op0, op2})));
    ops.push_back(pq_operator_terms(-factor, concatinate_operators({op6, op5, op4, op3, op2, op0, op1})));
    ops.push_back(pq_operator_terms( factor, concatinate_operators({op6, op5, op4, op3, op2, op1, op0})));

    return ops;  
}

void pq_helper::add_hextuple_commutator(double factor,
                                        const std::vector<std::string> &op0,
                                        const std::vector<std::string> &op1,
                                        const std::vector<std::string> &op2,
                                        const std::vector<std::string> &op3,
                                        const std::vector<std::string> &op4,
                                        const std::vector<std::string> &op5,
                                        const std::vector<std::string> &op6){

    std::vector<pq_operator_terms> ops = get_hextuple_commutator_terms(factor, op0, op1, op2, op3, op4, op5, op6);
    process_operator_products(ops);
}


// check if there are fluctuation potential operators that needs to be split into multiple terms
std::pair<bool,std::vector<pq_operator_terms>> pq_helper::process_fluctuation_potential(std::vector<pq_operator_terms> ops_in){

    std::vector<pq_operator_terms> ops_out;

    bool done_processing = true;

    for (auto op: ops_in) {
        double factor = op.factor;
        std::vector<std::string> in = op.operators;

        // 'v' cannot appear in left operators ... exit with error
        for (std::vector<std::string> & left_operator : left_operators) {
            for (const std::string & op : left_operator) {
                if (op.substr(0, 1) == "v" || op.substr(0, 1) == "V" || op.substr(0, 2) == "v{" || op.substr(0, 2) == "V{") {

                    printf("\n");
                    printf("    error: the fluctuation potential cannot appear in operators defining the bra state\n");
                    printf("\n");
                    exit(1);
                }
            }
        }
        
        // 'v' cannot appear in right operators ... exit with error
        for (std::vector<std::string> & right_operator : right_operators) {
            for (const std::string & op : right_operator) {
                if (op.substr(0, 1) == "v" || op.substr(0, 1) == "V" || op.substr(0, 2) == "v{" || op.substr(0, 2) == "V{") {

                    printf("\n");
                    printf("    error: the fluctuation potential cannot appear in operators defining the ket state\n");
                    printf("\n");
                    exit(1);
                }
            }
        }

        int count = 0;
        bool found_v = false; // fluctuation potential
        bool found_vn = false; // normal-ordered fluctuation potential
        bool found_vp = false; // nuclear (proton-proton) fluctuation potential
        std::vector<std::string> tmp_in;
        for (const std::string & op : in) {
            if (op.substr(0, 2) == "vp" || op.substr(0, 2) == "Vp") {
                // nuclear-nuclear fluctuation potential (checked before the generic v)
                found_vp = true;
                break;
            }else if (op.substr(0, 1) == "v" || op.substr(0, 1) == "V" || op.substr(0, 2) == "v{" || op.substr(0, 2) == "V{") {
                if (op.substr(1, 1) == "n" || op.substr(1, 1) == "N") {
                    found_vn = true;
                    break;
                }
                found_v = true;
                break;
            }else {
                tmp_in.push_back(op);
                count++;
            }
        }
        if ( found_v || found_vn || found_vp ) {
            done_processing = false;

            // get bernoulli operator portions
            std::string op_portions = get_operator_portions_as_string(in[count]);

            if ( found_v || found_vp ) {
                // split into a one-body fold (j1/jp1) and the two-body part (j2/jp2);
                // the nuclear potential uses the nuclear-labelled "jp" variants.
                std::string jname = found_vp ? "jp" : "j";
                // term 1 (j1 / jp1)
                std::string v_type = jname + "1";
                if ( op_portions.length() > 0 ) {
                    v_type += "{" + op_portions + "}";
                }
                tmp_in.emplace_back(v_type);
                for (int i = count+1; i < (int)in.size(); i++) {
                    tmp_in.push_back(in[i]);
                }
                in.clear();
                for (const auto & op : tmp_in) {
                    in.push_back(op);
                }
                ops_out.push_back(pq_operator_terms(factor, in));

                // term 2 (j2 / jp2)
                in.clear();
                for (int i = 0; i < count; i++) {
                    in.push_back(tmp_in[i]);
                }
                std::string v_type2 = jname + "2";
                if ( op_portions.length() > 0 ) {
                    v_type2 += "{" + op_portions + "}";
                }
                in.emplace_back(v_type2);
                for (int i = count + 1; i < (int)tmp_in.size(); i++) {
                    in.push_back(tmp_in[i]);
                }
                ops_out.push_back(pq_operator_terms(factor, in));
            }else {

                for (int label = 0; label < 16; label++) {
                    std::vector<std::string> my_in;
                    for (int i = 0; i < count; i++) {
                        my_in.push_back(in[i]);
                    }
                    // only term 2 (16 times...)
                    std::string v_type = "jn" + std::to_string(label);
                    if ( op_portions.length() > 0 ) { 
                        v_type += "{" + op_portions + "}";
                    }
                    my_in.push_back(v_type);
                    for (int i = count+1; i < (int)in.size(); i++) {
                        my_in.push_back(in[i]);
                    }
                    in.clear();
                    for (const auto & op : my_in) {
                        in.push_back(op);
                    }
                    ops_out.push_back(pq_operator_terms(factor, in));
                }
            }
        }else {
            ops_out.push_back(op);
        }
    }

    return std::make_pair(done_processing, ops_out);
}

// check if there are normal-ordered fock operators that needs to be split into multiple terms
std::pair<bool,std::vector<pq_operator_terms>> pq_helper::process_fock_operator(std::vector<pq_operator_terms> ops_in){
    std::vector<pq_operator_terms> ops_out;

    bool done_processing = true;

    for (auto op: ops_in) {
        double factor = op.factor;
        std::vector<std::string> in = op.operators;

        // 'f' cannot appear in left operators ... exit with error
        for (std::vector<std::string> & left_operator : left_operators) {
            for (const std::string & op : left_operator) {
                if (op.substr(0, 1) == "f" || op.substr(0, 1) == "F") {
                    if (op.substr(1, 1) == "n" || op.substr(1, 1) == "N") {

                        printf("\n");
                        printf("    error: the normal-ordered fock operator cannot appear in operators defining the bra state\n");
                        printf("\n");
                        exit(1);
                    }
                }
            }
        }
        
        // 'f' cannot appear in right operators ... exit with error
        for (std::vector<std::string> & right_operator : right_operators) {
            for (const std::string & op : right_operator) {
                if (op.substr(0, 1) == "f" || op.substr(0, 1) == "F") {
                    if (op.substr(1, 1) == "n" || op.substr(1, 1) == "N") {

                        printf("\n");
                        printf("    error: the normal-ordered fock operator cannot appear in operators defining the ket state\n");
                        printf("\n");
                        exit(1);
                    }
                }
            }
        }

        int count = 0;
        bool found_fn = false; // normal-ordered fn potential
        std::vector<std::string> tmp_in;
        for (const std::string & op : in) {
            if (op.substr(0, 1) == "f" || op.substr(0, 1) == "F") {
                if (op.substr(1, 1) == "n" || op.substr(1, 1) == "N") {
                    found_fn = true;
                    break;
                }else {
                    tmp_in.push_back(op);
                    count++;
                }
            }else {
                tmp_in.push_back(op);
                count++;
            }
        }
        if ( found_fn ) {

            done_processing = false;

            // add each block of F separately, Fvv, Fvo, Fov, Foo
            for (int label = 0; label < 4; label++) {
                std::vector<std::string> my_in;
                for (int i = 0; i < count; i++) {
                    my_in.push_back(in[i]);
                }
                // 4 blocks
                my_in.push_back('f' + std::to_string(label));
                for (int i = count+1; i < (int)in.size(); i++) {
                    my_in.push_back(in[i]);
                }
                in.clear();
                for (const auto & op : my_in) {
                    in.push_back(op);
                }
                ops_out.push_back(pq_operator_terms(factor, in));
            }
        }else {
            ops_out.push_back(op);
        }
    }
    return std::make_pair(done_processing, ops_out);
}

// check for t and add de-excitation operators if doing unitary cc
std::pair<bool,std::vector<pq_operator_terms>> pq_helper::process_cluster_amplitudes(std::vector<pq_operator_terms> ops_in){

    std::vector<pq_operator_terms> ops_out;

    bool done_processing = true;

    for (auto op: ops_in) {
        double factor = op.factor;
        std::vector<std::string> in = op.operators;

        // first, if unitary cc, t can't show up in right or left operator lists (yet)
        if ( is_unitary_cc ) {
            for (size_t i = 0; i < left_operators.size(); i++) {
                for (size_t j = 0; j < left_operators[i].size(); j++) {
                    if ( left_operators[i][j].substr(0,1) == "t" || left_operators[i][j].substr(0,1) == "T" ||
                         left_operators[i][j].substr(0,2) == "t{" || left_operators[i][j].substr(0,2) == "T{" ){

                        printf("\n");
                        printf("    error: unitary cluster operators cannot appear in the bra state\n");
                        printf("\n");
                        exit(1);

                    }
                }
            }
            for (size_t i = 0; i < right_operators.size(); i++) {
                for (size_t j = 0; j < right_operators[i].size(); j++) {
                    if ( right_operators[i][j].substr(0,1) == "t" || right_operators[i][j].substr(0,1) == "T" ||
                         right_operators[i][j].substr(0,2) == "t{" || right_operators[i][j].substr(0,2) == "T{" ){

                        printf("\n");
                        printf("    error: unitary cluster operators cannot appear in the ket state\n");
                        printf("\n");
                        exit(1);

                    }
                }
            }
        }

        // now either rename cluster operators or split them into two, depending on whether we're unitary or not
        int count = 0;
        bool found_t = false;
        for (size_t i = 0; i < in.size(); i++) {
            if ( in[i].substr(0,1) == "t" || in[i].substr(0,1) == "T" ) {
                // electron cluster amplitudes ("t<n>") are split into excitation
                // ("te") / de-excitation ("td") forms here. nuclear ("tp"), boson
                // ("tb"), and mixed ("tep", "teb") amplitudes are constructed
                // directly and pass through unsplit.
                if ( in[i].substr(0,2) != "te" && in[i].substr(0,2) != "td" &&
                     in[i].substr(0,2) != "tp" && in[i].substr(0,2) != "tb" ) {
                    found_t = true;
                    break;
                }else {
                    count++;
                }
            }else {
                count++;
            }
        }

        if ( found_t ) {
            done_processing = false;

            // term 1 (excitation)

            in[count].insert(1, "e", 1);
            ops_out.push_back(pq_operator_terms(factor, in));

            // term 2 (de-excitation)
            if ( is_unitary_cc ) {

                in[count][1] = 'd';
                ops_out.push_back(pq_operator_terms(-factor, in));
            }
        }else {
            ops_out.push_back(op);
        }
    }

    return std::make_pair(done_processing, ops_out);
}

namespace {

/// excitation bookkeeping for one operator name, used by screen_operator_products
struct op_class {

    /// recognized by the classifier? if not, no screening is attempted
    bool known = false;

    /// a cluster amplitude, i.e. a pure excitation with no contractable slots
    bool is_amplitude = false;

    /// range of the excitation level this operator can carry, per species
    int e_min = 0, e_max = 0;
    int p_min = 0, p_max = 0;

    /// number of quasi-annihilator slots -- a^(occupied) or a(virtual) -- that a
    /// cluster amplitude can contract with, per species
    int e_legs = 0, p_legs = 0;
};

/// the trailing integer of an operator name, e.g. rank_suffix("t2", 1) -> 2.
/// returns -1 if what follows @p from is not a bare positive integer.
int rank_suffix(const std::string &op, size_t from) {
    if ( from >= op.size() ) return -1;
    int rank = 0;
    for (size_t i = from; i < op.size(); i++) {
        if ( op[i] < '0' || op[i] > '9' ) return -1;
        rank = 10 * rank + (op[i] - '0');
    }
    return rank > 0 ? rank : -1;
}

/// classify an explicit e<n>(l1,...,l2n) operator: the first n labels are
/// creators, the last n annihilators. every label must be classifiable as
/// occupied or virtual (a general label leaves the level undetermined).
op_class classify_e_operator(const std::string &op) {

    op_class c;

    size_t lparen = op.find('(');
    if ( lparen == std::string::npos || op.back() != ')' ) return c;

    int rank = rank_suffix(op.substr(1, lparen - 1), 0);
    if ( rank < 1 ) return c;

    // split the label list
    std::vector<std::string> labels;
    std::string label;
    for (size_t i = lparen + 1; i < op.size() - 1; i++) {
        if ( op[i] == ',' ) {
            labels.push_back(label);
            label.clear();
        }else {
            label += op[i];
        }
    }
    labels.push_back(label);

    if ( (int)labels.size() != 2 * rank ) return c;

    // a^+ p ... a q ...: particles = #(virtual creators) - #(virtual annihilators),
    // holes = #(occupied annihilators) - #(occupied creators). the excitation level
    // is half their sum; the contractable slots are the occupied creators and the
    // virtual annihilators.
    int particles[2] = {0, 0}, holes[2] = {0, 0}, legs[2] = {0, 0};
    for (size_t i = 0; i < labels.size(); i++) {
        const std::string &idx = labels[i];
        int sp = is_nuclear(idx) ? 1 : 0;
        bool creator = (int)i < rank;
        if ( is_vir(idx) ) {
            particles[sp] += creator ? 1 : -1;
            if ( !creator ) legs[sp]++;
        }else if ( is_occ(idx) ) {
            holes[sp] += creator ? -1 : 1;
            if ( creator ) legs[sp]++;
        }else return c; // general label: level undetermined
    }

    if ( (particles[0] + holes[0]) % 2 != 0 ) return c;
    if ( (particles[1] + holes[1]) % 2 != 0 ) return c;

    c.known = true;
    c.e_min = c.e_max = (particles[0] + holes[0]) / 2;
    c.p_min = c.p_max = (particles[1] + holes[1]) / 2;
    c.e_legs = legs[0];
    c.p_legs = legs[1];

    return c;
}

/// classify an amplitude name of the form <lead>[p<M> | ep<N><M> | <N>], e.g.
/// "t2" (2 electrons), "tp1" (1 nucleus), "tep21" (2 electrons + 1 nucleus).
/// @p sign is +1 for excitations (t) and -1 for de-excitations (l).
op_class classify_amplitude(const std::string &op, int sign) {

    op_class c;

    int e_rank = 0, p_rank = 0;
    if ( op.compare(1, 2, "ep") == 0 ) {
        // tep<N><M> / lep<N><M>: single-digit electron and nuclear ranks
        if ( op.size() != 5 ) return c;
        if ( op[3] < '1' || op[3] > '9' || op[4] < '1' || op[4] > '9' ) return c;
        e_rank = op[3] - '0';
        p_rank = op[4] - '0';
    }else if ( op.compare(1, 1, "p") == 0 ) {
        p_rank = rank_suffix(op, 2);
        if ( p_rank < 1 ) return c;
    }else {
        e_rank = rank_suffix(op, 1);
        if ( e_rank < 1 ) return c;
    }

    c.known = true;
    c.is_amplitude = sign > 0;
    c.e_min = c.e_max = sign * e_rank;
    c.p_min = c.p_max = sign * p_rank;
    if ( sign < 0 ) {
        // a de-excitation operator is all quasi-annihilators
        c.e_legs = 2 * e_rank;
        c.p_legs = 2 * p_rank;
    }

    return c;
}

/// classify an operator name for the pre-normal-ordering screen. anything not
/// listed here is reported unknown, which disables the screen.
op_class classify_operator(const std::string &op) {

    op_class c;

    // one- and two-body operators carry an undetermined excitation level: a
    // k-body operator ranges over [-k, k] and offers 2k contractable slots.
    auto body = [&c](int e_body, int p_body) {
        c.known = true;
        c.e_min = -e_body; c.e_max = e_body; c.e_legs = 2 * e_body;
        c.p_min = -p_body; c.p_max = p_body; c.p_legs = 2 * p_body;
    };

    if ( op.empty() || op == "1" ) {
        c.known = true;
    }else if ( op == "h" || op == "f" || op == "j1" ) {
        body(1, 0);                     // one-body, electronic
    }else if ( op == "g" || op == "v" || op == "j2" ) {
        body(2, 0);                     // two-body, electronic
    }else if ( op == "fp" || op == "jp1" ) {
        body(0, 1);                     // one-body, nuclear
    }else if ( op == "vp" || op == "jp2" ) {
        body(0, 2);                     // two-body, nuclear
    }else if ( op == "gep" ) {
        body(1, 1);                     // one electron and one nucleus
    }else if ( op == "d+" || op == "d-" ) {
        body(1, 0);                     // dipole (one-body) times a boson operator
    }else if ( op == "w0" || op == "b+" || op == "b-" ) {
        c.known = true;                 // purely bosonic
    }else if ( op[0] == 't' ) {
        c = classify_amplitude(op, +1);
    }else if ( op[0] == 'l' ) {
        c = classify_amplitude(op, -1);
    }else if ( op[0] == 'e' ) {
        c = classify_e_operator(op);
    }
    // everything else (user-defined 'o', EOM 'r'/'x'/'y', bare creators 'a',
    // normal-ordered blocks 'fn'/'vn', bernoulli portions '{...}', ...) is left
    // unknown on purpose.

    return c;
}

} // anonymous namespace

void pq_helper::screen_operator_products(std::vector<pq_operator_terms> &ops, bool connected) {

    // the screen presumes that only fully contracted strings survive, which is
    // what cleanup() enforces for standard coupled cluster at the fermi vacuum.
    if ( vacuum != "FERMI" || use_rdms || is_unitary_cc ) return;

    // accumulated excitation level of the bra and the ket. a term needs only one
    // pair of them to balance, so the widest range over all of them is what a
    // product has to fit into.
    int outer_e_min = 0, outer_e_max = 0, outer_p_min = 0, outer_p_max = 0;
    for (const std::vector<std::vector<std::string>> *side : {&left_operators, &right_operators}) {
        if ( side->empty() ) continue;
        int side_e_min = 0, side_e_max = 0, side_p_min = 0, side_p_max = 0;
        bool side_first = true;
        for (const std::vector<std::string> &alternative : *side) {
            int e_min = 0, e_max = 0, p_min = 0, p_max = 0;
            for (const std::string &op : alternative) {
                op_class c = classify_operator(op);
                if ( !c.known ) return;
                e_min += c.e_min; e_max += c.e_max;
                p_min += c.p_min; p_max += c.p_max;
            }
            if ( side_first ) {
                side_e_min = e_min; side_e_max = e_max;
                side_p_min = p_min; side_p_max = p_max;
                side_first = false;
            }else {
                side_e_min = std::min(side_e_min, e_min); side_e_max = std::max(side_e_max, e_max);
                side_p_min = std::min(side_p_min, p_min); side_p_max = std::max(side_p_max, p_max);
            }
        }
        outer_e_min += side_e_min; outer_e_max += side_e_max;
        outer_p_min += side_p_min; outer_p_max += side_p_max;
    }

    std::vector<pq_operator_terms> kept;
    kept.reserve(ops.size());

    for (const pq_operator_terms &term : ops) {

        int e_min = outer_e_min, e_max = outer_e_max;
        int p_min = outer_p_min, p_max = outer_p_max;

        // contractable slots offered by the target block, and the cluster
        // amplitudes that have to fit into them
        int e_legs = 0, p_legs = 0;
        int e_only = 0, p_only = 0, either = 0;

        bool screenable = true;
        for (const std::string &op : term.operators) {
            op_class c = classify_operator(op);
            if ( !c.known ) { screenable = false; break; }
            e_min += c.e_min; e_max += c.e_max;
            p_min += c.p_min; p_max += c.p_max;
            if ( c.is_amplitude ) {
                if ( c.e_max > 0 && c.p_max > 0 )  either++;
                else if ( c.e_max > 0 )            e_only++;
                else if ( c.p_max > 0 )            p_only++;
            }else {
                e_legs += c.e_legs;
                p_legs += c.p_legs;
            }
        }
        if ( !screenable ) return;

        // 1. excitation balance
        if ( e_min > 0 || e_max < 0 || p_min > 0 || p_max < 0 ) continue;

        // 2. connectivity: every amplitude of a nested commutator has to contract
        //    with the target block, and amplitudes never contract with each other
        if ( connected && ( e_only > e_legs || p_only > p_legs ||
                            e_only + p_only + either > e_legs + p_legs ) ) continue;

        kept.push_back(term);
    }

    ops = std::move(kept);
}

/// operator counts behind can_contribute(), cached per operator name.
struct count_screen_cache {

    /// per species (electron, nuclear): the surplus of quasi-annihilators over
    /// quasi-creators among occupied and among virtual operators with fixed
    /// labels; the creators and annihilators that still carry a general label
    /// (each can become occupied or virtual); the surplus of boson annihilators
    /// over boson creators; and the total number of operators. every entry is a
    /// sum over operators, so the counts of a product are the sum of the counts
    /// of its factors.
    struct counts {
        int d_occ[2] = {0, 0};
        int d_vir[2] = {0, 0};
        int general_creators[2] = {0, 0};
        int general_annihilators[2] = {0, 0};
        int bosons = 0;
        int operators = 0;

        counts &operator+=(const counts &other) {
            for (int sp = 0; sp < 2; sp++) {
                d_occ[sp] += other.d_occ[sp];
                d_vir[sp] += other.d_vir[sp];
                general_creators[sp] += other.general_creators[sp];
                general_annihilators[sp] += other.general_annihilators[sp];
            }
            bosons += other.bosons;
            operators += other.operators;
            return *this;
        }
    };

    /// one factor of an operator product, parsed but with general labels unexpanded
    std::unordered_map<std::string, counts> factor;

    /// each fully expanded string of a bra or ket operator
    std::unordered_map<std::string, std::vector<counts>> side;
};

void pq_helper::process_operator_products(std::vector<pq_operator_terms> ops) {

    // discard products that cannot contribute before paying to normal order them.
    // the operator names are still the ones the caller supplied here, which is
    // what the classifier understands (and what makes the screen cheapest).
    // connectivity is not assumed: this entry point also serves bare operator
    // products, for which disconnected terms are perfectly legitimate.
    screen_operator_products(ops, false);

    std::vector<pq_operator_terms> new_ops;

    // check for fluctuation potential because it should be split as
    // 'v' = 'j1' + 'j2'
    bool done_processing = false;
    do {
        std::tie(done_processing, new_ops) = process_fluctuation_potential(ops);
        ops = new_ops;
    }while(!done_processing);

    // check for normal-ordered fock operator because it should be split
    done_processing = false;
    do {
        std::tie(done_processing, new_ops) = process_fock_operator(ops);
        ops = new_ops;
    }while(!done_processing);

    // check for cluster amplitudes because they should be renamed/split as
    // 't1' = 't1e' or 't1' = 't1e' - 't1d', etc.
    done_processing = false;
    do {
        std::tie(done_processing, new_ops) = process_cluster_amplitudes(ops);
        ops = new_ops;
    }while(!done_processing);

    // While generating terms, periodically fold the running list down with the
    // confluent (combine-only) part of simplify(). The brute-force normal
    // ordering of high-rank similarity transforms (e.g. the two-electron
    // operator with quadruple excitations) produces tens of millions of fully
    // contracted raw terms that only collapse to a small set after cancellation;
    // accumulating them all before simplify() exhausts memory (std::bad_alloc).
    // Consolidating incrementally bounds peak memory to roughly one operator
    // product's contribution plus the (small) combined result, without changing
    // the final equations -- permutation-operator detection is left for the
    // final simplify() so the output is identical to consolidating once at the
    // end. This is only safe/meaningful for standard fermi-vacuum CC.
    const bool can_consolidate = ( vacuum == "FERMI" && !use_rdms && !is_unitary_cc );
    size_t consolidate_threshold = 100000;
    if ( const char * env = getenv("PQ_CONSOLIDATE_THRESHOLD") ) {
        consolidate_threshold = strtoull(env, nullptr, 10);
    }

    // Normal ordering one operator product is independent of every other, so a
    // batch of products is expanded concurrently. Building the sandwiched strings
    // stays serial: that is where the operator names are parsed, and it writes
    // pq_string's process-global registry of amplitude types. It is also cheap --
    // essentially all of the time goes into the expansion that follows it.
    //
    // What happens to the results is exactly what the serial version did: each
    // product's strings are appended to `ordered` in product order and the
    // consolidation threshold is tested after each one. That keeps the equations
    // -- and the code generated from them -- byte for byte independent of the
    // batch size and of the number of threads, which matters because consumers
    // freeze the generated code and because the incremental consolidation is
    // order sensitive (it merges terms that only cancel once both are present).
    //
    // The batch size adapts to how prolific the products turn out to be, so that
    // the strings held in flight stay within the same budget that bounds
    // `ordered` itself: a single similarity transform of the two-electron
    // operator with high-rank amplitudes can produce millions of raw strings, and
    // expanding a fixed number of those at once would exhaust memory.
    ensure_bra_and_ket();

    const size_t max_batch = 64 * (size_t)std::max(1, omp_get_max_threads());
    size_t batch_size = max_batch;

    // one entry per product, each holding one list of strings per (bra, ket) pair
    std::vector<std::vector<std::vector<std::shared_ptr<pq_string> > > > jobs;
    std::vector<std::vector<std::shared_ptr<pq_string> > > batch;

    // operator counts for the pre-build screen, shared by every product in this call
    count_screen_cache screen_cache;

    for (size_t first = 0; first < ops.size(); first += jobs.size()) {

        const size_t last = std::min(first + batch_size, ops.size());

        jobs.clear();
        jobs.resize(last - first);
        for (size_t i = first; i < last; i++) {
            build_operator_product(ops[i].factor, ops[i].operators, jobs[i - first], &screen_cache);
        }

        // flatten to one expansion per (product, bra/ket pair) so that the work is
        // handed out in the smallest independent pieces there are
        std::vector<std::pair<size_t, size_t> > work;
        for (size_t i = 0; i < jobs.size(); i++) {
            for (size_t j = 0; j < jobs[i].size(); j++) {
                work.emplace_back(i, j);
            }
        }

        batch.clear();
        batch.resize(work.size());

        #pragma omp parallel for schedule(dynamic) default(none) shared(jobs, work, batch)
        for (size_t w = 0; w < work.size(); w++) {
            normal_order_strings(jobs[work[w].first][work[w].second], batch[w]);
        }

        size_t produced = 0;
        size_t w = 0;
        for (size_t i = 0; i < jobs.size(); i++) {
            for (size_t j = 0; j < jobs[i].size(); j++, w++) {
                produced += batch[w].size();
                ordered.insert(ordered.end(), batch[w].begin(), batch[w].end());
            }
            if ( can_consolidate && ordered.size() > consolidate_threshold ) {
                consolidate_running_terms();
            }
        }

        // aim the next batch at the same number of in-flight strings
        batch_size = std::max<size_t>(1, std::min(max_batch,
            produced > consolidate_threshold ? jobs.size() * consolidate_threshold / produced
                                             : max_batch));
    }
}

void pq_helper::consolidate_running_terms() {

    //return;

    // keep only fully contracted, non-skipped strings (mirrors the FERMI prune
    // in cleanup(); terms that are not fully contracted never survive simplify()).
    std::vector<std::shared_ptr<pq_string> > pruned;
    pruned.reserve(ordered.size());
    for (std::shared_ptr<pq_string> & pq_str : ordered) {
        if ( pq_str->skip ) continue;
        if ( !pq_str->symbol.empty() ) continue;
        if ( !pq_str->is_boson_dagger.empty() ) continue;
        pruned.push_back(pq_str);
    }
    ordered = pruned;

    // apply delta functions and canonicalize labels so that equivalent terms
    // acquire matching signatures (mirrors the per-string portion of simplify()).
    for (std::shared_ptr<pq_string> & pq_str : ordered) {
        gobble_deltas(pq_str);
        reclassify_integrals(pq_str);
        canonicalize_labels(pq_str);
    }

    for (std::shared_ptr<pq_string> & pq_str : ordered) {
        pq_str->sort(); // sets the key used by consolidate_permutations_plus_swaps
    }

    // combine terms that are equal up to swaps of (up to two) summed labels.
    // this is the same sequence cleanup() uses, but without the subsequent
    // permutation-operator formation, which is deferred to the final simplify().
    static const std::vector<std::string> occ_labels { "i", "j", "k", "l", "m", "n", "I", "J", "K", "L", "M", "N" };
    static const std::vector<std::string> vir_labels { "a", "b", "c", "d", "e", "f", "A", "B", "C", "D", "E", "F" };

    consolidate_permutations_plus_swaps(ordered, {});
/*
    consolidate_permutations_plus_swaps(ordered, {occ_labels});
    consolidate_permutations_plus_swaps(ordered, {vir_labels});
    consolidate_permutations_plus_swaps(ordered, {occ_labels, occ_labels});
    consolidate_permutations_plus_swaps(ordered, {vir_labels, vir_labels});
    consolidate_permutations_plus_swaps(ordered, {occ_labels, vir_labels});
*/

    // drop the terms that were merged away so their memory is released
    std::vector<std::shared_ptr<pq_string> > kept;
    kept.reserve(ordered.size());
    for (std::shared_ptr<pq_string> & pq_str : ordered) {
        if ( pq_str->skip ) continue;
        kept.push_back(pq_str);
    }
    ordered = kept;
}

// wrapper for python calling add_operator_product directly
void pq_helper::py_add_operator_product(double factor, std::vector<std::string>  in){

    std::vector<pq_operator_terms> ops = {pq_operator_terms(factor, in)};
    process_operator_products(ops);
}

// add a string of operators
void pq_helper::add_operator_product(double factor, std::vector<std::string>  in){

    ensure_bra_and_ket();

    std::vector<std::vector<std::shared_ptr<pq_string> > > jobs;
    build_operator_product(factor, in, jobs);
    for (std::vector<std::shared_ptr<pq_string> > & job : jobs) {
        normal_order_strings(job, ordered);
    }
}

namespace {

/// can the fermi-vacuum string left + center + right be fully contracted?
///
/// a contraction pairs a quasi-annihilator with a quasi-creator to its right.
/// fermions only contract within a sector (species x occupied/virtual; an
/// operator is occupied iff is_dagger != is_dagger_fermi), bosons among
/// themselves. scanning left to right and counting +1 per quasi-annihilator and
/// -1 per quasi-creator, a full contraction exists iff each running count never
/// goes negative and ends at zero -- the balanced-parentheses condition.
bool can_fully_contract(const pq_string &left, const pq_string &center, const pq_string &right) {

    int fermions[4] = {0, 0, 0, 0}; // (nuclear ? 2 : 0) + (occupied ? 1 : 0)
    int bosons = 0;

    for (const pq_string *piece : {&left, &center, &right}) {
        for (size_t i = 0; i < piece->symbol.size(); i++) {
            int sector = 2 * (is_nuclear(piece->symbol[i]) ? 1 : 0)
                       + (piece->is_dagger[i] != piece->is_dagger_fermi[i] ? 1 : 0);
            if ( piece->is_dagger_fermi[i] ) {
                if ( --fermions[sector] < 0 ) return false;
            }else {
                ++fermions[sector];
            }
        }
    }
    for (int count : fermions) {
        if ( count != 0 ) return false;
    }

    for (const pq_string *piece : {&left, &center, &right}) {
        for (bool creator : piece->is_boson_dagger) {
            if ( creator ) {
                if ( --bosons < 0 ) return false;
            }else {
                ++bosons;
            }
        }
    }
    return bosons == 0;
}

} // anonymous namespace

namespace {

using counts = count_screen_cache::counts;

void add_boson_counts(counts &c, const pq_string &s) {
    for (bool creator : s.is_boson_dagger) c.bosons += creator ? -1 : 1;
    c.operators += (int) s.is_boson_dagger.size();
}

/// counts of an expanded string (fixed labels only)
counts counts_of_expanded(const pq_string &s) {
    counts c;
    for (size_t i = 0; i < s.symbol.size(); i++) {
        int sp = is_nuclear(s.symbol[i]) ? 1 : 0;
        int qa = s.is_dagger_fermi[i] ? -1 : 1;
        if ( s.is_dagger[i] != s.is_dagger_fermi[i] ) c.d_occ[sp] += qa;
        else                                          c.d_vir[sp] += qa;
    }
    c.operators = (int) s.symbol.size();
    add_boson_counts(c, s);
    return c;
}

/// counts of a parsed but unexpanded string: its "string" holds labels like "i",
/// "a*", or a general "p0*", a trailing '*' marking a creator. expansion later turns
/// each general label into an occupied and a virtual one, so the kind of each
/// label is all that matters here, not its number.
counts counts_of_unexpanded(const pq_string &s) {
    counts c;
    for (std::string label : s.string) {
        bool creator = !label.empty() && label.back() == '*';
        if ( creator ) label.pop_back();
        int sp = is_nuclear(label) ? 1 : 0;
        if ( is_occ(label) )      c.d_occ[sp] += creator ? 1 : -1;  // a+(occ) is a quasi-annihilator
        else if ( is_vir(label) ) c.d_vir[sp] += creator ? -1 : 1;  // a+(vir) is a quasi-creator
        else if ( creator )       c.general_creators[sp]++;
        else                      c.general_annihilators[sp]++;
    }
    c.operators = (int) s.string.size();
    add_boson_counts(c, s);
    return c;
}

/// can some occupied/virtual choice for the general labels balance every sector?
/// a general creator made occupied adds a quasi-annihilator to the occupied
/// sector, made virtual a quasi-creator to the virtual one; a general annihilator
/// the reverse. with x of the c general creators and y of the a general
/// annihilators made occupied, balance needs x - y = -d_occ and
/// x - y = c - a - d_vir, with 0 <= x <= c and 0 <= y <= a.
bool counts_can_balance(const counts &c) {
    if ( c.bosons != 0 ) return false;
    for (int sp = 0; sp < 2; sp++) {
        int cr = c.general_creators[sp];
        int an = c.general_annihilators[sp];
        if ( c.d_vir[sp] - c.d_occ[sp] != cr - an ) return false;
        if ( -c.d_occ[sp] < -an || -c.d_occ[sp] > cr ) return false;
    }
    return true;
}

} // anonymous namespace

// A full contraction at the fermi vacuum needs, in every sector, as many
// quasi-annihilators as quasi-creators, and the bosons to balance too. Checking
// this before building means an operator product that cannot contribute costs a
// few integer additions instead of parsing, expanding every general label into
// occupied and virtual (one full pq_string copy per split), and freeing it all
// again. In EOM and QED equations that is almost every product.
//
// Counts are additive over the factors of a product and do not depend on which
// label numbers the parser hands out, so each factor, bra, and ket is parsed
// once and its counts cached. The parser does the classifying; there is no
// table of operator names to maintain.
//
// Parsing also records amplitude types in pq_string's global registry, and the
// order of that registry feeds into how terms are keyed. The cache is
// filled in the order a full build would parse -- bra, factors in order, kets --
// so every type is registered at the same point as before, even when the product
// is then skipped.
//
// This only compares counts, not operator order, so it can keep a product that
// cannot contribute; can_fully_contract() catches that later, exactly.
bool pq_helper::can_contribute(const std::vector<std::string> &in,
                               const std::vector<std::string> &left_operator,
                               count_screen_cache &cache) {

    // the counts of each expanded string of a bra or ket operator. the ket is
    // normally built after the product, from where its label counts left off;
    // starting from zero instead changes the label numbers but not their kinds.
    auto side_counts = [this, &cache](const std::vector<std::string> &ops) -> const std::vector<counts> & {
        std::string key;
        for (const std::string &op : ops) {
            key += op;
            key += '\n';
        }
        auto it = cache.side.find(key);
        if ( it == cache.side.end() ) {
            int occ_label_count = 0;
            int vir_label_count = 0;
            std::vector<counts> list;
            for (const auto &s : build_new_strings(1.0, ops, occ_label_count, vir_label_count)) {
                list.push_back(counts_of_expanded(*s));
            }
            it = cache.side.emplace(key, std::move(list)).first;
        }
        return it->second;
    };

    const std::vector<counts> &bra = side_counts(left_operator);

    counts center;
    for (const std::string &op : in) {
        auto it = cache.factor.find(op);
        if ( it == cache.factor.end() ) {
            int occ_label_count = 0;
            int vir_label_count = 0;
            std::shared_ptr<pq_string> parsed = build_new_strings(1.0, {op}, occ_label_count, vir_label_count, false)[0];
            it = cache.factor.emplace(op, counts_of_unexpanded(*parsed)).first;
        }
        center += it->second;
    }

    // build_operator_product() never makes a sandwich around a product without
    // operators, so such a product cannot contribute either
    bool possible = false;
    for (const std::vector<std::string> &right_operator : right_operators) {
        const std::vector<counts> &ket = side_counts(right_operator);

        // parse every ket even once the answer is known, so that its types are
        // registered at the same point a full build would have parsed it
        if ( possible || center.operators == 0 ) continue;

        for (const counts &b : bra) {
            for (const counts &k : ket) {
                counts total = b;
                total += center;
                total += k;
                if ( counts_can_balance(total) ) possible = true;
            }
        }
    }

    return possible;
}

// build the bra-operator-ket sandwiches for one operator product, one list per
// (bra, ket) pair. this is where the operator names are parsed, so it is also
// where pq_string's process-global registry of amplitude types is written --
// hence it is kept out of the parallel expansion in process_operator_products().
// the bra/ket lists must already be populated -- call ensure_bra_and_ket() first.
void pq_helper::build_operator_product(double factor, const std::vector<std::string> &in,
                                       std::vector<std::vector<std::shared_ptr<pq_string> > > &jobs,
                                       count_screen_cache *screen_cache){

    count_screen_cache private_cache;
    if ( !screen_cache ) screen_cache = &private_cache;

/*
    int o_count_1 = 0;
    int v_count_1 = 0;
    std::vector<std::shared_ptr<pq_string>> center_strings = build_new_strings(1.0, in, o_count_1, v_count_1);
*/

/*
    // bring pq_strings to normal order
    std::vector<std::shared_ptr<pq_string>> ordered_center_strings;
    if (vacuum == "TRUE") {
        add_new_string_true_vacuum(center_strings, ordered_center_strings, print_level, find_paired_permutations, true);
    } else {
        add_new_string_fermi_vacuum(center_strings, ordered_center_strings, print_level, find_paired_permutations, true);
    }
*/

    for (std::vector<std::string> & left_operator : left_operators) {

/*
        int o_count_2 = o_count_1;
        int v_count_2 = v_count_1;
        std::vector<std::shared_ptr<pq_string>> left_strings = build_new_strings(1.0, left_operator, o_count_2, v_count_2);
*/

        // skip this bra before building anything if no ket can make the sandwich
        // fully contractable (normal ordering keeps only fully contracted terms)
        if ( vacuum == "FERMI" && !can_contribute(in, left_operator, *screen_cache) ) {
            continue;
        }

        // the bra and the center are built once per bra, not once per (bra, ket)
        // pair: the ket is built last, so their dummy labels never depend on it.
        int o_count_center = 0;
        int v_count_center = 0;
        std::vector<std::shared_ptr<pq_string>> left_strings = build_new_strings(1.0, left_operator, o_count_center, v_count_center);
        std::vector<std::shared_ptr<pq_string>> center_strings = build_new_strings(1.0, in, o_count_center, v_count_center);

        for (std::vector<std::string> & right_operator : right_operators) {

/*
            int o_count_3 = o_count_2;
            int v_count_3 = v_count_2;
            std::vector<std::shared_ptr<pq_string>> right_strings = build_new_strings(1.0, right_operator, o_count_3, v_count_3);
*/

            int o_count = o_count_center;
            int v_count = v_count_center;
            std::vector<std::shared_ptr<pq_string>> right_strings = build_new_strings(1.0, right_operator, o_count, v_count);

/*
            for (auto & pq_str: center_strings) {
                bool done_rearranging = false;
                do {
                    done_rearranging = true;
                    bool am_i_done = swap_operators_fermi_vacuum_no_deltas(pq_str);

                    if ( !am_i_done ) done_rearranging = false;
                }while(!done_rearranging);
            }
*/

            // sandwich pq_strings together
            std::vector<std::shared_ptr<pq_string>> new_pq_strings;
            for (auto & left: left_strings){
                for (auto & right: right_strings){
                    for (auto & center: center_strings){

                        // is the center bit fully contracted?
                        if ( center->symbol.size() == 0 && center->is_boson_dagger.size() == 0 ) {
                            continue;
                        }

                        // normal ordering keeps only fully contracted terms, so skip
                        // sandwiches that cannot produce one before paying to build them
                        if ( vacuum == "FERMI" && !can_fully_contract(*left, *center, *right) ) {
                            continue;
                        }

                        std::shared_ptr<pq_string> newguy (new pq_string(vacuum));

                        newguy->append(left.get());
                        newguy->append(center.get());
                        newguy->append(right.get());

                        newguy->factor *= factor;

                        // ensure factor is non-negative
                        if (newguy->factor < 0.0){
                            newguy->factor = fabs(newguy->factor);
                            newguy->sign *= -1;
                        } 

                        new_pq_strings.push_back(newguy);

                    }
                }
            }

            jobs.push_back(std::move(new_pq_strings));
        }
    }
}

// bring a list of sandwiched strings to normal order. touches no member state
// beyond reading the vacuum and the print settings, so several lists can be
// ordered concurrently.
void pq_helper::normal_order_strings(const std::vector<std::shared_ptr<pq_string> > &in,
                                     std::vector<std::shared_ptr<pq_string> > &out) const {

    if (vacuum == "TRUE") {
        add_new_string_true_vacuum(in, out, print_level, find_paired_permutations, false);
    } else {
        add_new_string_fermi_vacuum(in, out, print_level, find_paired_permutations, false);
    }
}

// populate the bra / ket operator lists with the identity if the caller never set them
void pq_helper::ensure_bra_and_ket() {

    if ( left_operators.empty() ) {
        left_operators.push_back({"1"});
    }
    if ( right_operators.empty() ) {
        right_operators.push_back({"1"});
    }
}

// build a pq_string from the string representations of operators
std::vector<std::shared_ptr<pq_string>> pq_helper::build_new_strings(double factor, 
    std::vector<std::string> input_op, 
    int & occ_label_count,
    int & vir_label_count,
    bool expand){

    std::shared_ptr<pq_string> newguy (new pq_string(vacuum));
    
    std::vector<std::string> tmp_string;
    
    bool has_w0 = false;

    int gen_label_count = 0;
    
    for (std::string & op_including_portions : input_op) {
    
        // bernoulli expansion requires operator portion specification. split into base name and portion
        std::string op = get_operator_base_name(op_including_portions);
        std::vector<std::string> op_portions = get_operator_portions_as_vector(op_including_portions);
        
        // blank string
        if ( op.empty() ) continue;
    
        // Stephen: removed so that we can distinguish lower- and uppercase indices
        // lowercase indices
        // std::transform(op.begin(), op.end(), op.begin(), [](unsigned char c){ return std::tolower(c); });
    
        // remove spaces
        removeSpaces(op);
    
        // remove parentheses
        removeParentheses(op);
    
        if (op.substr(0, 1) == "o" || op.substr(0, 1) == "O") { // general user-specified operator

            // split off the second character, which should be the amplitude name
            char name = '\0';
            if (op.size() >= 2) {
                name = op[1];
            }

            // extract labels starting from index 2
            std::vector<std::string> labels;
            if (op.size() > 2) {
                std::string listPart = op.substr(2); // get "p,q,r1,s2"
                std::stringstream ss(listPart);
                std::string segment;

                while (std::getline(ss, segment, ',')) {
                    if (!segment.empty()) {
                        labels.push_back(segment);
                    }
                }
            }

            // add amplitude type
            newguy->add_amplitude_type(name);

            // define amplitude
            int order = (labels.size() + 1) / 2;
            newguy->set_amplitudes(name, order, order, 0, labels, {}, false);


        }else if (op.substr(0, 1) == "h" || op.substr(0, 1) == "H") { // one-electron operator
    
            std::string idx1 = "p" + std::to_string(gen_label_count++);
            std::string idx2 = "p" + std::to_string(gen_label_count++);
    
            // index 1
            tmp_string.push_back(idx1+"*");
    
            // index 2
            tmp_string.push_back(idx2);
    
            // integrals
            newguy->set_integrals("core", {idx1, idx2}, op_portions);
    
        }else if (op.substr(0, 2) == "fp" || op.substr(0, 2) == "Fp") { // nuclear (proton) fock operator

            // one-body operator over the nuclear space; general nuclear labels (np#)
            // expand to nuclear occupied/virtual and never mix with electron labels
            std::string idx1 = std::string(1, nuclear_prefix) + "p" + std::to_string(gen_label_count++);
            std::string idx2 = std::string(1, nuclear_prefix) + "p" + std::to_string(gen_label_count++);

            tmp_string.push_back(idx1+"*");
            tmp_string.push_back(idx2);

            newguy->set_integrals("fock", {idx1, idx2}, op_portions);

        }else if (op.substr(0, 1) == "f" || op.substr(0, 1) == "F") { // fock operator

            // normal ordered or not?
            if ( op.size() == 1 ) {
                std::string idx1 = "p" + std::to_string(gen_label_count++);
                std::string idx2 = "p" + std::to_string(gen_label_count++);
    
                tmp_string.push_back(idx1+"*"); 
                tmp_string.push_back(idx2);
    
                newguy->set_integrals("fock", {idx1, idx2}, op_portions);

           }else {
               // find number in string representing which block of F this is
               std::string num_str = op.substr(1);
               int label = std::stoi(num_str);

               // Map the bits of 'label' (0 to 3) to 'o' (occupied) or 'v' (virtual)
               // label & 2 checks the first index, label & 1 checks the second
               std::string idx1 = (label & 2) ? "o" + std::to_string(occ_label_count++) : "v" + std::to_string(vir_label_count++);
               std::string idx2 = (label & 1) ? "o" + std::to_string(occ_label_count++) : "v" + std::to_string(vir_label_count++);
               
               // Normal ordering: pushing true creators (C) left of true annihilators (A)
               if (label == 0) {
                   // 00 (v v) -> C A -> Already normal ordered
                   tmp_string.push_back(idx1+"*"); 
                   tmp_string.push_back(idx2);
               }else if (label == 1) {
                   // 01 (v o) -> C C -> Already normal ordered (preserve relative order)
                   tmp_string.push_back(idx1+"*"); 
                   tmp_string.push_back(idx2);
               }else if (label == 2) {
                   // 10 (o v) -> A A -> Already normal ordered (preserve relative order)
                   tmp_string.push_back(idx1+"*"); 
                   tmp_string.push_back(idx2);
               }else if (label == 3) {
                   // 11 (o o) -> A C -> Swap needed to put C before A
                   factor *= -1;
                   tmp_string.push_back(idx2); 
                   tmp_string.push_back(idx1+"*");
               }

               newguy->set_integrals("fock", {idx1, idx2}, op_portions);
           }
    
        }else if (op.substr(0, 2) == "d+" || op.substr(0, 2) == "D+") { // one-electron operator (dipole + boson creator)
    
            std::string idx1 = "p" + std::to_string(gen_label_count++);
            std::string idx2 = "p" + std::to_string(gen_label_count++);
    
            // index 1
            tmp_string.push_back(idx1+"*");
    
            // index 2
            tmp_string.push_back(idx2);
    
            // integrals
            newguy->set_integrals("d+", {idx1, idx2}, op_portions);
    
            // boson operator
            newguy->is_boson_dagger.push_back(true);
    
        }else if (op.substr(0, 2) == "d-" || op.substr(0, 2) == "D-") { // one-electron operator (dipole + boson annihilator)
    
            std::string idx1 = "p" + std::to_string(gen_label_count++);
            std::string idx2 = "p" + std::to_string(gen_label_count++);
    
            // index 1
            tmp_string.push_back(idx1+"*");
    
            // index 2
            tmp_string.push_back(idx2);
    
            // integrals
            newguy->set_integrals("d-", {idx1, idx2}, op_portions);
    
            // boson operator
            newguy->is_boson_dagger.push_back(false);
    
        }else if (op.substr(0, 3) == "gep" || op.substr(0, 3) == "Gep") { // electron-nuclear (e-p) two-body operator

            // non-antisymmetrized two-body operator coupling one electron and one
            // nuclear particle: a^+(e) a^+(n) a(n) a(e). electrons and nuclei do not
            // exchange, so this integral has no antisymmetrizer between the species.
            //
            // CHARGE CONVENTION: gep carries NO built-in sign. The integral "g" IS the
            // signed interaction, g = q_e q_x V_ex (V_ex = bare positive Coulomb, q in
            // units of e). The caller therefore supplies
            //     g = -Z_x V_ex      (Z_x = second species' charge; q_e = -1)
            // so the equations are charge-independent and serve protons (Z=+1, attractive),
            // positrons (Z=+1, attractive) and negative muons (Z=-1, repulsive) alike --
            // the sign is a property of the integral, not of the derivation.
            // (Previously this multiplied by -1, hardcoding Z_x = +1 and forcing an
            // attractive e-p interaction; cf. Pavosevic, Culpitt, Hammes-Schiffer,
            // J. Chem. Theory Comput. 2019, 15, 338, eq 1, which writes the proton case.)

            std::string e1 =                              "p" + std::to_string(gen_label_count++);
            std::string n1 = std::string(1, nuclear_prefix) + "p" + std::to_string(gen_label_count++);
            std::string n2 = std::string(1, nuclear_prefix) + "p" + std::to_string(gen_label_count++);
            std::string e2 =                              "p" + std::to_string(gen_label_count++);

            tmp_string.push_back(e1+"*");
            tmp_string.push_back(n1+"*");
            tmp_string.push_back(n2);
            tmp_string.push_back(e2);

            // <e1 n1 | e2 n2>
            newguy->set_integrals("two_body", {e1, n1, e2, n2}, op_portions);

        }else if (op.substr(0, 1) == "g" || op.substr(0, 1) == "G") { // general two-electron operator

            //factor *= 0.25;

            std::string idx1 = "p" + std::to_string(gen_label_count++);
            std::string idx2 = "p" + std::to_string(gen_label_count++);
            std::string idx3 = "p" + std::to_string(gen_label_count++);
            std::string idx4 = "p" + std::to_string(gen_label_count++);

            tmp_string.push_back(idx1+"*");
            tmp_string.push_back(idx2+"*");
            tmp_string.push_back(idx3);
            tmp_string.push_back(idx4);

            newguy->set_integrals("two_body", {idx1, idx2, idx4, idx3}, op_portions);
    
        }else if (op.substr(0, 3) == "jp1" || op.substr(0, 3) == "Jp1") { // nuclear fluctuation potential, one-body fold

            factor *= -1.0;

            std::string idx1 = std::string(1, nuclear_prefix) + "p" + std::to_string(gen_label_count++);
            std::string idx2 = std::string(1, nuclear_prefix) + "p" + std::to_string(gen_label_count++);

            tmp_string.push_back(idx1+"*");
            tmp_string.push_back(idx2);

            newguy->set_integrals("occ_repulsion", {idx1, idx2}, op_portions);

        }else if (op.substr(0, 3) == "jp2" || op.substr(0, 3) == "Jp2") { // nuclear fluctuation potential, two-body (antisymmetrized)

            factor *= 0.25;

            std::string np = std::string(1, nuclear_prefix);
            std::string idx1 = np + "p" + std::to_string(gen_label_count++);
            std::string idx2 = np + "p" + std::to_string(gen_label_count++);
            std::string idx3 = np + "p" + std::to_string(gen_label_count++);
            std::string idx4 = np + "p" + std::to_string(gen_label_count++);

            tmp_string.push_back(idx1+"*");
            tmp_string.push_back(idx2+"*");
            tmp_string.push_back(idx3);
            tmp_string.push_back(idx4);

            newguy->set_integrals("eri", {idx1, idx2, idx4, idx3}, op_portions);

        }else if (op.substr(0, 1) == "j" || op.substr(0, 1) == "J") { // fluctuation potential

            if (op.substr(1, 1) == "1" ){
    
                factor *= -1.0;
    
                std::string idx1 = "p" + std::to_string(gen_label_count++);
                std::string idx2 = "p" + std::to_string(gen_label_count++);
    
                // index 1
                tmp_string.push_back(idx1+"*");
    
                // index 2
                tmp_string.push_back(idx2);
    
                // integrals
                newguy->set_integrals("occ_repulsion", {idx1, idx2}, op_portions);
    
            }else if (op.substr(1, 1) == "2" ){
    
                factor *= 0.25;
    
                std::string idx1 = "p" + std::to_string(gen_label_count++);
                std::string idx2 = "p" + std::to_string(gen_label_count++);
                std::string idx3 = "p" + std::to_string(gen_label_count++);
                std::string idx4 = "p" + std::to_string(gen_label_count++);
    
                tmp_string.push_back(idx1+"*");
                tmp_string.push_back(idx2+"*");
                tmp_string.push_back(idx3);
                tmp_string.push_back(idx4);
    
                newguy->set_integrals("eri", {idx1, idx2, idx4, idx3}, op_portions);

            }else if (op.substr(1, 1) == "n" ){ // normal ordered fluctuation potential

                factor *= 0.25;

                // find number in string representing which block of V (JN) this is
                std::string num_str;
                size_t pos = op.find('{', 2); // start in index 2
                if (pos != std::string::npos) {
                    num_str = op.substr(2, pos - 2);
                } else {
                    num_str = op.substr(2);
                }
                int label = std::stoi(num_str);

                // Check the bits of 'label' to assign 'o' (occupied) or 'v' (virtual) 
                // and increment the correct counter on the fly.
                std::string idx1 = (label & 8) ? "o" + std::to_string(occ_label_count++) : "v" + std::to_string(vir_label_count++);
                std::string idx2 = (label & 4) ? "o" + std::to_string(occ_label_count++) : "v" + std::to_string(vir_label_count++);
                std::string idx3 = (label & 2) ? "o" + std::to_string(occ_label_count++) : "v" + std::to_string(vir_label_count++);
                std::string idx4 = (label & 1) ? "o" + std::to_string(occ_label_count++) : "v" + std::to_string(vir_label_count++);

                // Normal ordering: pushing true creators (C) to the left of true annihilators (A)
                if (label == 0) {
                    // 0000 (v v v v) -> C C A A
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4);
                }else if (label == 1) {
                    // 0001 (v v v o) -> C C A C
                    factor *= -1;
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx4); tmp_string.push_back(idx3);
                }else if (label == 2) {
                    // 0010 (v v o v) -> C C C A
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4);
                }else if (label == 3) {
                    // 0011 (v v o o) -> C C C C
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4);
                }else if (label == 4) {
                    // 0100 (v o v v) -> C A A A
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4);
                }else if (label == 5) {
                    // 0101 (v o v o) -> C A A C
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx4); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3);
                }else if (label == 6) {
                    // 0110 (v o o v) -> C A C A
                    factor *= -1;
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx4);
                }else if (label == 7) {
                    // 0111 (v o o o) -> C A C C
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4); tmp_string.push_back(idx2+"*");
                }else if (label == 8) {
                    // 1000 (o v v v) -> A C A A
                    factor *= -1;
                    tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4);
                }else if (label == 9) {
                    // 1001 (o v v o) -> A C A C
                    factor *= -1;
                    tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx4); tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx3);
                }else if (label == 10) {
                    // 1010 (o v o v) -> A C C A
                    tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx4);
                }else if (label == 11) {
                    // 1011 (o v o o) -> A C C C
                    factor *= -1;
                    tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4); tmp_string.push_back(idx1+"*");
                }else if (label == 12) {
                    // 1100 (o o v v) -> A A A A
                    tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3); tmp_string.push_back(idx4);
                }else if (label == 13) {
                    // 1101 (o o v o) -> A A A C
                    factor *= -1;
                    tmp_string.push_back(idx4); tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx3);
                }else if (label == 14) {
                    // 1110 (o o o v) -> A A C A
                    tmp_string.push_back(idx3); tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*"); tmp_string.push_back(idx4);
                }else if (label == 15) {
                    // 1111 (o o o o) -> A A C C
                    tmp_string.push_back(idx3); tmp_string.push_back(idx4); tmp_string.push_back(idx1+"*"); tmp_string.push_back(idx2+"*");
                }
                
                newguy->set_integrals("eri", {idx1, idx2, idx4, idx3}, op_portions);
            }
    
        }else if (op.substr(0, 3) == "tep" || op.substr(0, 3) == "Tep") {
            // mixed electron-nuclear cluster amplitude "tep<ne><np>": excitation only.
            // ne electron particle-hole pairs and np nuclear pairs.
            int ne = op.at(3) - '0';
            int nn = op.at(4) - '0';

            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> creators, annihilators, labels_l, labels_r, labels;

            for (int id = 0; id < ne; id++) {
                std::string v = "v" + std::to_string(vir_label_count++);
                std::string o = "o" + std::to_string(occ_label_count++);
                creators.push_back(v+"*"); annihilators.push_back(o);
                labels_l.push_back(v);     labels_r.push_back(o);
            }
            for (int id = 0; id < nn; id++) {
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                creators.push_back(v+"*"); annihilators.push_back(o);
                labels_l.push_back(v);     labels_r.push_back(o);
            }

            for (const auto & c : creators)     tmp_string.push_back(c);
            for (const auto & a : annihilators) tmp_string.push_back(a);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = (int)labels_r.size()-1; id >= 0; id--) labels.push_back(labels_r[id]);

            // 1/(ne!)^2 1/(np!)^2 : independent electron and nuclear antisymmetrizers
            double fe = 1.0, fn = 1.0;
            for (int id = 0; id < ne; id++) fe *= (id+1);
            for (int id = 0; id < nn; id++) fn *= (id+1);
            factor *= 1.0 / (fe*fe) / (fn*fn);

            int n = ne + nn;
            newguy->set_amplitudes('t', n, n, 0, labels, op_portions);

        }else if (op.substr(0, 2) == "tp" || op.substr(0, 2) == "Tp") {
            // nuclear cluster amplitude "tp<n>": n nuclear particle-hole pairs (excitation)
            int n = std::stoi(op.substr(2));
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> labels_l, labels_r, labels;

            for (int id = 0; id < n; id++) {
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                tmp_string.push_back(v+"*");
                labels_l.push_back(v); labels_r.push_back(o);
            }
            for (int id = 0; id < n; id++) tmp_string.push_back(labels_r[id]);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = n-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double f = 1.0;
            for (int id = 0; id < n; id++) f *= (id+1);
            factor *= 1.0 / f / f;

            newguy->set_amplitudes('t', n, n, 0, labels, op_portions);

        }else if (op.substr(0, 3) == "teb" || op.substr(0, 3) == "Teb") {
            // mixed electron-boson cluster amplitude "teb<ne><nb>": excitation
            // only. ne electron particle-hole pairs and nb boson creation
            // operators. mirror of "tep".
            int ne = op.at(3) - '0';
            int nb = op.at(4) - '0';

            std::vector<std::string> creators, annihilators, labels_l, labels_r, labels;

            for (int id = 0; id < ne; id++) {
                std::string v = "v" + std::to_string(vir_label_count++);
                std::string o = "o" + std::to_string(occ_label_count++);
                creators.push_back(v+"*"); annihilators.push_back(o);
                labels_l.push_back(v);     labels_r.push_back(o);
            }
            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(true);

            for (const auto & c : creators)     tmp_string.push_back(c);
            for (const auto & a : annihilators) tmp_string.push_back(a);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = (int)labels_r.size()-1; id >= 0; id--) labels.push_back(labels_r[id]);

            // 1/(ne!)^2: electron antisymmetrizer
            double fe = 1.0;
            for (int id = 0; id < ne; id++) fe *= (id+1);
            factor *= 1.0 / (fe*fe);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('t', ne, ne, nb, labels, op_portions);

        }else if (op.substr(0, 2) == "tb" || op.substr(0, 2) == "Tb") {
            // pure boson cluster amplitude "tb<nb>": nb boson creation operators,
            // no electrons. mirror of "tp".
            int nb = std::stoi(op.substr(2));
            std::vector<std::string> labels;

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(true);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('t', 0, 0, nb, labels, op_portions);

        }else if (op.substr(0, 1) == "t"){

            int n = std::stoi(op.substr(2));
            std::vector<std::string> labels;

            if ( n == 0 ){
    
                // nothing to do
    
            }else {
    
                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
    
                // excitation:
                if ( op.substr(0,2) == "te" ) {
    
                    for (int id = 0; id < n; id++) {
    
                        std::string idx1 = "v" + std::to_string(vir_label_count++);
                        std::string idx2 = "o" + std::to_string(occ_label_count++);
    
                        op_left.push_back(idx1+"*");
                        op_right.push_back(idx2);
    
                        label_left.push_back(idx1);
                        label_right.push_back(idx2);
                    }
                }else if ( op.substr(0,2) == "td" ) {
    
                    // de-excitation:
                    for (int id = 0; id < n; id++) {
    
                        std::string idx1 = "v" + std::to_string(vir_label_count++);
                        std::string idx2 = "o" + std::to_string(occ_label_count++);
    
                        op_left.push_back(idx2+"*");
                        op_right.push_back(idx1);
    
                        // do not transpose de-excitation amplitude labels
                        //label_left.push_back(idx1);
                        //label_right.push_back(idx2);
                        // transpose de-excitation amplitude labels
                        label_left.push_back(idx2);
                        label_right.push_back(idx1);
                    }
                }else {
                    printf("\n");
                    printf("    invalid operator type: %s\n", op.c_str());
                    printf("\n");
                    exit(1);
                }
    
                // a*b*...
                for (int id = 0; id < n; id++) {
                    tmp_string.push_back(op_left[id]);
                }
                // op*j*...
                for (int id = 0; id < n; id++) {
                    tmp_string.push_back(op_right[id]);
                }
    
                // tn(ab...
                for (int id = 0; id < n; id++) {
                    labels.push_back(label_left[id]);
                }
                // tn(ab......ji)
                for (int id = n-1; id >= 0; id--) {
                    labels.push_back(label_right[id]);
                }
    
                // factor = 1/(n!)^2
                double my_factor = 1.0;
                for (int id = 0; id < n; id++) {
                    my_factor *= (id+1);
                }
                factor *= 1.0 / my_factor / my_factor;
            }

            newguy->set_amplitudes('t', n, n, 0, labels, op_portions);

        }else if (op.substr(0, 1) == "w" || op.substr(0, 1) == "W"){ // w0 B*B
    
            if (op.substr(1, 1) == "0" ){
    
                has_w0 = true;
    
                newguy->is_boson_dagger.push_back(true);
                newguy->is_boson_dagger.push_back(false);
    
            }else {
                printf("\n");
                printf("    error: only w0 is supported\n");
                printf("\n");
                exit(1);
            }
    
        }else if (op.substr(0, 2) == "b+" || op.substr(0, 2) == "B+"){ // B*
    
                newguy->is_boson_dagger.push_back(true);
    
        }else if (op.substr(0, 2) == "b-" || op.substr(0, 2) == "B-"){ // B
    
                newguy->is_boson_dagger.push_back(false);
    
        }else if (op.substr(0, 3) == "reb" || op.substr(0, 3) == "Reb") {
            // mixed electron-boson right-hand operator "reb<n><nb>": n electron
            // particle-hole pairs (adjusted for IP/EA/DIP/DEA) and nb boson
            // creation operators. mirror of "teb"; r has no de-excitation form.
            int n  = op.at(3) - '0';
            int nb = op.at(4) - '0';
            int n_annihilate = n;
            int n_create     = n;
            std::vector<std::string> labels;

            if ( n > 0 ) {
                if ( right_operators_type == "IP" ) n_create--;
                if ( right_operators_type == "DIP" ) n_create -= 2;
                if ( right_operators_type == "EA" ) n_annihilate--;
                if ( right_operators_type == "DEA" ) n_annihilate -= 2;

                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "v" + std::to_string(vir_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "o" + std::to_string(occ_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                for (int id = 0; id < n_create; id++)     tmp_string.push_back(op_left[id]);
                for (int id = 0; id < n_annihilate; id++) tmp_string.push_back(op_right[id]);

                for (int id = 0; id < n_create; id++) labels.push_back(label_left[id]);
                for (int id = n_annihilate-1; id >= 0; id--) labels.push_back(label_right[id]);

                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
                for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
                factor *= 1.0 / my_factor_create / my_factor_annihilate;
            }

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(true);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('r', n_create, n_annihilate, nb, labels, op_portions);

        }else if (op.substr(0, 2) == "rb" || op.substr(0, 2) == "Rb") {
            // pure boson right-hand operator "rb<nb>": nb boson creation
            // operators, no electrons. mirror of "tb".
            int nb = std::stoi(op.substr(2));
            std::vector<std::string> labels;

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(true);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('r', 0, 0, nb, labels, op_portions);

        }else if (op.substr(0, 3) == "rep" || op.substr(0, 3) == "Rep") {
            // mixed electron-nuclear right-hand operator "rep<n><np>": n electron
            // particle-hole pairs (adjusted for IP/EA/DIP/DEA) and np nuclear
            // pairs. mirror of "tep": creators (electron then nuclear) are all
            // pushed before annihilators (electron then nuclear) -- the fermion
            // sign depends on this relative order, so it must match "tep" exactly.
            int n  = op.at(3) - '0';
            int nn = op.at(4) - '0';
            int n_annihilate = n;
            int n_create     = n;
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> creators, annihilators, labels_l, labels_r, labels;

            if ( n > 0 ) {
                if ( right_operators_type == "IP" ) n_create--;
                if ( right_operators_type == "DIP" ) n_create -= 2;
                if ( right_operators_type == "EA" ) n_annihilate--;
                if ( right_operators_type == "DEA" ) n_annihilate -= 2;

                for (int id = 0; id < n_create; id++) {
                    std::string v = "v" + std::to_string(vir_label_count++);
                    creators.push_back(v+"*");
                    labels_l.push_back(v);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string o = "o" + std::to_string(occ_label_count++);
                    annihilators.push_back(o);
                    labels_r.push_back(o);
                }
            }
            for (int id = 0; id < nn; id++) {
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                creators.push_back(v+"*"); annihilators.push_back(o);
                labels_l.push_back(v);     labels_r.push_back(o);
            }

            for (const auto & c : creators)     tmp_string.push_back(c);
            for (const auto & a : annihilators) tmp_string.push_back(a);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = (int)labels_r.size()-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double my_factor_create = 1.0, my_factor_annihilate = 1.0, fn = 1.0;
            for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
            for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
            for (int id = 0; id < nn; id++) fn *= (id+1);
            factor *= 1.0 / my_factor_create / my_factor_annihilate / (fn*fn);

            newguy->set_amplitudes('r', n_create+nn, n_annihilate+nn, 0, labels, op_portions);

        }else if (op.substr(0, 2) == "rp" || op.substr(0, 2) == "Rp") {
            // pure nuclear right-hand operator "rp<np>": np nuclear
            // particle-hole pairs, no electrons. mirror of "tp".
            int n = std::stoi(op.substr(2));
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> labels_l, labels_r, labels;

            for (int id = 0; id < n; id++) {
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                tmp_string.push_back(v+"*");
                labels_l.push_back(v); labels_r.push_back(o);
            }
            for (int id = 0; id < n; id++) tmp_string.push_back(labels_r[id]);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = n-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double f = 1.0;
            for (int id = 0; id < n; id++) f *= (id+1);
            factor *= 1.0 / f / f;

            newguy->set_amplitudes('r', n, n, 0, labels, op_portions);

        }else if (op.substr(0, 1) == "r" || op.substr(0, 1) == "R"){


            int n = std::stoi(op.substr(1));
            int n_annihilate = n;
            int n_create     = n;
            std::vector<std::string> labels;

            if ( n == 0 ){

                // nothing to do

            }else {

                if ( right_operators_type == "IP" ) n_create--;
                if ( right_operators_type == "DIP" ) n_create -= 2;
                if ( right_operators_type == "EA" ) n_annihilate--;
                if ( right_operators_type == "DEA" ) n_annihilate -= 2;

                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "v" + std::to_string(vir_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "o" + std::to_string(occ_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                // a*b*...
                for (int id = 0; id < n_create; id++) {
                    tmp_string.push_back(op_left[id]);
                }
                // ij...
                for (int id = 0; id < n_annihilate; id++) {
                    tmp_string.push_back(op_right[id]);
                }

                // tn(ab...
                for (int id = 0; id < n_create; id++) {
                    labels.push_back(label_left[id]);
                }
                // tn(ab......ji)
                for (int id = n_annihilate-1; id >= 0; id--) {
                    labels.push_back(label_right[id]);
                }

                // factor = 1/(n!)^2
                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++) {
                    my_factor_create *= (id+1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    my_factor_annihilate *= (id+1);
                }
                factor *= 1.0 / my_factor_create / my_factor_annihilate;
            }

            newguy->set_amplitudes('r', n_create, n_annihilate, 0, labels, op_portions);

        }else if (op.substr(0, 3) == "lep" || op.substr(0, 3) == "Lep") {
            // mixed electron-nuclear left-hand amplitude "lep<ne><np>": ne electron
            // hole-particle pairs (adjusted for IP/EA/DIP/DEA -- lep serves as both
            // the ground-state lambda amplitude and the left EOM amplitude, exactly
            // like bare "l") and np nuclear pairs. mirror of "tep"/"yep": creators
            // (electron then nuclear) are all pushed before annihilators (electron
            // then nuclear) -- the fermion sign depends on this relative order, so
            // it must match "tep" exactly.
            int ne = op.at(3) - '0';
            int nn = op.at(4) - '0';
            int n_annihilate = ne;
            int n_create     = ne;
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> creators, annihilators, labels_l, labels_r, labels;

            if ( ne > 0 ) {
                if ( left_operators_type == "IP" ) n_annihilate--;
                if ( left_operators_type == "DIP" ) n_annihilate -= 2;
                if ( left_operators_type == "EA" ) n_create--;
                if ( left_operators_type == "DEA" ) n_create -= 2;

                for (int id = 0; id < n_create; id++) {
                    std::string o = "o" + std::to_string(occ_label_count++);
                    creators.push_back(o+"*");
                    labels_l.push_back(o);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string v = "v" + std::to_string(vir_label_count++);
                    annihilators.push_back(v);
                    labels_r.push_back(v);
                }
            }
            for (int id = 0; id < nn; id++) {
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                creators.push_back(o+"*"); annihilators.push_back(v);
                labels_l.push_back(o);     labels_r.push_back(v);
            }

            for (const auto & c : creators)     tmp_string.push_back(c);
            for (const auto & a : annihilators) tmp_string.push_back(a);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = (int)labels_r.size()-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double my_factor_create = 1.0, my_factor_annihilate = 1.0, fn = 1.0;
            for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
            for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
            for (int id = 0; id < nn; id++) fn *= (id+1);
            factor *= 1.0 / my_factor_create / my_factor_annihilate / (fn*fn);

            newguy->set_amplitudes('l', n_create+nn, n_annihilate+nn, 0, labels, op_portions);

        }else if (op.substr(0, 2) == "lp" || op.substr(0, 2) == "Lp") {
            // nuclear lambda (de-excitation) amplitude "lp<n>": n nuclear hole-particle
            // pairs. mirror of "tp".
            int n = std::stoi(op.substr(2));
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> labels_l, labels_r, labels;

            for (int id = 0; id < n; id++) {
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                tmp_string.push_back(o+"*");
                labels_l.push_back(o); labels_r.push_back(v);
            }
            for (int id = 0; id < n; id++) tmp_string.push_back(labels_r[id]);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = n-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double f = 1.0;
            for (int id = 0; id < n; id++) f *= (id+1);
            factor *= 1.0 / f / f;

            newguy->set_amplitudes('l', n, n, 0, labels, op_portions);

        }else if (op.substr(0, 3) == "leb" || op.substr(0, 3) == "Leb") {
            // mixed electron-boson left-hand amplitude "leb<ne><nb>": ne electron
            // hole-particle pairs (adjusted for IP/EA/DIP/DEA -- leb serves as both
            // the ground-state lambda amplitude and the left EOM amplitude, exactly
            // like bare "l") and nb boson annihilation operators. mirror of "yeb".
            int ne = op.at(3) - '0';
            int nb = op.at(4) - '0';
            int n_annihilate = ne;
            int n_create     = ne;
            std::vector<std::string> labels;

            if ( ne > 0 ) {
                if ( left_operators_type == "IP" ) n_annihilate--;
                if ( left_operators_type == "DIP" ) n_annihilate -= 2;
                if ( left_operators_type == "EA" ) n_create--;
                if ( left_operators_type == "DEA" ) n_create -= 2;

                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "o" + std::to_string(occ_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "v" + std::to_string(vir_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                for (int id = 0; id < n_create; id++)     tmp_string.push_back(op_left[id]);
                for (int id = 0; id < n_annihilate; id++) tmp_string.push_back(op_right[id]);

                for (int id = 0; id < n_create; id++) labels.push_back(label_left[id]);
                for (int id = n_annihilate-1; id >= 0; id--) labels.push_back(label_right[id]);

                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
                for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
                factor *= 1.0 / my_factor_create / my_factor_annihilate;
            }

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(false);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('l', n_create, n_annihilate, nb, labels, op_portions);

        }else if (op.substr(0, 2) == "lb" || op.substr(0, 2) == "Lb") {
            // pure boson lambda amplitude "lb<nb>": nb boson annihilation
            // operators, no electrons. mirror of "tb".
            int nb = std::stoi(op.substr(2));
            std::vector<std::string> labels;

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(false);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('l', 0, 0, nb, labels, op_portions);

        }else if (op.substr(0, 1) == "l" || op.substr(0, 1) == "L"){

            int n = std::stoi(op.substr(1));
            int n_annihilate = n;
            int n_create     = n;
            std::vector<std::string> labels;
    
            if ( n == 0 ){
    
                // nothing to do
    
            }else {
                
                if ( left_operators_type == "IP" ) n_annihilate--;
                if ( left_operators_type == "DIP" ) n_annihilate -= 2;
                if ( left_operators_type == "EA" ) n_create--;
                if ( left_operators_type == "DEA" ) n_create -= 2;
    
                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "o" + std::to_string(occ_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "v" + std::to_string(vir_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                // op*j*...
                for (int id = 0; id < n_create; id++) {
                    tmp_string.push_back(op_left[id]);
                }
                // ab...
                for (int id = 0; id < n_annihilate; id++) {
                    tmp_string.push_back(op_right[id]);
                }
    
                // tn(ij... 
                for (int id = 0; id < n_create; id++) {
                    labels.push_back(label_left[id]);
                }
                // tn(ij......ba)
                for (int id = n_annihilate-1; id >= 0; id--) {
                    labels.push_back(label_right[id]);
                }
                
                // factor = 1/(n!)^2
                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++) {
                    my_factor_create *= (id+1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    my_factor_annihilate *= (id+1);
                }
                factor *= 1.0 / my_factor_create / my_factor_annihilate;

            }

            newguy->set_amplitudes('l', n_create, n_annihilate, 0, labels, op_portions);

        }else if (op.substr(0, 3) == "xeb" || op.substr(0, 3) == "Xeb") {
            // mixed electron-boson right-hand operator "xeb<n><nb>": n electron
            // particle-hole pairs (adjusted for IP/EA/DIP/DEA) and nb boson
            // creation operators. mirror of "reb".
            int n  = op.at(3) - '0';
            int nb = op.at(4) - '0';
            int n_annihilate = n;
            int n_create     = n;
            std::vector<std::string> labels;

            if ( n > 0 ) {
                if ( right_operators_type == "IP" ) n_create--;
                if ( right_operators_type == "DIP" ) n_create -= 2;
                if ( right_operators_type == "EA" ) n_annihilate--;
                if ( right_operators_type == "DEA" ) n_annihilate -= 2;

                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "v" + std::to_string(vir_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "o" + std::to_string(occ_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                for (int id = 0; id < n_create; id++)     tmp_string.push_back(op_left[id]);
                for (int id = 0; id < n_annihilate; id++) tmp_string.push_back(op_right[id]);

                for (int id = 0; id < n_create; id++) labels.push_back(label_left[id]);
                for (int id = n_annihilate-1; id >= 0; id--) labels.push_back(label_right[id]);

                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
                for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
                factor *= 1.0 / my_factor_create / my_factor_annihilate;
            }

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(true);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('x', n_create, n_annihilate, nb, labels, op_portions);

        }else if (op.substr(0, 2) == "xb" || op.substr(0, 2) == "Xb") {
            // pure boson right-hand operator "xb<nb>": nb boson creation
            // operators, no electrons. mirror of "rb".
            int nb = std::stoi(op.substr(2));
            std::vector<std::string> labels;

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(true);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('x', 0, 0, nb, labels, op_portions);

        }else if (op.substr(0, 3) == "xep" || op.substr(0, 3) == "Xep") {
            // mixed electron-nuclear right-hand operator "xep<n><np>": n electron
            // particle-hole pairs (adjusted for IP/EA/DIP/DEA) and np nuclear
            // pairs. mirror of "tep"/"rep": creators (electron then nuclear) are
            // all pushed before annihilators (electron then nuclear) -- the
            // fermion sign depends on this relative order, so it must match "tep"
            // exactly.
            int n  = op.at(3) - '0';
            int nn = op.at(4) - '0';
            int n_annihilate = n;
            int n_create     = n;
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> creators, annihilators, labels_l, labels_r, labels;

            if ( n > 0 ) {
                if ( right_operators_type == "IP" ) n_create--;
                if ( right_operators_type == "DIP" ) n_create -= 2;
                if ( right_operators_type == "EA" ) n_annihilate--;
                if ( right_operators_type == "DEA" ) n_annihilate -= 2;

                for (int id = 0; id < n_create; id++) {
                    std::string v = "v" + std::to_string(vir_label_count++);
                    creators.push_back(v+"*");
                    labels_l.push_back(v);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string o = "o" + std::to_string(occ_label_count++);
                    annihilators.push_back(o);
                    labels_r.push_back(o);
                }
            }
            for (int id = 0; id < nn; id++) {
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                creators.push_back(v+"*"); annihilators.push_back(o);
                labels_l.push_back(v);     labels_r.push_back(o);
            }

            for (const auto & c : creators)     tmp_string.push_back(c);
            for (const auto & a : annihilators) tmp_string.push_back(a);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = (int)labels_r.size()-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double my_factor_create = 1.0, my_factor_annihilate = 1.0, fn = 1.0;
            for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
            for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
            for (int id = 0; id < nn; id++) fn *= (id+1);
            factor *= 1.0 / my_factor_create / my_factor_annihilate / (fn*fn);

            newguy->set_amplitudes('x', n_create+nn, n_annihilate+nn, 0, labels, op_portions);

        }else if (op.substr(0, 2) == "xp" || op.substr(0, 2) == "Xp") {
            // pure nuclear right-hand operator "xp<np>": np nuclear
            // particle-hole pairs, no electrons. mirror of "rp".
            int n = std::stoi(op.substr(2));
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> labels_l, labels_r, labels;

            for (int id = 0; id < n; id++) {
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                tmp_string.push_back(v+"*");
                labels_l.push_back(v); labels_r.push_back(o);
            }
            for (int id = 0; id < n; id++) tmp_string.push_back(labels_r[id]);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = n-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double f = 1.0;
            for (int id = 0; id < n; id++) f *= (id+1);
            factor *= 1.0 / f / f;

            newguy->set_amplitudes('x', n, n, 0, labels, op_portions);

        }else if (op.substr(0, 1) == "x" || op.substr(0, 1) == "X"){

            // more right-hand operators

            int n = std::stoi(op.substr(1));
            int n_annihilate = n;
            int n_create     = n;
            std::vector<std::string> labels;
    
            if ( n == 0 ){
    
                // nothing to do
    
            }else {
    
                if ( right_operators_type == "IP" ) n_create--;
                if ( right_operators_type == "DIP" ) n_create -= 2;
                if ( right_operators_type == "EA" ) n_annihilate--;
                if ( right_operators_type == "DEA" ) n_annihilate -= 2;
    
                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "v" + std::to_string(vir_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "o" + std::to_string(occ_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                // a*b*...
                for (int id = 0; id < n_create; id++) {
                    tmp_string.push_back(op_left[id]);
                }
                // ij...
                for (int id = 0; id < n_annihilate; id++) {
                    tmp_string.push_back(op_right[id]);
                }
    
                // tn(ab...
                for (int id = 0; id < n_create; id++) {
                    labels.push_back(label_left[id]);
                }
                // tn(ab......ji)
                for (int id = n_annihilate-1; id >= 0; id--) {
                    labels.push_back(label_right[id]);
                }
    
                // factor = 1/(n!)^2
                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++) {
                    my_factor_create *= (id+1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    my_factor_annihilate *= (id+1);
                }
                factor *= 1.0 / my_factor_create / my_factor_annihilate;
            }

            newguy->set_amplitudes('x', n_create, n_annihilate, 0, labels, op_portions);

        }else if (op.substr(0, 3) == "yeb" || op.substr(0, 3) == "Yeb") {
            // mixed electron-boson left-hand operator "yeb<n><nb>": n electron
            // hole-particle pairs (adjusted for IP/EA/DIP/DEA) and nb boson
            // annihilation operators. mirror of "leb".
            int n  = op.at(3) - '0';
            int nb = op.at(4) - '0';
            int n_annihilate = n;
            int n_create     = n;
            std::vector<std::string> labels;

            if ( n > 0 ) {
                if ( left_operators_type == "IP" ) n_annihilate--;
                if ( left_operators_type == "DIP" ) n_annihilate -= 2;
                if ( left_operators_type == "EA" ) n_create--;
                if ( left_operators_type == "DEA" ) n_create -= 2;

                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "o" + std::to_string(occ_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "v" + std::to_string(vir_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                for (int id = 0; id < n_create; id++)     tmp_string.push_back(op_left[id]);
                for (int id = 0; id < n_annihilate; id++) tmp_string.push_back(op_right[id]);

                for (int id = 0; id < n_create; id++) labels.push_back(label_left[id]);
                for (int id = n_annihilate-1; id >= 0; id--) labels.push_back(label_right[id]);

                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
                for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
                factor *= 1.0 / my_factor_create / my_factor_annihilate;
            }

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(false);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('y', n_create, n_annihilate, nb, labels, op_portions);

        }else if (op.substr(0, 2) == "yb" || op.substr(0, 2) == "Yb") {
            // pure boson left-hand operator "yb<nb>": nb boson annihilation
            // operators, no electrons. mirror of "lb".
            int nb = std::stoi(op.substr(2));
            std::vector<std::string> labels;

            for (int id = 0; id < nb; id++) newguy->is_boson_dagger.push_back(false);

            // 1/nb!: boson operators are symmetric
            for (int id = 2; id <= nb; id++) factor /= id;
            newguy->set_amplitudes('y', 0, 0, nb, labels, op_portions);

        }else if (op.substr(0, 3) == "yep" || op.substr(0, 3) == "Yep") {
            // mixed electron-nuclear left-hand operator "yep<n><np>": n electron
            // hole-particle pairs (adjusted for IP/EA/DIP/DEA) and np nuclear
            // pairs. mirror of "tep"/"lep": creators (electron then nuclear) are
            // all pushed before annihilators (electron then nuclear) -- the
            // fermion sign depends on this relative order, so it must match "tep"
            // exactly.
            int n  = op.at(3) - '0';
            int nn = op.at(4) - '0';
            int n_annihilate = n;
            int n_create     = n;
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> creators, annihilators, labels_l, labels_r, labels;

            if ( n > 0 ) {
                if ( left_operators_type == "IP" ) n_annihilate--;
                if ( left_operators_type == "DIP" ) n_annihilate -= 2;
                if ( left_operators_type == "EA" ) n_create--;
                if ( left_operators_type == "DEA" ) n_create -= 2;

                for (int id = 0; id < n_create; id++) {
                    std::string o = "o" + std::to_string(occ_label_count++);
                    creators.push_back(o+"*");
                    labels_l.push_back(o);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string v = "v" + std::to_string(vir_label_count++);
                    annihilators.push_back(v);
                    labels_r.push_back(v);
                }
            }
            for (int id = 0; id < nn; id++) {
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                creators.push_back(o+"*"); annihilators.push_back(v);
                labels_l.push_back(o);     labels_r.push_back(v);
            }

            for (const auto & c : creators)     tmp_string.push_back(c);
            for (const auto & a : annihilators) tmp_string.push_back(a);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = (int)labels_r.size()-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double my_factor_create = 1.0, my_factor_annihilate = 1.0, fn = 1.0;
            for (int id = 0; id < n_create; id++)     my_factor_create *= (id+1);
            for (int id = 0; id < n_annihilate; id++) my_factor_annihilate *= (id+1);
            for (int id = 0; id < nn; id++) fn *= (id+1);
            factor *= 1.0 / my_factor_create / my_factor_annihilate / (fn*fn);

            newguy->set_amplitudes('y', n_create+nn, n_annihilate+nn, 0, labels, op_portions);

        }else if (op.substr(0, 2) == "yp" || op.substr(0, 2) == "Yp") {
            // pure nuclear left-hand operator "yp<np>": np nuclear hole-particle
            // pairs, no electrons. mirror of "lp".
            int n = std::stoi(op.substr(2));
            std::string npfx = std::string(1, nuclear_prefix);
            std::vector<std::string> labels_l, labels_r, labels;

            for (int id = 0; id < n; id++) {
                std::string o = npfx + "o" + std::to_string(occ_label_count++);
                std::string v = npfx + "v" + std::to_string(vir_label_count++);
                tmp_string.push_back(o+"*");
                labels_l.push_back(o); labels_r.push_back(v);
            }
            for (int id = 0; id < n; id++) tmp_string.push_back(labels_r[id]);

            for (const auto & l : labels_l) labels.push_back(l);
            for (int id = n-1; id >= 0; id--) labels.push_back(labels_r[id]);

            double f = 1.0;
            for (int id = 0; id < n; id++) f *= (id+1);
            factor *= 1.0 / f / f;

            newguy->set_amplitudes('y', n, n, 0, labels, op_portions);

        }else if (op.substr(0, 1) == "y" || op.substr(0, 1) == "Y"){

            // more left-hand operators

            int n = std::stoi(op.substr(1));
            int n_annihilate = n;
            int n_create     = n;
            std::vector<std::string> labels;
    
            if ( n == 0 ){
    
                // nothing to do
    
            }else {
                
                if ( left_operators_type == "IP" ) n_annihilate--;
                if ( left_operators_type == "DIP" ) n_annihilate -= 2;
                if ( left_operators_type == "EA" ) n_create--;
                if ( left_operators_type == "DEA" ) n_create -= 2;
    
                std::vector<std::string> op_left;
                std::vector<std::string> op_right;
                std::vector<std::string> label_left;
                std::vector<std::string> label_right;
                for (int id = 0; id < n_create; id++) {
                    std::string idx1 = "o" + std::to_string(occ_label_count++);
                    op_left.push_back(idx1+"*");
                    label_left.push_back(idx1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    std::string idx2 = "v" + std::to_string(vir_label_count++);
                    op_right.push_back(idx2);
                    label_right.push_back(idx2);
                }
                // op*j*...
                for (int id = 0; id < n_create; id++) {
                    tmp_string.push_back(op_left[id]);
                }
                // ab...
                for (int id = 0; id < n_annihilate; id++) {
                    tmp_string.push_back(op_right[id]);
                }
    
                // tn(ij... 
                for (int id = 0; id < n_create; id++) {
                    labels.push_back(label_left[id]);
                }
                // tn(ij......ba)
                for (int id = n_annihilate-1; id >= 0; id--) {
                    labels.push_back(label_right[id]);
                }
                
                // factor = 1/(n!)^2
                double my_factor_create = 1.0;
                double my_factor_annihilate = 1.0;
                for (int id = 0; id < n_create; id++) {
                    my_factor_create *= (id+1);
                }
                for (int id = 0; id < n_annihilate; id++) {
                    my_factor_annihilate *= (id+1);
                }
                factor *= 1.0 / my_factor_create / my_factor_annihilate;

            }

            newguy->set_amplitudes('y', n_create, n_annihilate, 0, labels, op_portions);

        }else if (op.substr(0, 1) == "e" || op.substr(0, 1) == "E"){
    
    
            if (op.substr(1, 1) == "1" ){
    
                // find comma
                size_t pos = op.find(',');
                if ( pos == std::string::npos ) {
                    printf("\n");
                    printf("    error in e1 operator definition\n");
                    printf("\n");
                    exit(1);
                }
                size_t len = pos - 2; 
    
                // index 1
                tmp_string.push_back(op.substr(2, len) + "*");
    
                // index 2
                tmp_string.push_back(op.substr(pos + 1));
    
            }else if (op.substr(1, 1) == "2" ){
    
                // count indices
                size_t pos = 0;
                int ncomma = 0;
                std::vector<size_t> commas;
                pos = op.find(',', pos + 1);
                commas.push_back(pos);
                while( pos != std::string::npos){
                    pos = op.find(',', pos + 1);
                    commas.push_back(pos);
                    ncomma++;
                }
    
                if ( ncomma != 3 ) {
                    printf("\n");
                    printf("    error in e2 definition\n");
                    printf("\n");
                    exit(1);
                }
    
                tmp_string.push_back(op.substr(2, commas[0] - 2) + "*");
                tmp_string.push_back(op.substr(commas[0] + 1, commas[1] - commas[0] - 1) + "*");
                tmp_string.push_back(op.substr(commas[1] + 1, commas[2] - commas[1] - 1));
                tmp_string.push_back(op.substr(commas[2] + 1));
    
            }else if (op.substr(1, 1) == "3" ){
    
                // count indices
                size_t pos = 0;
                int ncomma = 0;
                std::vector<size_t> commas;
                pos = op.find(',', pos + 1);
                commas.push_back(pos);
                while( pos != std::string::npos){
                    pos = op.find(',', pos + 1);
                    commas.push_back(pos);
                    ncomma++;
                }
    
                if ( ncomma != 5 ) {
                    printf("\n");
                    printf("    error in e3 definition\n");
                    printf("\n");
                    exit(1);
                }
    
                tmp_string.push_back(op.substr(2, commas[0] - 2) + "*");
                tmp_string.push_back(op.substr(commas[0] + 1, commas[1] - commas[0] - 1) + "*");
                tmp_string.push_back(op.substr(commas[1] + 1, commas[2] - commas[1] - 1) + "*");
                tmp_string.push_back(op.substr(commas[2] + 1, commas[3] - commas[2] - 1));
                tmp_string.push_back(op.substr(commas[3] + 1, commas[4] - commas[3] - 1));
                tmp_string.push_back(op.substr(commas[4] + 1));
    
            }else if (op.substr(1, 1) == "4" ){
    
                // count indices
                size_t pos = 0;
                int ncomma = 0;
                std::vector<size_t> commas;
                pos = op.find(',', pos + 1);
                commas.push_back(pos);
                while( pos != std::string::npos){
                    pos = op.find(',', pos + 1);
                    commas.push_back(pos);
                    ncomma++;
                }
    
                if ( ncomma != 7 ) {
                    printf("\n");
                    printf("    error in e4 definition\n");
                    printf("\n");
                    exit(1);
                }
    
                tmp_string.push_back(op.substr(2, commas[0] - 2) + "*");
                tmp_string.push_back(op.substr(commas[0] + 1, commas[1] - commas[0] - 1) + "*");
                tmp_string.push_back(op.substr(commas[1] + 1, commas[2] - commas[1] - 1) + "*");
                tmp_string.push_back(op.substr(commas[2] + 1, commas[3] - commas[2] - 1) + "*");
                tmp_string.push_back(op.substr(commas[3] + 1, commas[4] - commas[3] - 1));
                tmp_string.push_back(op.substr(commas[4] + 1, commas[5] - commas[4] - 1));
                tmp_string.push_back(op.substr(commas[5] + 1, commas[6] - commas[5] - 1));
                tmp_string.push_back(op.substr(commas[6] + 1));
    
            }else {
                printf("\n");
                printf("    error: only e1, e2, e3, and e4 operators are supported\n");
                printf("\n");
                exit(1);
            }
    
        }else if (op.substr(0, 1) == "1" ) { // unit operator ... do nothing
    
        }else if (op.substr(0, 1) == "a" || op.substr(0, 1) == "A"){ // single creator / annihilator
    
    
            if (op.substr(1, 1) == "*" ){ // creator
    
                tmp_string.push_back(op.substr(1) + "*");
    
            }else { // annihilator
    
                tmp_string.push_back(op.substr(1));
    
            }
    
        }else {
                printf("\n");
                printf("    error: undefined string: %s\n", op.c_str());
                printf("\n");
                exit(1);
        }
    }
    
    newguy->factor = factor;
    
    for (const std::string & op : tmp_string) {
        newguy->string.push_back(op);
    }
    
    newguy->has_w0 = has_w0;
    
    // make sure factor > 0
    if ( newguy->factor < 0.0 ) {
        newguy->factor = fabs(newguy->factor);
        newguy->sign *= -1;
    }

    // two more steps before we have proper pq_string objects
    // 1. expand general labels (fermi vacuum)
    // 2. convert "string" to "symbol", "is_dagger", and "is_dagger_fermi"

    std::vector< std::shared_ptr<pq_string> > new_pq_strings;
    new_pq_strings.push_back(newguy);

    if ( !expand ) return new_pq_strings;

    // expand general labels (fermi vacuum)
    if (vacuum != "TRUE") {
        
        bool done_expanding = false;
        do {
            std::vector< std::shared_ptr<pq_string> > list;
            done_expanding = true;
            for (const std::shared_ptr<pq_string> & pq_str : new_pq_strings) {
                bool am_i_done = expand_general_labels(pq_str, list, occ_label_count, vir_label_count);
                if ( !am_i_done ) done_expanding = false;
            }
            if (!done_expanding) {
                new_pq_strings.clear();
                for (std::shared_ptr<pq_string> & pq_str : list) {
                    new_pq_strings.push_back(pq_str);
                }
            }
            occ_label_count++;
            vir_label_count++;
        }while(!done_expanding);
    }

    // now, we need to convert the list "new_pq_strings[i]->string" into symbols and daggers
    for (auto & my_string: new_pq_strings ) {
        my_string->strings_to_symbols_and_daggers(vacuum);
    }

    // make sure all factors are non-negative
    for (auto & my_string: new_pq_strings ) {
        if ( my_string->factor < 0.0 ) {
            my_string->sign *= -1;
            my_string->factor = fabs(my_string->factor);
        }
    }

    return new_pq_strings;
}

#include<time.h>
void pq_helper::simplify() {

    // prune list so it only contains non-skipped pq_strings
    std::vector<std::shared_ptr<pq_string> > pruned;
    pruned.reserve(ordered.size());
    for (std::shared_ptr<pq_string> & pq_str : ordered) {
        if ( pq_str->skip ) continue;
        // for normal order relative to fermi vacuum, i doubt anyone will care 
        // about terms that aren't fully contracted. so, skip those because this
        // function is time consuming
        if (pq_str->vacuum == "FERMI" ) {
            if ( !pq_str->symbol.empty() ) continue;
            if ( !pq_str->is_boson_dagger.empty() ) continue;
        }
        pruned.push_back(pq_str);
    }
    ordered = pruned;

    for (std::shared_ptr<pq_string> & pq_str : ordered) {

        // apply delta functions
        gobble_deltas(pq_str);

        // re-classify fluctuation potential terms
        reclassify_integrals(pq_str);

        // replace any funny labels that were added with conventional ones
        canonicalize_labels(pq_str);

        // eliminate terms based on operator portions (for bernoulli)
        eliminate_operator_portions(pq_str, bernoulli_excitation_level);
    }

    // if UCC de-excitation amplitudes were transposed, transpose them back
    if ( is_unitary_cc ) {
        for (std::shared_ptr<pq_string> & pq_str : ordered) {
            // relabel amplitudes t(i, a) -> t(a, i)
            for (size_t j = 0; j < pq_str->amps['t'].size(); j++) {
                // check if first label is occupied or not. if so, reverse order and flip sign
                if ( pq_str->amps['t'][j].labels.size() == 0 ) continue;
                if ( is_occ(pq_str->amps['t'][j].labels[0]) ) {
                    std::reverse(pq_str->amps['t'][j].labels.begin(), pq_str->amps['t'][j].labels.end());
                }
            }
        }
    }
    // replace creation / annihilation operators with rdms
    if ( use_rdms ) {
        for (std::shared_ptr<pq_string> & pq_str : ordered) {
            size_t n = pq_str->symbol.size();
            size_t n_create = 0;
            size_t n_annihilate = 0;
            for (size_t i = 0; i < n; i++) {
                if ( pq_str->is_dagger[i] ) n_create++;
                else                        n_annihilate++;
            }
    
            if ( n_create != n_annihilate ) {
                printf("\n");
                printf("    error: rdms not defined for this case\n");
                printf("\n");
                exit(1);
            }   
    
            std::vector<std::string> rdm_labels;
            for (size_t i = 0; i < n_create; i++) {
                rdm_labels.push_back(pq_str->symbol[i]);
            }
            for (size_t i = 0; i < n_annihilate; i++) {
                rdm_labels.push_back(pq_str->symbol[n - i - 1]);
            }
    
            // TODO: we're assuming no photons ... 
            // TODO: would there ever be a use case where we'd want to specify operator portions here?
            pq_str->set_amplitudes('D', n_create, n_annihilate, 0, rdm_labels);
            pq_str->symbol.clear();
        }
    }

    // replace rdms with cumulant expansion, ignoring the n-body cumulant
    cumulant_expansion(ordered, ignore_cumulant_rdms);

    // try to cancel similar terms
    cleanup(ordered, find_paired_permutations, is_unitary_cc);

}

// block labels by orbital spaces
void pq_helper::block_by_range(const std::unordered_map<std::string, std::vector<std::string>> &label_ranges) {
    ordered_blocked.clear();

    // add ranges to labels
    pq_string::is_range_blocked = true;
    if ( pq_string::is_spin_blocked ) {
        printf("\n");
        printf("    error: cannot simultaneously block by spin and by range\n");
        printf("\n");
        exit(1);
    }

    std::vector< std::shared_ptr<pq_string> > range_blocked;

    for (auto & pq_str : ordered) {
        if ( !pq_str->symbol.empty() ) continue;
        if ( !pq_str->is_boson_dagger.empty() ) continue;
        std::vector< std::shared_ptr<pq_string> > tmp;
        add_label_ranges(pq_str, tmp, label_ranges);
        for (const auto & op : tmp) {
            ordered_blocked.push_back(op);
        }
    }
}

// drop terms carrying a reference self-trace of the electron-nuclear (gep) two-body
// operator. gep sets its integral under "two_body" (the electron fluctuation uses
// "eri", which is fold-split into the Fock, so is unaffected). A self-trace is a
// repeated occupied label within one such integral -- the one-body e-p mean-field
// contraction (V_ep over the proton occupied, or V_pe over the electron occupied),
// which lives in the dressed NEO-HF Fock and must not appear explicitly.
void pq_helper::remove_gep_reference_traces() {
    std::vector< std::shared_ptr<pq_string> > kept;
    for (const auto & pq_str : ordered) {
        bool self_trace = false;
        auto it = pq_str->ints.find("two_body");
        if ( it != pq_str->ints.end() ) {
            for (const integrals & integral : it->second) {
                const std::vector<std::string> & labels = integral.labels;
                // gep couples an electron and a nuclear particle: require a nuclear label
                bool has_nuclear = false;
                for (const std::string & label : labels) {
                    if ( is_nuclear(label) ) { has_nuclear = true; break; }
                }
                if ( !has_nuclear ) continue;
                // a repeated occupied label within the integral is the reference trace
                for (size_t a = 0; a < labels.size() && !self_trace; a++) {
                    if ( !is_occ(labels[a]) ) continue;
                    for (size_t b = a + 1; b < labels.size(); b++) {
                        if ( labels[a] == labels[b] ) { self_trace = true; break; }
                    }
                }
                if ( self_trace ) break;
            }
        }
        if ( !self_trace ) kept.push_back(pq_str);
    }
    ordered = kept;
}

// block labels by spin
void pq_helper::block_by_spin(const std::unordered_map<std::string, std::string> &spin_labels) {
    ordered_blocked.clear();

    // perform spin tracing
    pq_string::is_spin_blocked = true;
    if ( pq_string::is_range_blocked ) {
        printf("\n");
        printf("    error: cannot simultaneously block by spin and by range\n");
        printf("\n");
        exit(1);
    }

    for (std::shared_ptr<pq_string> & pq_str : ordered) {
        // skip terms with operators?
        //if (!pq_str->symbol.empty()) continue;
        //if (!pq_str->is_boson_dagger.empty()) continue;
        std::vector<std::shared_ptr<pq_string> > tmp_ordered;
        spin_blocking(pq_str, tmp_ordered, spin_labels);
        for (const std::shared_ptr<pq_string> & tmp_pq_str : tmp_ordered) {
            ordered_blocked.push_back(tmp_pq_str);
        }
    }
}

std::vector<std::vector<std::string>> pq_helper::strings() const {
    bool is_blocked = pq_string::is_spin_blocked || pq_string::is_range_blocked;
    const auto &reference = is_blocked ? ordered_blocked : ordered;

    // Create a copy of the reference container and sort by rank (symbol size)
    auto sorted_reference = reference;
    std::stable_sort(sorted_reference.begin(), sorted_reference.end(),
        [](const std::shared_ptr<pq_string> &a, const std::shared_ptr<pq_string> &b) {
            return a->symbol.size() < b->symbol.size();
        });

    std::vector<std::vector<std::string>> list;
    list.reserve(sorted_reference.size());

    for (const auto &pq_str : sorted_reference) {
        std::vector<std::string> my_string = pq_str->get_string();
        if (!my_string.empty()) {
            list.push_back(std::move(my_string));
        }
    }

    return list;
}

void pq_helper::clear() {
    ordered.clear();
    ordered_blocked.clear();
    pq_string::is_spin_blocked = false;
    pq_string::is_range_blocked = false;
}

void pq_helper::add_st_operator(double factor,
                                const std::vector<std::string> &targets,
                                const std::vector<std::string> &ops,
                                bool do_operators_commute = true,
                                int max_order = 4){

    std::vector<pq_operator_terms> st_ops = get_st_operator_terms(factor, targets, ops, do_operators_commute, max_order);

    // every term of the BCH series past zeroth order is a nested commutator, so
    // the connectivity half of the screen applies (the zeroth-order term carries
    // no cluster amplitudes and passes it trivially). this is where the bulk of
    // the series is discarded: the surviving fraction is a few percent.
    screen_operator_products(st_ops, true);

    process_operator_products(st_ops);
}

std::vector<pq_operator_terms> pq_helper::get_st_operator_terms(double factor, const std::vector<std::string> &targets,const std::vector<std::string> &ops, bool do_operators_commute = true, int max_order = 4){

    if ( max_order < 0 || max_order > 4 )
        throw std::invalid_argument("add_st_operator: max_order must be between 0 and 4 (the BCH series truncates at fourth order for a two-body Hamiltonian)");

    int dim = (int)ops.size();

    std::vector<pq_operator_terms> st_terms;
    st_terms.push_back(pq_operator_terms(factor, targets)); // zeroth order: the bare operator

    if ( max_order >= 1 )
    for (int i = 0; i < dim; i++) {
        std::vector<pq_operator_terms> tmp = get_commutator_terms(factor, targets, {ops[i]});
        st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
    }

    if ( do_operators_commute ) {

        if ( max_order >= 2 ) {
        for (int i = 0; i < dim; i++) {
            for (int j = i + 1; j < dim; j++) {
                std::vector<pq_operator_terms> tmp = get_double_commutator_terms(factor, targets, {ops[i]}, {ops[j]});
                st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
            }
        }
        for (int i = 0; i < dim; i++) {
            std::vector<pq_operator_terms> tmp = get_double_commutator_terms(0.5 * factor, targets, {ops[i]}, {ops[i]});
            st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
        }
        }

        if ( max_order >= 3 ) {
        // ijk
        for (int i = 0; i < dim; i++) {
            for (int j = i + 1; j < dim; j++) {
                for (int k = j + 1; k < dim; k++) {
                    std::vector<pq_operator_terms> tmp = get_triple_commutator_terms(factor, targets, {ops[i]}, {ops[j]}, {ops[k]});
                    st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
                }
            }
        }

        // ijj
        for (int i = 0; i < dim; i++) {
            for (int j = i + 1; j < dim; j++) {
                std::vector<pq_operator_terms> tmp1 = get_triple_commutator_terms(0.5 * factor, targets, {ops[i]}, {ops[j]}, {ops[j]});
                std::vector<pq_operator_terms> tmp2 = get_triple_commutator_terms(0.5 * factor, targets, {ops[i]}, {ops[i]}, {ops[j]});

                st_terms.insert(std::end(st_terms), std::begin(tmp1), std::end(tmp1));
                st_terms.insert(std::end(st_terms), std::begin(tmp2), std::end(tmp2));
            }
        }

         // iii
        for (int i = 0; i < dim; i++) {
            std::vector<pq_operator_terms> tmp = get_triple_commutator_terms(1.0 / 6.0 * factor, targets, {ops[i]}, {ops[i]}, {ops[i]});
            st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
        }
        }

        if ( max_order >= 4 ) {
        // ijkl
        for (int i = 0; i < dim; i++) {
            for (int j = i + 1; j < dim; j++) {
                for (int k = j + 1; k < dim; k++) {
                    for (int l = k + 1; l < dim; l++) {
                        std::vector<pq_operator_terms> tmp = get_quadruple_commutator_terms(factor, targets, {ops[i]}, {ops[j]}, {ops[k]}, {ops[l]});
                        st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
                    }
                }
            }
        }

        // ijkk
        for (int i = 0; i < dim; i++) {
            for (int j = i + 1; j < dim; j++) {
                for (int k = j + 1; k < dim; k++) {
                    std::vector<pq_operator_terms> tmp1 = get_quadruple_commutator_terms(0.5 * factor, targets, {ops[i]}, {ops[j]}, {ops[k]}, {ops[k]});
                    std::vector<pq_operator_terms> tmp2 = get_quadruple_commutator_terms(0.5 * factor, targets, {ops[i]}, {ops[j]}, {ops[j]}, {ops[k]});
                    std::vector<pq_operator_terms> tmp3 = get_quadruple_commutator_terms(0.5 * factor, targets, {ops[i]}, {ops[i]}, {ops[j]}, {ops[k]});

                    st_terms.insert(std::end(st_terms), std::begin(tmp1), std::end(tmp1));
                    st_terms.insert(std::end(st_terms), std::begin(tmp2), std::end(tmp2));
                    st_terms.insert(std::end(st_terms), std::begin(tmp3), std::end(tmp3));
                }
            }
        }

        // iijj
        for (int i = 0; i < dim; i++) {
            for (int j = i + 1; j < dim; j++) {
                std::vector<pq_operator_terms> tmp = get_quadruple_commutator_terms(0.25 * factor, targets, {ops[i]}, {ops[i]}, {ops[j]}, {ops[j]});
                st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
            }
        }

        // iiij
        for (int i = 0; i < dim; i++) {
            for (int j = i + 1; j < dim; j++) {
                std::vector<pq_operator_terms> tmp1 = get_quadruple_commutator_terms(1.0 / 6.0 * factor, targets, {ops[i]}, {ops[i]}, {ops[i]}, {ops[j]});
                std::vector<pq_operator_terms> tmp2 = get_quadruple_commutator_terms(1.0 / 6.0 * factor, targets, {ops[i]}, {ops[j]}, {ops[j]}, {ops[j]});

                st_terms.insert(std::end(st_terms), std::begin(tmp1), std::end(tmp1));
                st_terms.insert(std::end(st_terms), std::begin(tmp2), std::end(tmp2));
            }
        }

        // iiii
        for (int i = 0; i < dim; i++) {
            std::vector<pq_operator_terms> tmp = get_quadruple_commutator_terms(1.0 / 24.0 * factor, targets, {ops[i]}, {ops[i]}, {ops[i]}, {ops[i]});
            st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
        }
        }

    }else {

        if ( max_order >= 2 )
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                std::vector<pq_operator_terms> tmp = get_double_commutator_terms(0.5 * factor, targets, {ops[i]}, {ops[j]});
                st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
            }
        }

        if ( max_order >= 3 )
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                for (int k = 0; k < dim; k++) {
                    std::vector<pq_operator_terms> tmp = get_triple_commutator_terms(1.0 / 6.0 * factor, targets, {ops[i]}, {ops[j]}, {ops[k]});
                    st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
                }
            }
        }

        if ( max_order >= 4 )
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                for (int k = 0; k < dim; k++) {
                    for (int l = 0; l < dim; l++) {
                        std::vector<pq_operator_terms> tmp = get_quadruple_commutator_terms(1.0 / 24.0 * factor, targets, {ops[i]}, {ops[j]}, {ops[k]}, {ops[l]});
                        st_terms.insert(std::end(st_terms), std::begin(tmp), std::end(tmp));
                    }
                }
            }
        }
    }

    return st_terms;
}

void pq_helper::add_bernoulli_operator(double factor,
                                       const std::vector<std::string> &targets,
                                       const std::vector<std::string> &ops,
                                       const int max_order) {

    std::vector<pq_operator_terms> bernoulli_terms = get_bernoulli_operator_terms(factor, targets, ops, max_order);
    process_operator_products(bernoulli_terms);
}

std::vector<pq_operator_terms> pq_helper::get_bernoulli_operator_terms(double factor, const std::vector<std::string> &targets,const std::vector<std::string> &ops, const int max_order) {

    if ( max_order > 6 ) {
        printf("\n");
        printf("    error: Bernoulli terms beyond 6th-order are not yet implemented.\n");
        printf("\n");
        exit(1);
    }

    int dim = (int)ops.size();

    std::vector<pq_operator_terms> bernoulli_terms;

    // zeroth-order terms: v
    bernoulli_terms.push_back(pq_operator_terms(factor, targets));

    if ( max_order == 0 ) {
        return bernoulli_terms;
    }

    // first-order terms: 1/2 [v, sigma] + 1/2 [v_R, sigma]

    std::vector<pq_operator_terms> tmp = get_bernoulli_operator_terms_1(factor, targets, ops);
    bernoulli_terms.insert(std::end(bernoulli_terms), std::begin(tmp), std::end(tmp));

    if ( max_order == 1 ) {
        return bernoulli_terms;
    }

    // second-order terms: 1/12 [[V_N, sigma], sigma] + 1/4 [[V, sigma]_R, sigma] + 1/4 [[V_R, sigma]_R, sigma]
    tmp.clear();
    tmp = get_bernoulli_operator_terms_2(factor, targets, ops);
    bernoulli_terms.insert(std::end(bernoulli_terms), std::begin(tmp), std::end(tmp));

    if ( max_order == 2 ) {
        return bernoulli_terms;
    }

    // third-order terms: 
    tmp.clear();
    tmp = get_bernoulli_operator_terms_3(factor, targets, ops);
    bernoulli_terms.insert(std::end(bernoulli_terms), std::begin(tmp), std::end(tmp));

    if ( max_order == 3 ) {
        return bernoulli_terms;
    }

    // fourth-order terms: 
    tmp.clear();
    tmp = get_bernoulli_operator_terms_4(factor, targets, ops);
    bernoulli_terms.insert(std::end(bernoulli_terms), std::begin(tmp), std::end(tmp));


    if ( max_order == 4 ) {
        return bernoulli_terms;
    }

    // fifth-order terms: 
    tmp.clear();
    tmp = get_bernoulli_operator_terms_5(factor, targets, ops);
    bernoulli_terms.insert(std::end(bernoulli_terms), std::begin(tmp), std::end(tmp));

    if ( max_order == 5 ) {
        return bernoulli_terms;
    }

    // sixth-order terms: 
    tmp.clear();
    tmp = get_bernoulli_operator_terms_6(factor, targets, ops);
    bernoulli_terms.insert(std::end(bernoulli_terms), std::begin(tmp), std::end(tmp));

    return bernoulli_terms;
}

} // End namespaces

#endif
