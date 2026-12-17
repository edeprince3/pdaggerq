import pdaggerq 
import hashlib
import os
import re

#: Directory the ``write_function=True`` generators write their modules to. A
#: relative path resolves against the current working directory, which is why
#: writing straight to "generated_code/..." only worked when the caller happened
#: to be run from tests/. Callers that import what they generate should set this
#: to the absolute directory they put on ``sys.path``.
generated_code_dir = "generated_code"


def write_generated_function(function_name, code):
    """Write one generated module, creating the output directory if needed."""
    os.makedirs(generated_code_dir, exist_ok=True)
    with open(os.path.join(generated_code_dir, f"{function_name}.py"), "w") as file:
        file.write(code)


# Map fermionic order -> list of spin channels
SPIN_MAP = {
    'EE': {
        0: [''],
        1: ['aa', 'bb'],
        2: ['aaaa', 'abab', 'bbbb'],
        3: ['aaaaaa', 'aabaab', 'abbabb', 'bbbbbb'],
        4: ['aaaaaaaa', 'aaabaaab', 'aabbaabb', 'abbbabbb', 'bbbbbbbb'],
    },
    'IP': {
        1: ['a', 'b'],                                             # 1h
        2: ['aaa', 'bab', 'aab', 'bbb'],                           # 2h1p
        3: ['aaaaa', 'aaaab', 'abaab', 'ababb', 'bbabb', 'bbbbb'], # 3h2p
    },
    'EA': {
        1: ['a', 'b'],                                             # 1p
        2: ['aaa', 'abb', 'aba', 'bbb'],                           # 2p1h
        3: ['aaaaa', 'aabaa', 'aabab', 'abbab', 'abbbb', 'bbbbb'], # 3p2h
    },
    'DIP': {
        2: ['aa', 'ab', 'bb'],                                                                         # 2h
        3: ['aaaa', 'aaab', 'baab', 'aabb', 'babb', 'bbbb'],                                           # 3h1p
        4: ['aaaaaa', 'aaaaab', 'abaaab', 'aaaabb', 'abaabb', 'bbaabb', 'ababbb', 'bbabbb', 'bbbbbb'], # 4h2p
    },
    'DEA': {
        2: ['aa', 'ab', 'bb'],                                                                         # 2p
        3: ['aaaa', 'aaba', 'aabb', 'abba', 'abbb', 'bbbb'],                                           # 1h2p
        4: ['aaaaaa', 'aaabaa', 'aaabab', 'aabbaa', 'aabbab', 'aabbbb', 'abbbab', 'abbbbb', 'bbbbbb'], # 4h2p
    },
}

def configure_graph(options = None, varying = None):
    """
    Configure and return the code generator with specific settings.

    The generator is pq_opt, unless the environment variable PDAGGERQ_CODEGEN_BACKEND
    is "pq_graph" (e.g. to compare the two). PDAGGERQ_CODEGEN_OPT_LEVEL, if set,
    overrides the options' opt_level. Without options, pq_opt runs at opt_level 4 and
    pq_graph at opt_level 1 (its higher levels are much slower).

    :param options: options dictionary for the generator
    :param varying: the tensors that change between calls of the generated function, by name
        or by a prefix followed by a digit ('r' matches r1, r2, ...); pq_opt's opt_level 3
        computes what depends on none of them once. None: r and l amplitudes

    Returns:
        graph (pq_opt or pq_graph): Configured code generator.
    """

    backend = os.environ.get("PDAGGERQ_CODEGEN_BACKEND", "") or "pq_opt"

    if options is None:
        options = {
            'batched': False,
            #'batched': True,
            #'batch_number': 100,
            'print_level': 0,
            'opt_level': 4 if backend == "pq_opt" else 1,
            'nthreads': -1,
            'no_scalars': False,
            #'permute_eri': False,
        }

    opt_level = os.environ.get("PDAGGERQ_CODEGEN_OPT_LEVEL", "")
    if opt_level != "":
        options = {**options, 'opt_level': int(opt_level)}

    if backend == "pq_opt":
        return pdaggerq.pq_opt({**options, 'varying': varying} if varying else options)
    if backend != "pq_graph":
        raise ValueError(f"PDAGGERQ_CODEGEN_BACKEND must be 'pq_graph' or 'pq_opt', not '{backend}'")
    return pdaggerq.pq_graph(options)

def graph_code(graph):
    """
    the code a graph generates, for the body of a generated function (def f(self): ...)

    pq_opt at opt_level 3 splits off what does not change between calls (reused_: products of
    t amplitudes and integrals in functions of r or l amplitudes, e.g. EOM sigma builds and
    lambda residuals). that part is computed on the first call and kept in self.reused_, keyed
    by a hash of its code (function names are not unique: opdm and tpdm functions may share
    one), so the t amplitudes must not change while the same self is in use.

    :param graph: the optimized pq_opt or pq_graph object
    """
    try:
        reused = graph.str("python", "reused")
    except TypeError:
        return graph.str("python")  # pq_graph

    if reused.strip() == "":
        return graph.str("python", "per_call")

    cache_key = hashlib.sha1(reused.encode()).hexdigest()
    indented = "".join("    " + line if line.strip() else line for line in reused.splitlines(True))
    return f"""
    # what does not change between calls is computed on the first call and kept
    if not hasattr(self, 'reused_'):
        self.reused_ = {{}}
    reused_ = self.reused_.get('{cache_key}')
    if reused_ is None:
        reused_ = {{}}
{indented}
        self.reused_['{cache_key}'] = reused_
""" + graph.str("python", "per_call")

def get_spin_labels(ops, operator_type = 'EE'):
    """
    Get spin labels for the given operators.

    Args:
        ops (list): List of operators.

    Returns:
        dict: Dictionary mapping spin types to label-spin mappings.
    """
    spin_map = {}
    labels = set()
    found = False

    # find all labels in the operators
    for op in ops:
        for subop in op:
            # no labels in the operator
            if "(" not in subop:
                continue

            # extract labels from the operator
            subop_labels = subop[subop.find("(") + 1:subop.find(")")].split(",")
            for label in subop_labels:
                # add the label to the set
                labels.add(label)
                found = True

    # no labels found in the operators; no spin blocking
    if not found:
        return {"": {}}

    # sort the labels and create spin types based on the number of unique labels
    labels = sorted(labels)

    # Determine operator order
    n_idx = len(labels)
    
    if operator_type == 'EE':
        order = n_idx // 2
    elif operator_type in ['IP', 'EA']:
        order = (n_idx + 1) // 2
    elif operator_type in ['DIP', 'DEA']:
        order = (n_idx + 2) // 2
    else:
        raise ValueError(f"Unknown operator_type: {operator_type}")
    if operator_type in SPIN_MAP and order in SPIN_MAP[operator_type]:
        spin_types = SPIN_MAP[operator_type][order]
    else:
        raise ValueError(f"No spin map defined for operator_type '{operator_type}' and order {order}.")

    if spin_types == [] and len(labels) != 0:
        raise ValueError("Invalid number of labels for spin blocking")

    # create a mapping of labels to spins for each spin type
    for spin in spin_types:
        if len(labels) != len(spin):
            continue
        label_to_spin = {label: spin[i] for i, label in enumerate(labels)}
        spin_map[spin] = label_to_spin

    return spin_map

def block_by_spin(pq, eqname, ops, eqs, operator_type = 'EE'):
    """
    Block the equation by spin and store the result in the equations dictionary.

    Args:
        pq (pq_helper): pdaggerq helper object.
        eqname (str): Name of the equation.
        ops (list): List of operators.
        eqs (dict): Dictionary to store the derived equations.
        operator_type: operator type for EE/IP/EA/DIP/DEA
    """
    spin_map = get_spin_labels(ops, operator_type = operator_type)

    # print the blocking by spin
    print("Blocking by spin:", flush=True)
    for spins, label_to_spin in spin_map.items():
        print(f"{spins} ->", ", ".join(f"{label} -> {spin}" for label, spin in label_to_spin.items()), flush=True)
    print()

    # create equations for each spin block
    for spins, label_to_spin in spin_map.items():
        spin_eqname = eqname if spins == "" else eqname + "_" + spins
        pq.block_by_spin(label_to_spin)

        # store the equation in the dictionary
        eqs[spin_eqname] = pq.clone()

        # print the fully contracted strings
        print(f"Equation {spin_eqname}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

def function_initialization_string(extra_class = "", is_qed = False):
    """
    generate a string containing information required for function initialization

    :param extra_class: do amplitudes live in self or self.extra_class?
    :param is_qed: include qed-cc terms? 

    """
    if extra_class != "":
        extra_class += "."
    ret_string = \
f"""
    import numpy as np
    from numpy import einsum

    # cluster amplitudes

    t1 = dict(self.{extra_class}T.get('1', {{}}))
    t2 = dict(self.{extra_class}T.get('2', {{}}))
    t3 = dict(self.{extra_class}T.get('3', {{}}))
    t4 = dict(self.{extra_class}T.get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    t0_1p_dict = self.{extra_class}T.get('0_1p', {{}})
    t0_1p_val = t0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    t0_1p = t0_1p_val.item() if hasattr(t0_1p_val, 'item') else t0_1p_val

    t1_1p = dict(self.{extra_class}T.get('1_1p', {{}}))
    t2_1p = dict(self.{extra_class}T.get('2_1p', {{}}))
    t3_1p = dict(self.{extra_class}T.get('3_1p', {{}}))
    t4_1p = dict(self.{extra_class}T.get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    t0_2p_dict = self.{extra_class}T.get('0_2p', {{}})
    t0_2p_val = t0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    t0_2p = t0_2p_val.item() if hasattr(t0_2p_val, 'item') else t0_2p_val

    t1_2p = dict(self.{extra_class}T.get('1_2p', {{}}))
    t2_2p = dict(self.{extra_class}T.get('2_2p', {{}}))
    t3_2p = dict(self.{extra_class}T.get('3_2p', {{}}))
    t4_2p = dict(self.{extra_class}T.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    t0_3p_dict = self.{extra_class}T.get('0_3p', {{}})
    t0_3p_val = t0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    t0_3p = t0_3p_val.item() if hasattr(t0_3p_val, 'item') else t0_3p_val

    t1_3p = dict(self.{extra_class}T.get('1_3p', {{}}))
    t2_3p = dict(self.{extra_class}T.get('2_3p', {{}}))
    t3_3p = dict(self.{extra_class}T.get('3_3p', {{}}))
    t4_3p = dict(self.{extra_class}T.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    t0_4p_dict = self.{extra_class}T.get('0_4p', {{}})
    t0_4p_val = t0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    t0_4p = t0_4p_val.item() if hasattr(t0_4p_val, 'item') else t0_4p_val

    t1_4p = dict(self.{extra_class}T.get('1_4p', {{}}))
    t2_4p = dict(self.{extra_class}T.get('2_4p', {{}}))
    t3_4p = dict(self.{extra_class}T.get('3_4p', {{}}))
    t4_4p = dict(self.{extra_class}T.get('4_4p', {{}}))

    # lambda amplitudes

    l1 = {{spin: tensor.transpose(1, 0) for spin, tensor in self.{extra_class}L.get('1', {{}}).items()}}
    l2 = {{spin: tensor.transpose(2, 3, 0, 1) for spin, tensor in self.{extra_class}L.get('2', {{}}).items()}}
    l3 = {{spin: tensor.transpose(3, 4, 5, 0, 1, 2) for spin, tensor in self.{extra_class}L.get('3', {{}}).items()}}
    l4 = {{spin: tensor.transpose(4, 5, 6, 7, 0, 1, 2, 3) for spin, tensor in self.{extra_class}L.get('4', {{}}).items()}}
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    l0_1p_dict = self.{extra_class}L.get('0_1p', {{}})
    l0_1p_val = l0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_1p = l0_1p_val.item() if hasattr(l0_1p_val, 'item') else l0_1p_val

    l1_1p = {{spin: tensor.transpose(1, 0) for spin, tensor in self.{extra_class}L.get('1_1p', {{}}).items()}}
    l2_1p = {{spin: tensor.transpose(2, 3, 0, 1) for spin, tensor in self.{extra_class}L.get('2_1p', {{}}).items()}}
    l3_1p = {{spin: tensor.transpose(3, 4, 5, 0, 1, 2) for spin, tensor in self.{extra_class}L.get('3_1p', {{}}).items()}}
    l4_1p = {{spin: tensor.transpose(4, 5, 6, 7, 0, 1, 2, 3) for spin, tensor in self.{extra_class}L.get('4_1p', {{}}).items()}}

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    l0_2p_dict = self.{extra_class}L.get('0_2p', {{}})
    l0_2p_val = l0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_2p = l0_2p_val.item() if hasattr(l0_2p_val, 'item') else l0_2p_val

    l1_2p = {{spin: tensor.transpose(1, 0) for spin, tensor in self.{extra_class}L.get('1_2p', {{}}).items()}}
    l2_2p = {{spin: tensor.transpose(2, 3, 0, 1) for spin, tensor in self.{extra_class}L.get('2_2p', {{}}).items()}}
    l3_2p = {{spin: tensor.transpose(3, 4, 5, 0, 1, 2) for spin, tensor in self.{extra_class}L.get('3_2p', {{}}).items()}}
    l4_2p = {{spin: tensor.transpose(4, 5, 6, 7, 0, 1, 2, 3) for spin, tensor in self.{extra_class}L.get('4_2p', {{}}).items()}}

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    l0_3p_dict = self.{extra_class}L.get('0_3p', {{}})
    l0_3p_val = l0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_3p = l0_3p_val.item() if hasattr(l0_3p_val, 'item') else l0_3p_val

    l1_3p = {{spin: tensor.transpose(1, 0) for spin, tensor in self.{extra_class}L.get('1_3p', {{}}).items()}}
    l2_3p = {{spin: tensor.transpose(2, 3, 0, 1) for spin, tensor in self.{extra_class}L.get('2_3p', {{}}).items()}}
    l3_3p = {{spin: tensor.transpose(3, 4, 5, 0, 1, 2) for spin, tensor in self.{extra_class}L.get('3_3p', {{}}).items()}}
    l4_3p = {{spin: tensor.transpose(4, 5, 6, 7, 0, 1, 2, 3) for spin, tensor in self.{extra_class}L.get('4_3p', {{}}).items()}}

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    l0_4p_dict = self.{extra_class}L.get('0_4p', {{}})
    l0_4p_val = l0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_4p = l0_4p_val.item() if hasattr(l0_4p_val, 'item') else l0_4p_val

    l1_4p = {{spin: tensor.transpose(1, 0) for spin, tensor in self.{extra_class}L.get('1_4p', {{}}).items()}}
    l2_4p = {{spin: tensor.transpose(2, 3, 0, 1) for spin, tensor in self.{extra_class}L.get('2_4p', {{}}).items()}}
    l3_4p = {{spin: tensor.transpose(3, 4, 5, 0, 1, 2) for spin, tensor in self.{extra_class}L.get('3_4p', {{}}).items()}}
    l4_4p = {{spin: tensor.transpose(4, 5, 6, 7, 0, 1, 2, 3) for spin, tensor in self.{extra_class}L.get('4_4p', {{}}).items()}}

    oa = self.{extra_class}oa
    ob = self.{extra_class}ob
    va = self.{extra_class}va
    vb = self.{extra_class}vb
    f = {{}}
    f['aa_oo'] = self.{extra_class}f_aa[oa, oa]
    f['aa_ov'] = self.{extra_class}f_aa[oa, va]
    f['aa_vo'] = self.{extra_class}f_aa[va, oa]
    f['aa_vv'] = self.{extra_class}f_aa[va, va]
    f['bb_oo'] = self.{extra_class}f_bb[ob, ob]
    f['bb_ov'] = self.{extra_class}f_bb[ob, vb]
    f['bb_vo'] = self.{extra_class}f_bb[vb, ob]
    f['bb_vv'] = self.{extra_class}f_bb[vb, vb]
    eri = {{}}
    eri['aaaa_oooo'] = self.{extra_class}g_aaaa[oa, oa, oa, oa]
    eri['aaaa_oovo'] = self.{extra_class}g_aaaa[oa, oa, va, oa]
    eri['aaaa_oovv'] = self.{extra_class}g_aaaa[oa, oa, va, va]
    eri['aaaa_vooo'] = self.{extra_class}g_aaaa[va, oa, oa, oa]
    eri['aaaa_vovo'] = self.{extra_class}g_aaaa[va, oa, va, oa]
    eri['aaaa_vovv'] = self.{extra_class}g_aaaa[va, oa, va, va]
    eri['aaaa_vvoo'] = self.{extra_class}g_aaaa[va, va, oa, oa]
    eri['aaaa_vvvo'] = self.{extra_class}g_aaaa[va, va, va, oa]
    eri['aaaa_vvvv'] = self.{extra_class}g_aaaa[va, va, va, va]
    eri['abab_oooo'] = self.{extra_class}g_abab[oa, ob, oa, ob]
    eri['abab_oovo'] = self.{extra_class}g_abab[oa, ob, va, ob]
    eri['abab_oovv'] = self.{extra_class}g_abab[oa, ob, va, vb]
    eri['abab_vooo'] = self.{extra_class}g_abab[va, ob, oa, ob]
    eri['abab_vovo'] = self.{extra_class}g_abab[va, ob, va, ob]
    eri['abab_vovv'] = self.{extra_class}g_abab[va, ob, va, vb]
    eri['abab_vvoo'] = self.{extra_class}g_abab[va, vb, oa, ob]
    eri['abab_vvvo'] = self.{extra_class}g_abab[va, vb, va, ob]
    eri['abab_vvvv'] = self.{extra_class}g_abab[va, vb, va, vb]
    eri['abba_oovo'] = -self.{extra_class}g_abab[oa, ob, oa, vb].transpose(0,1,3,2)
    eri['abba_vovo'] = -self.{extra_class}g_abab[va, ob, oa, vb].transpose(0,1,3,2)
    eri['abba_vvvo'] = -self.{extra_class}g_abab[va, vb, oa, vb].transpose(0,1,3,2)
    eri['baab_vooo'] = -self.{extra_class}g_abab[oa, vb, oa, ob].transpose(1,0,2,3)
    eri['baab_vovo'] = -self.{extra_class}g_abab[oa, vb, va, ob].transpose(1,0,2,3)
    eri['baab_vovv'] = -self.{extra_class}g_abab[oa, vb, va, vb].transpose(1,0,2,3)
    eri['baba_vovo'] = self.{extra_class}g_abab[oa, vb, oa, vb].transpose(1,0,3,2)
    eri['bbbb_oooo'] = self.{extra_class}g_bbbb[ob, ob, ob, ob]
    eri['bbbb_oovo'] = self.{extra_class}g_bbbb[ob, ob, vb, ob]
    eri['bbbb_oovv'] = self.{extra_class}g_bbbb[ob, ob, vb, vb]
    eri['bbbb_vooo'] = self.{extra_class}g_bbbb[vb, ob, ob, ob]
    eri['bbbb_vovo'] = self.{extra_class}g_bbbb[vb, ob, vb, ob]
    eri['bbbb_vovv'] = self.{extra_class}g_bbbb[vb, ob, vb, vb]
    eri['bbbb_vvoo'] = self.{extra_class}g_bbbb[vb, vb, ob, ob]
    eri['bbbb_vvvo'] = self.{extra_class}g_bbbb[vb, vb, vb, ob]
    eri['bbbb_vvvv'] = self.{extra_class}g_bbbb[vb, vb, vb, vb]
    Id = {{}}
    noa = f['aa_vo'].shape[1]
    nob = f['bb_vo'].shape[1]
    Id['aa_oo'] = np.eye(noa, noa)
    Id['bb_oo'] = np.eye(nob, nob)
    scalars_ = {{}}
    tmps_ = {{}}
"""
    if is_qed:
        ret_string += \
f"""
    dp = {{}}
    dp['aa_oo'] = self.{extra_class}dipole_aa[oa, oa]
    dp['aa_ov'] = self.{extra_class}dipole_aa[oa, va]
    dp['aa_vo'] = self.{extra_class}dipole_aa[va, oa]
    dp['aa_vv'] = self.{extra_class}dipole_aa[va, va]
    dp['bb_oo'] = self.{extra_class}dipole_bb[ob, ob]
    dp['bb_ov'] = self.{extra_class}dipole_bb[ob, vb]
    dp['bb_vo'] = self.{extra_class}dipole_bb[vb, ob]
    dp['bb_vv'] = self.{extra_class}dipole_bb[vb, vb]
    w0 = self.{extra_class}cavity_frequency
    N0 = self.{extra_class}nuc_dip * np.sqrt(0.5 * self.{extra_class}cavity_frequency)
"""

    return ret_string

def cc_residual(residual_name, 
    T, 
    L, 
    function_name, 
    indices = None,
    spin_block = True, 
    write_function = False,
    is_qed = False,
    unitary = False,
    pq_graph_options = None):

    """
    derive equations for CC residual

    :param residual_name: name for the variable representing the left-hand side of the residual equation
    :param T: list of cluster operators
    :param L: left operator defining the bra / projection
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param is_qed: include qed-cc terms? 
    :param unitary: use the unitary transformation e^{-(T-T^+)} H e^{T-T^+}, with the BCH series truncated
        at four nested commutators, rather than the standard e^{-T} H e^{T}
    :param pq_graph_options: options dictionary for pq_graph
    """

    #if not spin_block:
    #    raise Exception("spin-orbital cc residual equations not implemented")

    if unitary and is_qed:
        raise Exception("unitary qed-cc residual equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)
    pq.set_unitary_cc(unitary)

    # set bra
    pq.set_left_operators(L)

    # add similarity-transformed Hamiltonian
    ham_terms = [['f'], ['v']]
    pq.add_st_operator(1.0, ['f'], T)
    pq.add_st_operator(1.0, ['v'], T)

    if is_qed:
        ham_terms.append(['w0'])
        ham_terms.append(['d+'])
        ham_terms.append(['d-'])

        pq.add_st_operator(1.0, ['w0'], T)
        pq.add_st_operator(-1.0, ['d+'], T)
        pq.add_st_operator(-1.0, ['d-'], T)

        pq.add_st_operator(-1.0, ['ON', 'B+'], T) # nuclear part of bilinear coupling
        pq.add_st_operator(-1.0, ['ON', 'B-'], T) # nuclear part of bilinear coupling

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        block_by_spin(pq, residual_name, L + T + ham_terms, eqs)
    else:
        eqs[residual_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {residual_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # Optimize the graph
    graph.optimize()

    # Initialization statements
    generated_code_string = f"""def {function_name}(self):"""

    generated_code_string += function_initialization_string(is_qed = is_qed)

    # pq graph output
    generated_code_string += graph_code(graph)

    # Return statement

    # This regex looks for digit, optionally followed by '_Np'
    match = re.search(r'(\d+)(?:_(\d+)p)?$', residual_name)
    
    if not match:
        # Handles pure strings with no numbers (e.g., 'cc_energy', 'cc_residual')
        generated_code_string += f"\n    return {residual_name}\n"
    else:
        # Group 1 is guaranteed to be the fermion order (e.g., '2' from 'r2_1p')
        order = int(match.group(1))
        
        # Group 2 is the photon order if it exists (e.g., '1' from 'r2_1p')
        nph_suffix = f"{match.group(2)}p" if match.group(2) else None
    
        # Construct base_name (e.g., '1', '2_1p', '0_1p')
        base_name = f"{order}_{nph_suffix}" if nph_suffix else str(order)
        
        # Safely get the spins for this exact order
        spins = SPIN_MAP['EE'].get(order, [''])

        # Generate individual spin channel assignments
        assignments = []
        for spin in spins:
            var_name = f"{residual_name}_{spin}" if spin else residual_name
            assignments.append(f"    residual['{base_name}']['{spin}'] = {var_name}")
    
        assignments_str = "\n".join(assignments)
    
        generated_code_string += \
f"""
    residual = {{}}
    residual['{base_name}'] = {{}}
{assignments_str}
    return residual
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def bernoulli_ucc_residual(rank, 
    residual_name, 
    T, 
    L, 
    function_name, 
    indices = None,
    spin_block = True, 
    write_function = False,
    pq_graph_options = None):

    """
    derive equations for UCC, truncation based on Bernoulli expansion and commutator rank

    :param residual_name: name for the variable representing the left-hand side of the residual equation
    :param rank: commutator rank
    :param T: list of cluster operators
    :param L: left operator defining the bra / projection
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param pq_graph_options: options dictionary for pq_graph
    """

    if not spin_block:
        raise Exception("spin-orbital cc residual equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)

    pq.set_unitary_cc(True)

    # set bra
    pq.set_left_operators(L)

    # add similarity-transformed Hamiltonian
    ham_terms = [['f'], ['v']]

    pq.add_operator_product(1.0, ['f'])
    for myT in T:
        pq.add_commutator(1.0, ['f'], [myT])

    pq.add_bernoulli_operator(1.0, ['v'], T, rank)

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        block_by_spin(pq, residual_name, L + T + ham_terms, eqs)
    else:
        eqs[residual_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {residual_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # optimize the graph
    graph.optimize()

    # initialization statements
    generated_code_string = f"""def {function_name}(self):"""

    generated_code_string += function_initialization_string()

    # pq graph output
    generated_code_string += graph_code(graph)

    # Return statement

    # This regex looks for digit, optionally followed by '_Np'
    match = re.search(r'(\d+)(?:_(\d+)p)?$', residual_name)
            
    if not match:
        # Handles pure strings with no numbers (e.g., 'cc_energy', 'cc_residual')
        generated_code_string += f"\n    return {residual_name}\n"
    else:
        # Group 1 is guaranteed to be the fermion order (e.g., '2' from 'r2_1p')
        order = int(match.group(1))
        
        # Group 2 is the photon order if it exists (e.g., '1' from 'r2_1p')
        nph_suffix = f"{match.group(2)}p" if match.group(2) else None
    
        # Construct base_name (e.g., '1', '2_1p', '0_1p')
        base_name = f"{order}_{nph_suffix}" if nph_suffix else str(order)
   
        # Safely get the spins for this exact order
        spins = SPIN_MAP['EE'].get(order, [''])
        
        # Generate individual spin channel assignments
        assignments = []
        for spin in spins:
            var_name = f"{residual_name}_{spin}" if spin else residual_name
            assignments.append(f"    residual['{base_name}']['{spin}'] = {var_name}")
    
        assignments_str = "\n".join(assignments)

        generated_code_string += \
f"""
    residual = {{}}
    residual['{base_name}'] = {{}}
{assignments_str}
    return residual
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def uccsd_singles_residual(order, 
    residual_name, 
    L,
    function_name,
    indices = None,
    spin_block = True, 
    write_function = False,
    pq_graph_options = None):

    """
    derive equations for UCCSD singles residual, truncation based on perturbation order

    :param order: the order in perturbation theory used to truncate the BCH expansion
    :param residual_name: name for the variable representing the left-hand side of the residual equation
    :param L: left operator defining the bra / projection
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param pq_graph_options: options dictionary for pq_graph
    """

    if not spin_block:
        raise Exception("spin-orbital uccsd singles residual equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)

    pq.set_unitary_cc(True)

    # set bra
    pq.set_left_operators(L)

    # up to 2nd order

    if order > 0:
        pq.add_operator_product(1.0, ['f']) # 0

    if order > 1:
        pq.add_operator_product(1.0, ['v']) # 1
        pq.add_commutator(1.0, ['f'],['t2']) # 1

    if order > 2:
        pq.add_commutator(1.0, ['f'],['t1']) # 2
        pq.add_commutator(1.0, ['v'],['t2']) # 2
        pq.add_double_commutator(0.5, ['f'],['t2'],['t2']) # 2

    if order > 3:
        raise Exception("uccsd singles residual implemented only up to 3rd order")

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        T = ['t1', 't2']
        block_by_spin(pq, residual_name, L + T + ['f'] + ['v'], eqs)
    else:
        eqs[residual_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {residual_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # optimize the graph
    graph.optimize()

    # initialization statements
    generated_code_string = f"""def {function_name}(self):"""

    generated_code_string += function_initialization_string()

    # pq graph output
    generated_code_string += graph_code(graph)

    # return statement
    base_name = '1'
    # check for photons
    for part in residual_name.split('_'):
        if part.endswith('p') and part[:-1].isdigit():
            base_name += '_' + part[:-1] + 'p'
            break
    generated_code_string += \
f"""
    residual = {{}}
    residual['{base_name}'] = {{}}
    residual['{base_name}']['aa'] = {residual_name}_aa
    residual['{base_name}']['bb'] = {residual_name}_bb
    return residual
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def uccsd_doubles_residual(order, 
    residual_name,
    L,
    function_name,
    indices = None,
    spin_block = True,
    write_function = False,
    pq_graph_options = None):

    """
    derive equations for UCCSD doubles residual, truncation based on perturbation order

    :param order: the order in perturbation theory used to truncate the BCH expansion
    :param residual_name: name for the variable representing the left-hand side of the residual equation
    :param L: left operator defining the bra / projection
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param pq_graph_options: options dictionary for pq_graph
    """

    if not spin_block:
        raise Exception("spin-orbital uccsd doubles residual equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)

    pq.set_unitary_cc(True)

    # set bra
    pq.set_left_operators(L)

    # up to 3rd order

    pq.add_operator_product(1.0, ['f']) # 0

    if order > 0:
        pq.add_operator_product(1.0, ['v']) # 1
        pq.add_commutator(1.0, ['f'],['t2']) # 1

    if order > 1:
        pq.add_commutator(1.0, ['f'],['t1']) # 2
        pq.add_commutator(1.0, ['v'],['t2']) # 2
        pq.add_double_commutator(0.5, ['f'],['t2'],['t2']) # 2

    if order > 2:
        pq.add_commutator(1.0, ['v'],['t1']) # 3
        pq.add_double_commutator(0.5, ['f'],['t1'],['t2']) # 3
        pq.add_double_commutator(0.5, ['f'],['t2'],['t1']) # 3
        pq.add_double_commutator(0.5, ['v'],['t2'],['t2']) # 3
        pq.add_triple_commutator(1.0 / 6.0, ['f'],['t2'],['t2'],['t2']) # 3

    if order > 3:
        raise Exception("uccsd doubles residual implemented only up to 3rd order")

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        T = ['t1', 't2']
        block_by_spin(pq, residual_name, L + T + ['f'] + ['v'], eqs)
    else:
        eqs[residual_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {residual_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # optimize the graph
    graph.optimize()

    # initialization statements 
    generated_code_string = f"""def {function_name}(self):""" 

    generated_code_string += function_initialization_string()
    
    # pq graph output
    generated_code_string += graph_code(graph)
        
    # return statement
    base_name = '2' 
    # check for photons
    for part in residual_name.split('_'):
        if part.endswith('p') and part[:-1].isdigit():
            base_name += '_' + part[:-1] + 'p'
            break
    generated_code_string += \
f"""
    residual = {{}}
    residual['{base_name}'] = {{}}
    residual['{base_name}']['aaaa'] = {residual_name}_aaaa
    residual['{base_name}']['abab'] = {residual_name}_abab
    residual['{base_name}']['bbbb'] = {residual_name}_bbbb
    return residual
"""
    
    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def uccsd_energy(order,
    energy_name,
    function_name,
    spin_block = True,
    write_function = False,
    pq_graph_options = None):

    """
    derive equations for UCCSD energy, truncation based on perturbation order

    :param order: the order in perturbation theory used to truncate the BCH expansion
    :param energy_name: name for the variable representing the energy
    :param function_name: name for the python function
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param pq_graph_options: options dictionary for pq_graph
    """

    if not spin_block:
        raise Exception("spin-orbital uccsd energy equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)

    pq.set_unitary_cc(True)

    # up to 4th-order

    pq.add_operator_product(1.0, ['f']) # 0

    if order > 0:
        pq.add_operator_product(1.0, ['v']) # 1
        pq.add_commutator(1.0, ['f'],['t2']) # 1

    if order > 1:
        pq.add_commutator(1.0, ['f'],['t1']) # 2
        pq.add_commutator(1.0, ['v'],['t2']) # 2
        pq.add_double_commutator(0.5, ['f'],['t2'],['t2']) # 2

    if order > 2:
        pq.add_commutator(1.0, ['v'],['t1']) # 3
        pq.add_double_commutator(0.5, ['f'],['t1'],['t2']) # 3
        pq.add_double_commutator(0.5, ['f'],['t2'],['t1']) # 3
        pq.add_double_commutator(0.5, ['v'],['t2'],['t2']) # 3
        pq.add_triple_commutator(1.0 / 6.0, ['f'],['t2'],['t2'],['t2']) # 3

    if order > 3:
        pq.add_double_commutator(0.5, ['f'],['t1'],['t1']) # 4
        pq.add_double_commutator(0.5, ['v'],['t1'],['t2']) # 4
        pq.add_double_commutator(0.5, ['v'],['t2'],['t1']) # 4
        pq.add_triple_commutator(1.0 / 6.0, ['f'],['t1'],['t2'],['t2']) # 4
        pq.add_triple_commutator(1.0 / 6.0, ['f'],['t2'],['t1'],['t2']) # 4
        pq.add_triple_commutator(1.0 / 6.0, ['f'],['t2'],['t2'],['t1']) # 4
        pq.add_triple_commutator(1.0 / 6.0, ['v'],['t2'],['t2'],['t2']) # 4
        pq.add_quadruple_commutator(1.0 / 24.0, ['f'],['t2'],['t2'],['t2'],['t2']) # 4

    if order > 4:
        raise Exception("uccsd energy implemented only up to 4th order")

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        T = ['t1', 't2']
        block_by_spin(pq, energy_name, T + ['f'] + ['v'], eqs)
    else:
        eqs[energy_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {energy_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        graph.add(eq, proj_eqname)

    # optimize the graph
    graph.optimize()

    # initialization statements 
    generated_code_string = f"""def {function_name}(self):"""

    generated_code_string += function_initialization_string()

    # pq graph output
    generated_code_string += graph_code(graph)
        
    # return statement
    generated_code_string += f"    return {energy_name}"
    
    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def cc3_triples_residual(residual_name,
    L,
    function_name,
    spin_block = True,
    indices = None,
    write_function = False,
    pq_graph_options = None):

    """
    derive equations for the CC3 triples residual

    :param residual_name: name for the variable representing the left-hand side of the residual equation
    :param L: left operator defining the bra / projection
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param pq_graph_options: options dictionary for pq_graph
    """

    if not spin_block:
        raise Exception("spin-orbital cc3 triples residual equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)

    # set bra
    pq.set_left_operators(L)

    pq.add_st_operator(1.0,['f'],['t1','t2','t3'])
    pq.add_st_operator(1.0,['v'],['t1'])
    
    # g
    pq.add_operator_product(1.0,['v'])
    
    # [g, T2]
    pq.add_commutator(1.0,['v'],['t2'])
    
    # [[g, T1], T2]] + [[g, T2], T1]]
    pq.add_double_commutator( 1.0, ['v'],['t1'],['t2'])
    
    # triple commutators
    
    # [[[g, T1, T1], T2] + [[[g, T1, T2], T1] + [[[g, T2, T1], T1]
    pq.add_triple_commutator( 1.0/2.0, ['v'],['t1'],['t1'],['t2'])
    
    # [[[[g, T1], T1], T1], T2] + three others
    pq.add_quadruple_commutator( 1.0/6.0, ['v'],['t1'],['t1'],['t1'],['t2'])

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        block_by_spin(pq, residual_name, L + ['t1', 't2', 't3'] + ['f'] + ['v'], eqs)
    else:
        eqs[residual_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {residual_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # optimize the graph
    graph.optimize()

    # initialization statements 
    generated_code_string = f"""def {function_name}(self):"""

    generated_code_string += function_initialization_string()

    # pq graph output
    generated_code_string += graph_code(graph)
        
    # return statement
    base_name = '3'
    # check for photons
    for part in residual_name.split('_'):
        if part.endswith('p') and part[:-1].isdigit():
            base_name += '_' + part[:-1] + 'p'
            break
    generated_code_string += \
f"""
    residual = {{}}
    residual['{base_name}'] = {{}}
    residual['{base_name}']['aaaaaa'] = {residual_name}_aaaaaa
    residual['{base_name}']['aabaab'] = {residual_name}_aabaab
    residual['{base_name}']['abbabb'] = {residual_name}_abbabb
    residual['{base_name}']['bbbbbb'] = {residual_name}_bbbbbb
    return residual
"""
    
    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def lambda_cc_residual(residual_name,
    T,
    L,
    R, 
    function_name, 
    indices = None,
    spin_block = True, 
    write_function = False,
    is_qed = False,
    pq_graph_options = None):

    """
    derive equations for lambda CC residual

    :param residual_name: name for the variable representing the left-hand side of the residual equation
    :param T: list of cluster operators
    :param L: list of lambda amplitudes
    :param R: list of excitation operator defining the projection
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param is_qed: include qed-cc terms? 
    :param pq_graph_options: options dictionary for pq_graph
    """

    if not spin_block:
        raise Exception("spin-orbital ccsd lambda equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)

    ham_terms = [['f'], ['v']]
    if is_qed:
        ham_terms.append(['w0'])
        ham_terms.append(['d+'])
        ham_terms.append(['d-'])

    #  <0| e(-T) H R e(T)|0>
    
    pq.set_left_operators([['1']])
    pq.set_right_operators([['1']])
    
    pq.add_st_operator(1.0,['f'] + R,T)
    pq.add_st_operator(1.0,['v'] + R,T)
    
    if is_qed:
        pq.add_st_operator( 1.0, ['w0'] + R, T)
        pq.add_st_operator(-1.0, ['d+'] + R, T)
        pq.add_st_operator(-1.0, ['d-'] + R, T)

        pq.add_st_operator(-1.0, ['ON', 'B+'] + R, T) # nuclear part of bilinear coupling
        pq.add_st_operator(-1.0, ['ON', 'B-'] + R, T) # nuclear part of bilinear coupling

    # <0| L e(-T) [H,R] e(T)|0>
    
    pq.set_left_operators(L)
    pq.set_right_operators([['1']])
    
    pq.add_st_operator( 1.0,['f'] + R,T)
    pq.add_st_operator( 1.0,['v'] + R,T)
    
    pq.add_st_operator(-1.0,R + ['f'],T)
    pq.add_st_operator(-1.0,R + ['v'],T)
    
    if is_qed:
        pq.add_st_operator( 1.0, ['w0'] + R, T)
        pq.add_st_operator(-1.0, ['d+'] + R, T)
        pq.add_st_operator(-1.0, ['d-'] + R, T)

        pq.add_st_operator(-1.0, ['ON', 'B+'] + R, T) # nuclear part of bilinear coupling
        pq.add_st_operator(-1.0, ['ON', 'B-'] + R, T) # nuclear part of bilinear coupling

        pq.add_st_operator(-1.0, R + ['w0'], T)
        pq.add_st_operator( 1.0, R + ['d+'], T)
        pq.add_st_operator( 1.0, R + ['d-'], T)

        pq.add_st_operator( 1.0, R + ['ON', 'B+'], T) # nuclear part of bilinear coupling
        pq.add_st_operator( 1.0, R + ['ON', 'B-'], T) # nuclear part of bilinear coupling

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        block_by_spin(pq, residual_name, L + T + ham_terms + [R], eqs)
    else:
        eqs[residual_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {residual_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # optimize the graph
    graph.optimize()

    # initialization statements 
    generated_code_string = f"""def {function_name}(self):"""

    generated_code_string += function_initialization_string(is_qed = is_qed)

    # pq graph output
    generated_code_string += graph_code(graph)

    # Return statement

    # This regex looks for digit, optionally followed by '_Np'
    match = re.search(r'(\d+)(?:_(\d+)p)?$', residual_name)
    
    if not match:
        # Handles pure strings with no numbers (e.g., 'cc_energy', 'cc_residual')
        generated_code_string += f"\n    return {residual_name}\n"
    else:
        # Group 1 is guaranteed to be the fermion order (e.g., '2' from 'r2_1p')
        order = int(match.group(1))
        
        # Group 2 is the photon order if it exists (e.g., '1' from 'r2_1p')
        nph_suffix = f"{match.group(2)}p" if match.group(2) else None
    
        # Construct base_name (e.g., '1', '2_1p', '0_1p')
        base_name = f"{order}_{nph_suffix}" if nph_suffix else str(order)
        
        # Safely get the spins for this exact order
        spins = SPIN_MAP['EE'].get(order, [''])

        # Generate individual spin channel assignments
        assignments = []
        for spin in spins:
            var_name = f"{residual_name}_{spin}" if spin else residual_name
            assignments.append(f"    residual['{base_name}']['{spin}'] = {var_name}")
    
        assignments_str = "\n".join(assignments)

        generated_code_string += \
f"""    
    residual = {{}}
    residual['{base_name}'] = {{}}
{assignments_str}
    return residual
"""        

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def lambda_cc_pseudoenergy(energy_name,
    L,
    R,
    function_name,
    spin_block = True,
    write_function = False,
    is_qed = False,
    pq_graph_options = None):

    """
    derive equations for lambda CC pseudoenergy

    :param name: name for the variable representing the pseudoenergy
    :param T: list of cluster operators
    :param L: list of lambda amplitudes
    :param R: excitation operator defining the projection
    :param function_name: name for the python function
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param is_qed: include qed-cc terms? 
    :param pq_graph_options: options dictionary for pq_graph
    """

    if not spin_block:
        raise Exception("spin-orbital ccsd lambda equations not implemented")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)

    ham_terms = [['f'], ['v']]
    if is_qed:
        ham_terms.append(['w0'])
        ham_terms.append(['d+'])
        ham_terms.append(['d-'])

    # set bra
    pq.set_left_operators(L)

    # set ket
    pq.set_right_operators(R)

    # bare Hamiltonian
    pq.add_operator_product(1.0, ['f'])
    pq.add_operator_product(1.0, ['v'])

    if is_qed:
        pq.add_operator_product( 1.0, ['w0'])
        pq.add_operator_product(-1.0, ['d+'])
        pq.add_operator_product(-1.0, ['d-'])
    
        pq.add_operator_product(-1.0, ['ON', 'B+']) # nuclear part of bilinear coupling
        pq.add_operator_product(-1.0, ['ON', 'B-']) # nuclear part of bilinear coupling

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        block_by_spin(pq, energy_name, L + R + ham_terms, eqs)
    else:
        eqs[sigma_eqname] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {sigma_eqname}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        graph.add(eq, proj_eqname)

    # optimize the graph
    graph.optimize()

    # initialization statements 
    generated_code_string = f"""def {function_name}(self):"""         

    generated_code_string += function_initialization_string(is_qed = is_qed)
        
    # pq graph output
    generated_code_string += graph_code(graph)
            
    # return statement
    generated_code_string += f"    return {energy_name}"

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def cc_response_terms(term_name, 
    T,
    L,
    proj_ops,
    function_name,
    term_type = 'xi',
    Ra = [],
    Rb = [],
    indices = None,
    is_qed = False,
    operator_type = 'EE',
    spin_block = True,
    write_function = False,
    pq_graph_options = None):

    """
    derive equations for CC response theory. either

        xi_mu = <0|proj_ops Vbar |0> 

    or

        eta_nu = <0|(1+Lambda)[Vbar, proj_ops]|0> 

    or
        hessian = <0|(1+Lambda)[[Hbar, tau_mu], tau_n]|0> x(1)_mu y(1)_nu
    
    :param term_name: name for the variable representing xi, eta, or hessian contribution
    :param T: list of cluster operators
    :param L: list of left-hand operators (ground-state lambda)
    :param proj_ops: a list of projection operators
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param is_qed: include qed-cc terms? 
    :param term_type: xi, eta, or the hessian term
    :param Ra: response amplitudes for perturbation a, term_type = 'hessian' only
    :param Rb: response amplitudes for perturbation b, term_type = 'hessian' only
    :param operator_type: operator type for EE/IP/EA/DIP/DEA
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param pq_graph_options: options dictionary for pq_graph
    """ 

    if not spin_block:
        raise Exception("spin-orbital cc response equations not implemented")

    if operator_type != 'EE':
        raise Exception("cc response equations are only implemented for EE-type operators")

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)
    pq.set_right_operators_type(operator_type)
    pq.set_left_operators_type(operator_type)

    # use 'h' as the perturbing operator
    ham_terms = [['h']]

    if term_type == 'xi':
        #  xi_ai = <0|i*a e(-T) V e(T)|0>
        pq.set_left_operators([proj_ops])
        pq.set_right_operators([['1']])
        pq.add_st_operator(1.0, ['h'], T)
    elif term_type == 'eta':
        #  eta_ai = <0| e(-T) V a*i e(T)|0>
        pq.set_left_operators([['1']])
        pq.set_right_operators([['1']])
        pq.add_st_operator(1.0,['h'] + proj_ops, T)

        # eta_ai += <0| L e(-T) [V, a*i] e(T)|0>
        pq.set_left_operators(L)
        pq.add_st_operator( 1.0, ['h'] + proj_ops, T)
        pq.add_st_operator(-1.0, proj_ops + ['h'], T) 

    elif term_type == 'hessian':

        #[[H,x],y] = Hxy - xHy -yHx + yxH
        pq.set_right_operators([['1']])
        pq.set_left_operators(L)

        ham_terms = [['f'], ['v']]
        if is_qed:
            ham_terms.append(['w0'])
            ham_terms.append(['d+'])
            ham_terms.append(['d-'])
            ham_terms.append(['ON', 'B+']) # nuclear part of bilinear coupling
            ham_terms.append(['ON', 'B-']) # nuclear part of bilinear coupling
            
        # the bilinear coupling enters H with a minus sign, as in the residual, lambda, and sigma equations
        ham_sign = {'d+': -1.0, 'd-': -1.0, 'ON': -1.0}

        for term in ham_terms:
            h = term[0]
            s = ham_sign.get(h, 1.0)
            for x in Ra:
                for y in Rb:
                    pq.add_st_operator( s, [h, x, y], T)
                    pq.add_st_operator( s, [h, x, y], T)
                    pq.add_st_operator( s, [h, x, y], T)
                    pq.add_st_operator( s, [h, x, y], T)
        
                    pq.add_st_operator(-s, [x, h, y], T)
                    pq.add_st_operator(-s, [x, h, y], T)
                    pq.add_st_operator(-s, [x, h, y], T)
                    pq.add_st_operator(-s, [x, h, y], T)
        
                    pq.add_st_operator(-s, [y, h, x], T)
                    pq.add_st_operator(-s, [y, h, x], T)
                    pq.add_st_operator(-s, [y, h, x], T)
                    pq.add_st_operator(-s, [y, h, x], T)
        
                    pq.add_st_operator( s,[y, x, h], T)
                    pq.add_st_operator( s,[y, x, h], T)
                    pq.add_st_operator( s,[y, x, h], T)
                    pq.add_st_operator( s,[y, x, h], T)
                pass
    else:
        raise Exception("invalid term_type in cc_response_terms")

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        block_by_spin(pq, term_name, T + ham_terms + [proj_ops], eqs, operator_type = operator_type)
    else:
        eqs[term_name] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {term_name}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    # besides r and l amplitudes, the x amplitudes and the perturbation (h) change between
    # calls (one per component)
    graph = configure_graph(pq_graph_options, varying = ['r', 'l', 'x', 'h'])

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # optimize the graph
    graph.optimize()

    # initialization statements 
    generated_code_string = f"def {function_name}(self):"
    generated_code_string += function_initialization_string(extra_class = "cc", is_qed = is_qed)

    # perturbing operator:
    generated_code_string += \
f"""
    h = {{}}
    h['aa_oo'] = self.h_aa[oa, oa]
    h['aa_ov'] = self.h_aa[oa, va]
    h['aa_vo'] = self.h_aa[va, oa]
    h['aa_vv'] = self.h_aa[va, va]
    h['bb_oo'] = self.h_bb[ob, ob]
    h['bb_ov'] = self.h_bb[ob, vb]
    h['bb_vo'] = self.h_bb[vb, ob]
    h['bb_vv'] = self.h_bb[vb, vb]
"""
    if term_type == 'hessian':
        generated_code_string += \
f"""
    # positive-frequency response vectors

    # r0 is special because it is a scalar
    r0_dict = self.R.get('0', {{}})
    r0_val = r0_dict.get('', 0.0)

    # Unwrap numpy array/scalar to a raw float if necessary
    r0 = r0_val.item() if hasattr(r0_val, 'item') else r0_val

    r1 = dict(self.R.get('1', {{}}))
    r2 = dict(self.R.get('2', {{}}))
    r3 = dict(self.R.get('3', {{}}))
    r4 = dict(self.R.get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    r0_1p_dict = self.R.get('0_1p', {{}})
    r0_1p_val = r0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_1p = r0_1p_val.item() if hasattr(r0_1p_val, 'item') else r0_1p_val

    r1_1p = dict(self.R.get('1_1p', {{}}))
    r2_1p = dict(self.R.get('2_1p', {{}}))
    r3_1p = dict(self.R.get('3_1p', {{}}))
    r4_1p = dict(self.R.get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    r0_2p_dict = self.R.get('0_2p', {{}})
    r0_2p_val = r0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_2p = r0_2p_val.item() if hasattr(r0_2p_val, 'item') else r0_2p_val

    r1_2p = dict(self.R.get('1_2p', {{}}))
    r2_2p = dict(self.R.get('2_2p', {{}}))
    r3_2p = dict(self.R.get('3_2p', {{}}))
    r4_2p = dict(self.R.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    r0_3p_dict = self.R.get('0_3p', {{}})
    r0_3p_val = r0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_3p = r0_3p_val.item() if hasattr(r0_3p_val, 'item') else r0_3p_val

    r1_3p = dict(self.R.get('1_3p', {{}}))
    r2_3p = dict(self.R.get('2_3p', {{}}))
    r3_3p = dict(self.R.get('3_3p', {{}}))
    r4_3p = dict(self.R.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    r0_4p_dict = self.R.get('0_4p', {{}})
    r0_4p_val = r0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_4p = r0_4p_val.item() if hasattr(r0_4p_val, 'item') else r0_4p_val

    r1_4p = dict(self.R.get('1_4p', {{}}))
    r2_4p = dict(self.R.get('2_4p', {{}}))
    r3_4p = dict(self.R.get('3_4p', {{}}))
    r4_4p = dict(self.R.get('4_4p', {{}}))

    # negative-frequency response vectors

    # x0 is special because it is a scalar
    x0_dict = self.R_neg.get('0', {{}})
    x0_val = x0_dict.get('', 0.0)

    # Unwrap numpy array/scalar to a raw float if necessary
    x0 = x0_val.item() if hasattr(x0_val, 'item') else x0_val

    x1 = dict(self.R_neg.get('1', {{}}))
    x2 = dict(self.R_neg.get('2', {{}}))
    x3 = dict(self.R_neg.get('3', {{}}))
    x4 = dict(self.R_neg.get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    x0_1p_dict = self.R_neg.get('0_1p', {{}})
    x0_1p_val = x0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    x0_1p = x0_1p_val.item() if hasattr(x0_1p_val, 'item') else x0_1p_val

    x1_1p = dict(self.R_neg.get('1_1p', {{}}))
    x2_1p = dict(self.R_neg.get('2_1p', {{}}))
    x3_1p = dict(self.R_neg.get('3_1p', {{}}))
    x4_1p = dict(self.R_neg.get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    x0_2p_dict = self.R_neg.get('0_2p', {{}})
    x0_2p_val = x0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    x0_2p = x0_2p_val.item() if hasattr(x0_2p_val, 'item') else x0_2p_val

    x1_2p = dict(self.R_neg.get('1_2p', {{}}))
    x2_2p = dict(self.R_neg.get('2_2p', {{}}))
    x3_2p = dict(self.R_neg.get('3_2p', {{}}))
    x4_2p = dict(self.R_neg.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    x0_3p_dict = self.R_neg.get('0_3p', {{}})
    x0_3p_val = x0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    x0_3p = x0_3p_val.item() if hasattr(x0_3p_val, 'item') else x0_3p_val

    x1_3p = dict(self.R_neg.get('1_3p', {{}}))
    x2_3p = dict(self.R_neg.get('2_3p', {{}}))
    x3_3p = dict(self.R_neg.get('3_3p', {{}}))
    x4_3p = dict(self.R_neg.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    x0_4p_dict = self.R_neg.get('0_4p', {{}})
    x0_4p_val = x0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    x0_4p = x0_4p_val.item() if hasattr(x0_4p_val, 'item') else x0_4p_val

    x1_4p = dict(self.R_neg.get('1_4p', {{}}))
    x2_4p = dict(self.R_neg.get('2_4p', {{}}))
    x3_4p = dict(self.R_neg.get('3_4p', {{}}))
    x4_4p = dict(self.R_neg.get('4_4p', {{}}))
"""

    # pq graph output
    generated_code_string += graph_code(graph)
        
    # Return statement
    # This regex looks for digit, optionally followed by '_Np'
    match = re.search(r'(\d+)(?:_(\d+)p)?$', term_name)
            
    if not match:
        # Handles pure strings with no numbers (e.g., 'cc_energy', 'cc_residual') ... although this shouldn't happen in EOM
        generated_code_string += f"\n    return {term_name}\n"
    else:
        # Group 1 is guaranteed to be the fermion order (e.g., '2' from 'r2_1p')
        order = int(match.group(1))
        
        # Group 2 is the photon order if it exists (e.g., '1' from 'r2_1p')
        nph_suffix = f"{match.group(2)}p" if match.group(2) else None

        # Construct base_name (e.g., '1', '2_1p', '0_1p')
        base_name = f"{order}_{nph_suffix}" if nph_suffix else str(order)

        # Safely get the spins for this exact order
        spins = SPIN_MAP[operator_type].get(order, [''])

        # Generate individual spin channel assignments
        assignments = []
        for spin in spins:
            var_name = f"{term_name}_{spin}" if spin else term_name
            assignments.append(f"    term['{base_name}']['{spin}'] = {var_name}")

        assignments_str = "\n".join(assignments)

        generated_code_string += \
f"""
    term = {{}}
    term['{base_name}'] = {{}}
{assignments_str}
    return term
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def eomcc_sigma(sigma_name, 
    T,
    L,
    R, 
    function_name,
    indices = None,
    operator_type = 'EE',
    spin_block = True,
    is_qed = False,
    write_function = False,
    pq_graph_options = None):

    """
    derive equations for left/right EOMCC sigma equations
    
    :param sigma_name: name for the variable representing the left/right EOMCC sigma vector
    :param T: list of cluster operators
    :param L: list of left-hand operators
    :param R: list of right-hand operators
    :param function_name: name for the python function
    :param indices: canonical ordering for residual labels
    :param operator_type: operator type for EE/IP/EA/DIP/DEA
    :param spin_block: do spin block the equations?
    :param is_qed: include qed-cc terms? 
    :param write_function: do write function to disk?
    :param pq_graph_options: options dictionary for pq_graph
    """ 

    if not spin_block:
        raise Exception("spin-orbital eomcc equations not implemented")

    # right- or left-hand sigma?
    is_right = True
    if len(L) > len(R):
        is_right = False

    pq = pdaggerq.pq_helper("fermi")
    pq.set_find_paired_permutations(True)
    pq.set_right_operators_type(operator_type)
    pq.set_left_operators_type(operator_type)

    # set bra
    pq.set_left_operators(L)

    # set ket
    pq.set_right_operators(R)

    # add similarity-transformed Hamiltonian (or bare Hamiltonian if no T)
    if len(T) > 0:
        pq.add_st_operator(1.0, ['f'], T)
        pq.add_st_operator(1.0, ['v'], T)
    else:
        pq.add_operator_product(1.0, ['f'])
        pq.add_operator_product(1.0, ['v'])

    ham_terms = [['f'], ['v']]
    if is_qed:
        ham_terms.append(['w0'])
        ham_terms.append(['d+'])
        ham_terms.append(['d-'])

        pq.add_st_operator(1.0, ['w0'], T)
        pq.add_st_operator(-1.0, ['d+'], T)
        pq.add_st_operator(-1.0, ['d-'], T)

        pq.add_st_operator(-1.0, ['ON', 'B+'], T) # nuclear part of bilinear coupling
        pq.add_st_operator(-1.0, ['ON', 'B-'], T) # nuclear part of bilinear coupling

    # cleanup
    pq.simplify()

    # dictionary to store the derived equations
    eqs = {}

    # spin blocking
    if spin_block:
        block_by_spin(pq, sigma_name, L + T + R + ham_terms, eqs, operator_type = operator_type)
    else:
        eqs[sigma_eqname] = pq.clone()
        # print the fully contracted strings
        print(f"Equation {sigma_eqname}:", flush=True)
        for term in pq.strings():
            print(term, flush=True)

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    # Add equations to graph
    for proj_eqname, eq in eqs.items():
        print(f"Adding equation {proj_eqname} to the graph", flush=True)
        if indices is None:
            graph.add(eq, proj_eqname)
        else:
            graph.add(eq, proj_eqname, indices)

    # optimize the graph
    graph.optimize()

    # initialization statements 
    generated_code_string = f"def {function_name}(self):"
    generated_code_string += function_initialization_string(extra_class = "cc", is_qed = is_qed)

    # transposing left-hand amplitudes is tricky for non-EE methods
    generated_code_string += f""" \

    def transpose_left_amplitude(tensor, spaces, spin=None):
        '''
        Transposes left amplitudes by swapping creation and annihilation index blocks. 
        `spaces` is a list/tuple like ['vv', 'ooo'] or ['', 'o'].
        Optionally permutes a spin string key (e.g., 'bab' -> 'abb').
        '''
        # 1. Safely extract creation and annihilation spaces
        cr_space = spaces[0] if len(spaces) > 0 else ''
        an_space = spaces[1] if len(spaces) > 1 else ''
        
        n_cr = len(cr_space)  # Number of creation (virtual) indices
        n_an = len(an_space)  # Number of annihilation (occupied) indices
        
        # 2. Compute the dynamic permutation
        perm = tuple(range(n_cr, n_cr + n_an)) + tuple(range(0, n_cr))
        
        # 3. Guard against 0D scalars or empty permutations (e.g., L0)
        if not perm or getattr(tensor, 'ndim', 0) == 0:
            return (tensor, spin) if spin is not None else tensor
    
        # 4. Transpose tensor
        transposed_tensor = tensor.transpose(perm)
        
        # 5. Permute spin string if provided
        if spin is not None:
            transposed_spin = "".join(spin[p] for p in perm)
            return transposed_tensor, transposed_spin
            
        return transposed_tensor

    # transposing left-hand amplitudes is tricky for non-EE methods:
    L_transposed = {{}}
    
    for base_name, spin_dict in self.L.items():
        L_transposed[base_name] = {{}}
        raw_spaces = self.L_meta[base_name]['raw_spaces']
        
        for spin, tensor in spin_dict.items():
            # Use the helper function to transpose tensor and remap the spin key
            t_tensor, t_spin = transpose_left_amplitude(tensor, raw_spaces, spin=spin)
            L_transposed[base_name][t_spin] = t_tensor

    # right-hand eom amplitudes

    # r0 is special because it is a scalar
    r0_dict = self.R.get('0', {{}})
    r0_val = r0_dict.get('', 0.0)

    # Unwrap numpy array/scalar to a raw float if necessary
    r0 = r0_val.item() if hasattr(r0_val, 'item') else r0_val

    r1 = dict(self.R.get('1', {{}}))
    r2 = dict(self.R.get('2', {{}}))
    r3 = dict(self.R.get('3', {{}}))
    r4 = dict(self.R.get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    r0_1p_dict = self.R.get('0_1p', {{}})
    r0_1p_val = r0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_1p = r0_1p_val.item() if hasattr(r0_1p_val, 'item') else r0_1p_val

    r1_1p = dict(self.R.get('1_1p', {{}}))
    r2_1p = dict(self.R.get('2_1p', {{}}))
    r3_1p = dict(self.R.get('3_1p', {{}}))
    r4_1p = dict(self.R.get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    r0_2p_dict = self.R.get('0_2p', {{}})
    r0_2p_val = r0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_2p = r0_2p_val.item() if hasattr(r0_2p_val, 'item') else r0_2p_val

    r1_2p = dict(self.R.get('1_2p', {{}}))
    r2_2p = dict(self.R.get('2_2p', {{}}))
    r3_2p = dict(self.R.get('3_2p', {{}}))
    r4_2p = dict(self.R.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    r0_3p_dict = self.R.get('0_3p', {{}})
    r0_3p_val = r0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_3p = r0_3p_val.item() if hasattr(r0_3p_val, 'item') else r0_3p_val

    r1_3p = dict(self.R.get('1_3p', {{}}))
    r2_3p = dict(self.R.get('2_3p', {{}}))
    r3_3p = dict(self.R.get('3_3p', {{}}))
    r4_3p = dict(self.R.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    r0_4p_dict = self.R.get('0_4p', {{}})
    r0_4p_val = r0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_4p = r0_4p_val.item() if hasattr(r0_4p_val, 'item') else r0_4p_val

    r1_4p = dict(self.R.get('1_4p', {{}}))
    r2_4p = dict(self.R.get('2_4p', {{}}))
    r3_4p = dict(self.R.get('3_4p', {{}}))
    r4_4p = dict(self.R.get('4_4p', {{}}))

    # left-hand eom amplitudes

    # l0 is special because it is a scalar
    l0_dict = self.L.get('0', {{}})
    l0_val = l0_dict.get('', 0.0)

    # Unwrap numpy array/scalar to a raw float if necessary
    l0 = l0_val.item() if hasattr(l0_val, 'item') else l0_val
    
    l1 = dict(L_transposed.get('1', {{}}))
    l2 = dict(L_transposed.get('2', {{}}))
    l3 = dict(L_transposed.get('3', {{}}))
    l4 = dict(L_transposed.get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    l0_1p_dict = self.L.get('0_1p', {{}})
    l0_1p_val = l0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_1p = l0_1p_val.item() if hasattr(l0_1p_val, 'item') else l0_1p_val

    l1_1p = dict(L_transposed.get('1_1p', {{}}))
    l2_1p = dict(L_transposed.get('2_1p', {{}}))
    l3_1p = dict(L_transposed.get('3_1p', {{}}))
    l4_1p = dict(L_transposed.get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    l0_2p_dict = self.L.get('0_2p', {{}})
    l0_2p_val = l0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_2p = l0_2p_val.item() if hasattr(l0_2p_val, 'item') else l0_2p_val

    l1_2p = dict(L_transposed.get('1_2p', {{}}))
    l2_2p = dict(L_transposed.get('2_2p', {{}}))
    l3_2p = dict(L_transposed.get('3_2p', {{}}))
    l4_2p = dict(L_transposed.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    l0_3p_dict = self.L.get('0_3p', {{}})
    l0_3p_val = l0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_3p = l0_3p_val.item() if hasattr(l0_3p_val, 'item') else l0_3p_val

    l1_3p = dict(L_transposed.get('1_3p', {{}}))
    l2_3p = dict(L_transposed.get('2_3p', {{}}))
    l3_3p = dict(L_transposed.get('3_3p', {{}}))
    l4_3p = dict(L_transposed.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    l0_4p_dict = self.L.get('0_4p', {{}})
    l0_4p_val = l0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_4p = l0_4p_val.item() if hasattr(l0_4p_val, 'item') else l0_4p_val

    l1_4p = dict(L_transposed.get('1_4p', {{}}))
    l2_4p = dict(L_transposed.get('2_4p', {{}}))
    l3_4p = dict(L_transposed.get('3_4p', {{}}))
    l4_4p = dict(L_transposed.get('4_4p', {{}}))
"""

    # pq graph output
    generated_code_string += graph_code(graph)
        
    # Return statement
    # This regex looks for digit, optionally followed by '_Np'
    match = re.search(r'(\d+)(?:_(\d+)p)?$', sigma_name)
            
    if not match:
        # Handles pure strings with no numbers (e.g., 'cc_energy', 'cc_residual') ... although this shouldn't happen in EOM
        generated_code_string += f"\n    return {sigma_name}\n"
    else:
        # Group 1 is guaranteed to be the fermion order (e.g., '2' from 'r2_1p')
        order = int(match.group(1))
        
        # Group 2 is the photon order if it exists (e.g., '1' from 'r2_1p')
        nph_suffix = f"{match.group(2)}p" if match.group(2) else None

        # Construct base_name (e.g., '1', '2_1p', '0_1p')
        base_name = f"{order}_{nph_suffix}" if nph_suffix else str(order)

        # Safely get the spins for this exact order
        spins = SPIN_MAP[operator_type].get(order, [''])

        # Generate individual spin channel assignments
        assignments = []
        for spin in spins:
            var_name = f"{sigma_name}_{spin}" if spin else sigma_name
            assignments.append(f"    sigma['{base_name}']['{spin}'] = {var_name}")

        assignments_str = "\n".join(assignments)

        generated_code_string += \
f"""
    sigma = {{}}
    sigma['{base_name}'] = {{}}
{assignments_str}
    return sigma
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    pq.clear()

    del pq

    return generated_code_string

def eomcc_density_matrix(ret_name, 
    T,
    L,
    R, 
    function_name,
    spin_block = True,
    write_function = False,
    operator_type = 'EE',
    is_qed = False,
    pq_graph_options = None):

    """
    derive equations for EOMCC (transition)density matrix equations
    
    :param ret_name: name for the variable representing the density matrix
    :param T: list of cluster operators
    :param L: list of left-hand operators
    :param R: list of right-hand operators
    :param function_name: name for the python function
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param operator_type: EE, IP, EA, etc.
    :param is_qed: include qed-cc terms? 
    :param pq_graph_options: options dictionary for pq_graph
    """ 

    if not spin_block:
        raise Exception("spin-orbital eomcc equations not implemented")

    blocks = {
        'oo' : ('e1(i,j)', ['i', 'j']),
        'ov' : ('e1(i,a)', ['i', 'a']),
        'vo' : ('e1(a,i)', ['a', 'i']),
        'vv' : ('e1(a,b)', ['a', 'b']),
    }

    # initialization statements 
    generated_code_string = \
f"""
def {function_name}(self, left_state, right_state):
    # right-hand eom amplitudes

    # r0 is special because it is a scalar
    r0_dict = self.R[right_state].get('0', {{}})
    r0_val = r0_dict.get('', 0.0)

    # Unwrap numpy array/scalar to a raw float if necessary
    r0 = r0_val.item() if hasattr(r0_val, 'item') else r0_val

    r1 = dict(self.R[right_state].get('1', {{}}))
    r2 = dict(self.R[right_state].get('2', {{}}))
    r3 = dict(self.R[right_state].get('3', {{}}))
    r4 = dict(self.R[right_state].get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    r0_1p_dict = self.R[right_state].get('0_1p', {{}})
    r0_1p_val = r0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_1p = r0_1p_val.item() if hasattr(r0_1p_val, 'item') else r0_1p_val

    r1_1p = dict(self.R[right_state].get('1_1p', {{}}))
    r2_1p = dict(self.R[right_state].get('2_1p', {{}}))
    r3_1p = dict(self.R[right_state].get('3_1p', {{}}))
    r4_1p = dict(self.R[right_state].get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    r0_2p_dict = self.R[right_state].get('0_2p', {{}})
    r0_2p_val = r0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_2p = r0_2p_val.item() if hasattr(r0_2p_val, 'item') else r0_2p_val

    r1_2p = dict(self.R[right_state].get('1_2p', {{}}))
    r2_2p = dict(self.R[right_state].get('2_2p', {{}}))
    r3_2p = dict(self.R[right_state].get('3_2p', {{}}))
    r4_2p = dict(self.R[right_state].get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    r0_3p_dict = self.R[right_state].get('0_3p', {{}})
    r0_3p_val = r0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_3p = r0_3p_val.item() if hasattr(r0_3p_val, 'item') else r0_3p_val

    r1_3p = dict(self.R[right_state].get('1_3p', {{}}))
    r2_3p = dict(self.R[right_state].get('2_3p', {{}}))
    r3_3p = dict(self.R[right_state].get('3_3p', {{}}))
    r4_3p = dict(self.R[right_state].get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    r0_4p_dict = self.R[right_state].get('0_4p', {{}})
    r0_4p_val = r0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_4p = r0_4p_val.item() if hasattr(r0_4p_val, 'item') else r0_4p_val

    r1_4p = dict(self.R[right_state].get('1_4p', {{}}))
    r2_4p = dict(self.R[right_state].get('2_4p', {{}}))
    r3_4p = dict(self.R[right_state].get('3_4p', {{}}))
    r4_4p = dict(self.R[right_state].get('4_4p', {{}}))
"""

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    for block, (op, indices) in blocks.items():

        pq = pdaggerq.pq_helper("fermi")
        pq.set_find_paired_permutations(True)
        pq.set_right_operators_type(operator_type)
        pq.set_left_operators_type(operator_type)

        # set bra
        pq.set_left_operators(L)

        # set ket
        pq.set_right_operators(R)

        # add similarity-transformed density operator (or bare Hamiltonian if no T)
        if len(T) > 0:
            pq.add_st_operator(1.0, [op], T)
        else:
            pq.add_operator_product(1.0, [op])

        # cleanup
        pq.simplify()

        # dictionary to store the derived equations
        eqs = {}

        # spin blocking
        block_by_spin(pq, ret_name + "_" + block, L + T + R + [[op]], eqs)

        # Add equations to graph
        for proj_eqname, eq in eqs.items():
            print(f"Adding equation {proj_eqname} to the graph", flush=True)
            graph.add(eq, proj_eqname, indices)

        pq.clear()

        del pq

    # optimize the graph
    graph.optimize()

    generated_code_string += function_initialization_string(extra_class = "cc", is_qed = is_qed)

    # need to redefine l1/l2 because they currently point to the ccsd ones
    generated_code_string += \
f"""

    # transposing left-hand amplitudes is tricky for non-EE methods
    def transpose_left_amplitude(tensor, spaces, spin=None):
        '''
        Transposes left amplitudes by swapping creation and annihilation index blocks. 
        `spaces` is a list/tuple like ['vv', 'ooo'] or ['', 'o'].
        Optionally permutes a spin string key (e.g., 'bab' -> 'abb').
        ''' 
        # 1. Safely extract creation and annihilation spaces
        cr_space = spaces[0] if len(spaces) > 0 else ''
        an_space = spaces[1] if len(spaces) > 1 else ''
            
        n_cr = len(cr_space)  # Number of creation (virtual) indices
        n_an = len(an_space)  # Number of annihilation (occupied) indices
            
        # 2. Compute the dynamic permutation
        perm = tuple(range(n_cr, n_cr + n_an)) + tuple(range(0, n_cr))
        
        # 3. Guard against 0D scalars or empty permutations (e.g., L0)
        if not perm or getattr(tensor, 'ndim', 0) == 0:
            return (tensor, spin) if spin is not None else tensor
    
        # 4. Transpose tensor
        transposed_tensor = tensor.transpose(perm)
        
        # 5. Permute spin string if provided
        if spin is not None:
            transposed_spin = "".join(spin[p] for p in perm)
            return transposed_tensor, transposed_spin
            
        return transposed_tensor

    # transposing left-hand amplitudes is tricky for non-EE methods:
    L_transposed = {{}}
    
    for base_name, spin_dict in self.L[left_state].items():
        L_transposed[base_name] = {{}}
        raw_spaces = self.L_meta[left_state][base_name]['raw_spaces']
        
        for spin, tensor in spin_dict.items():
            # Use the helper function to transpose tensor and remap the spin key
            t_tensor, t_spin = transpose_left_amplitude(tensor, raw_spaces, spin=spin)
            L_transposed[base_name][t_spin] = t_tensor

    # left-hand eom amplitudes

    # l0 is special because it is a scalar
    l0_dict = self.L[left_state].get('0', {{}})
    l0_val = l0_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0 = l0_val.item() if hasattr(l0_val, 'item') else l0_val
   
    l1 = dict(L_transposed.get('1', {{}}))
    l2 = dict(L_transposed.get('2', {{}}))
    l3 = dict(L_transposed.get('3', {{}}))
    l4 = dict(L_transposed.get('4', {{}})) 
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    l0_1p_dict = self.L[left_state].get('0_1p', {{}})
    l0_1p_val = l0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_1p = l0_1p_val.item() if hasattr(l0_1p_val, 'item') else l0_1p_val

    l1_1p = dict(L_transposed.get('1_1p', {{}}))
    l2_1p = dict(L_transposed.get('2_1p', {{}}))
    l3_1p = dict(L_transposed.get('3_1p', {{}}))
    l4_1p = dict(L_transposed.get('4_1p', {{}}))
    
    # Photon-Coupled Amplitudes (2 Photon)
    
    # Photon creation only is special because it is a scalar
    l0_2p_dict = self.L[left_state].get('0_2p', {{}})
    l0_2p_val = l0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_2p = l0_2p_val.item() if hasattr(l0_2p_val, 'item') else l0_2p_val

    l1_2p = dict(L_transposed.get('1_2p', {{}}))
    l2_2p = dict(L_transposed.get('2_2p', {{}}))
    l3_2p = dict(L_transposed.get('3_2p', {{}}))
    l4_2p = dict(L_transposed.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    l0_3p_dict = self.L[left_state].get('0_3p', {{}})
    l0_3p_val = l0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_3p = l0_3p_val.item() if hasattr(l0_3p_val, 'item') else l0_3p_val

    l1_3p = dict(L_transposed.get('1_3p', {{}}))
    l2_3p = dict(L_transposed.get('2_3p', {{}}))
    l3_3p = dict(L_transposed.get('3_3p', {{}}))
    l4_3p = dict(L_transposed.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    l0_4p_dict = self.L[left_state].get('0_4p', {{}})
    l0_4p_val = l0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_4p = l0_4p_val.item() if hasattr(l0_4p_val, 'item') else l0_4p_val

    l1_4p = dict(L_transposed.get('1_4p', {{}}))
    l2_4p = dict(L_transposed.get('2_4p', {{}}))
    l3_4p = dict(L_transposed.get('3_4p', {{}}))
    l4_4p = dict(L_transposed.get('4_4p', {{}}))
"""

    # pq graph output
    generated_code_string += graph_code(graph)

    # return statement
    generated_code_string += \
f"""
    {ret_name} = {{}}
    {ret_name}['aa_oo'] = {ret_name}_oo_aa
    {ret_name}['aa_ov'] = {ret_name}_ov_aa
    {ret_name}['aa_vo'] = {ret_name}_vo_aa
    {ret_name}['aa_vv'] = {ret_name}_vv_aa
    {ret_name}['bb_oo'] = {ret_name}_oo_bb
    {ret_name}['bb_ov'] = {ret_name}_ov_bb
    {ret_name}['bb_vo'] = {ret_name}_vo_bb
    {ret_name}['bb_vv'] = {ret_name}_vv_bb

    return {ret_name}
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    return generated_code_string

def cc_density_matrix(ret_name, 
    T,
    L,
    function_name,
    spin_block = True,
    write_function = False,
    operator_type = 'EE',
    is_qed = False,
    pq_graph_options = None):

    """
    derive equations for EOMCC (transition)density matrix equations
    
    :param ret_name: name for the variable representing the density matrix
    :param T: list of cluster operators
    :param L: list of lambda operators
    :param function_name: name for the python function
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param is_qed: include qed-cc terms? 
    :param pq_graph_options: options dictionary for pq_graph
    """ 

    if not spin_block:
        raise Exception("spin-orbital eomcc equations not implemented")

    blocks = {
        'oo' : ('e1(i,j)', ['i', 'j']),
        'ov' : ('e1(i,a)', ['i', 'a']),
        'vo' : ('e1(a,i)', ['a', 'i']),
        'vv' : ('e1(a,b)', ['a', 'b']),
    }

    # initialization statements 
    generated_code_string = \
f"""
def {function_name}(self):
"""

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    for block, (op, indices) in blocks.items():

        pq = pdaggerq.pq_helper("fermi")
        pq.set_find_paired_permutations(True)

        # set bra
        pq.set_left_operators(L)

        # add similarity-transformed density operator (or bare Hamiltonian if no T)
        if len(T) > 0:
            pq.add_st_operator(1.0, [op], T)
        else:
            pq.add_operator_product(1.0, [op])

        # cleanup
        pq.simplify()

        # dictionary to store the derived equations
        eqs = {}

        # spin blocking
        block_by_spin(pq, ret_name + "_" + block, L + T + [[op]], eqs)

        # Add equations to graph
        for proj_eqname, eq in eqs.items():
            print(f"Adding equation {proj_eqname} to the graph", flush=True)
            graph.add(eq, proj_eqname, indices)

        pq.clear()

        del pq

    # optimize the graph
    graph.optimize()

    generated_code_string += function_initialization_string(is_qed = is_qed)

    # pq graph output
    generated_code_string += graph_code(graph)

    # return statement
    generated_code_string += \
f"""
    {ret_name} = {{}}
    {ret_name}['aa_oo'] = {ret_name}_oo_aa
    {ret_name}['aa_ov'] = {ret_name}_ov_aa
    {ret_name}['aa_vo'] = {ret_name}_vo_aa
    {ret_name}['aa_vv'] = {ret_name}_vv_aa
    {ret_name}['bb_oo'] = {ret_name}_oo_bb
    {ret_name}['bb_ov'] = {ret_name}_ov_bb
    {ret_name}['bb_vo'] = {ret_name}_vo_bb
    {ret_name}['bb_vv'] = {ret_name}_vv_bb

    return {ret_name}
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    return generated_code_string

def get_tpdm_spin_map(op_str):
    """
    Directly maps e2(p, q, r, s) = p^ q^ r s index positions to spin strings,
    correctly swapping r and s for D2(pq, rs) = <p^ q^ s r>.
    """
    raw = op_str[op_str.find("(")+1 : op_str.find(")")]
    p, q, r, s = [x.strip() for x in raw.split(",")]

    return {
        'aaaa': {p: 'a', q: 'a', s: 'a', r: 'a'},
        'bbbb': {p: 'b', q: 'b', s: 'b', r: 'b'},
        'abab': {p: 'a', q: 'b', s: 'a', r: 'b'},
    }

def cc_tpdm(ret_name, 
    T,
    L,
    function_name,
    spin_block = True,
    write_function = False,
    is_qed = False,
    pq_graph_options = None):

    """
    derive equations for EOMCC (transition)density matrix equations
    
    :param ret_name: name for the variable representing the density matrix
    :param T: list of cluster operators
    :param L: list of lambda operators
    :param function_name: name for the python function
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param is_qed: include qed-cc terms? 
    :param pq_graph_options: options dictionary for pq_graph
    """ 

    if not spin_block:
        raise Exception("spin-orbital eomcc equations not implemented")

    blocks = {
        'oooo' : ('e2(i,j,l,k)', ['i', 'j', 'k', 'l']),
        'oovo' : ('e2(i,j,k,a)', ['i', 'j', 'a', 'k']),
        'ooov' : ('e2(i,j,a,k)', ['i', 'j', 'k', 'a']),
        'ovoo' : ('e2(i,a,k,j)', ['i', 'a', 'j', 'k']),
        'vooo' : ('e2(a,i,k,j)', ['a', 'i', 'j', 'k']),
        'oovv' : ('e2(i,j,b,a)', ['i', 'j', 'a', 'b']),
        'ovvo' : ('e2(i,a,j,b)', ['i', 'a', 'b', 'j']),
        'vovo' : ('e2(a,i,j,b)', ['a', 'i', 'b', 'j']),
        'ovov' : ('e2(i,a,b,j)', ['i', 'a', 'j', 'b']),
        'voov' : ('e2(a,i,b,j)', ['a', 'i', 'j', 'b']),
        'vvoo' : ('e2(a,b,j,i)', ['a', 'b', 'i', 'j']),
        'ovvv' : ('e2(i,a,c,b)', ['i', 'a', 'b', 'c']),
        'vovv' : ('e2(a,i,c,b)', ['a', 'i', 'b', 'c']),
        'vvvo' : ('e2(a,b,i,c)', ['a', 'b', 'c', 'i']),
        'vvov' : ('e2(a,b,c,i)', ['a', 'b', 'i', 'c']),
        'vvvv' : ('e2(a,b,d,c)', ['a', 'b', 'c', 'd']),
    }

    # initialization statements 
    generated_code_string = \
f"""
def {function_name}(self):
"""

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    for block, (op, indices) in blocks.items():

        pq = pdaggerq.pq_helper("fermi")
        pq.set_find_paired_permutations(True)

        # set bra
        pq.set_left_operators(L)

        # add similarity-transformed density operator (or bare Hamiltonian if no T)
        if len(T) > 0:
            pq.add_st_operator(1.0, [op], T)
        else:
            pq.add_operator_product(1.0, [op])
        #pq.add_operator_product(1.0, [op])

        # cleanup
        pq.simplify()

        # dictionary to store the derived equations
        eqs = {}

        # spin blocking ... the other spin blocking function doesn't work here because it sorts labels
        #block_by_spin(pq, ret_name + "_" + block, L + T + [[op]], eqs)
        spin_map = get_tpdm_spin_map(op)
        for spins, label_to_spin in spin_map.items():
            spin_eqname = f"{ret_name}_{block}_{spins}"
            pq.block_by_spin(label_to_spin)
            eqs[spin_eqname] = pq.clone()

        # Add equations to graph
        for proj_eqname, eq in eqs.items():
            print(f"Adding equation {proj_eqname} to the graph", flush=True)
            graph.add(eq, proj_eqname, indices)

        pq.clear()

        del pq

    # optimize the graph
    graph.optimize()

    generated_code_string += function_initialization_string(is_qed = is_qed)

    # pq graph output
    generated_code_string += graph_code(graph)

    # return statement
    generated_code_string += \
f"""
    {ret_name} = {{}}
    {ret_name}['aaaa_oooo'] = {ret_name}_oooo_aaaa
    {ret_name}['aaaa_ooov'] = {ret_name}_ooov_aaaa
    {ret_name}['aaaa_oovo'] = {ret_name}_oovo_aaaa
    {ret_name}['aaaa_ovoo'] = {ret_name}_ovoo_aaaa
    {ret_name}['aaaa_vooo'] = {ret_name}_vooo_aaaa
    {ret_name}['aaaa_oovv'] = {ret_name}_oovv_aaaa
    {ret_name}['aaaa_ovov'] = {ret_name}_ovov_aaaa
    {ret_name}['aaaa_voov'] = {ret_name}_voov_aaaa
    {ret_name}['aaaa_ovvo'] = {ret_name}_ovvo_aaaa
    {ret_name}['aaaa_vovo'] = {ret_name}_vovo_aaaa
    {ret_name}['aaaa_vvoo'] = {ret_name}_vvoo_aaaa
    {ret_name}['aaaa_ovvv'] = {ret_name}_ovvv_aaaa
    {ret_name}['aaaa_vovv'] = {ret_name}_vovv_aaaa
    {ret_name}['aaaa_vvov'] = {ret_name}_vvov_aaaa
    {ret_name}['aaaa_vvvo'] = {ret_name}_vvvo_aaaa
    {ret_name}['aaaa_vvvv'] = {ret_name}_vvvv_aaaa

    {ret_name}['bbbb_oooo'] = {ret_name}_oooo_bbbb
    {ret_name}['bbbb_ooov'] = {ret_name}_ooov_bbbb
    {ret_name}['bbbb_oovo'] = {ret_name}_oovo_bbbb
    {ret_name}['bbbb_ovoo'] = {ret_name}_ovoo_bbbb
    {ret_name}['bbbb_vooo'] = {ret_name}_vooo_bbbb
    {ret_name}['bbbb_oovv'] = {ret_name}_oovv_bbbb
    {ret_name}['bbbb_ovov'] = {ret_name}_ovov_bbbb
    {ret_name}['bbbb_voov'] = {ret_name}_voov_bbbb
    {ret_name}['bbbb_ovvo'] = {ret_name}_ovvo_bbbb
    {ret_name}['bbbb_vovo'] = {ret_name}_vovo_bbbb
    {ret_name}['bbbb_vvoo'] = {ret_name}_vvoo_bbbb
    {ret_name}['bbbb_ovvv'] = {ret_name}_ovvv_bbbb
    {ret_name}['bbbb_vovv'] = {ret_name}_vovv_bbbb
    {ret_name}['bbbb_vvov'] = {ret_name}_vvov_bbbb
    {ret_name}['bbbb_vvvo'] = {ret_name}_vvvo_bbbb
    {ret_name}['bbbb_vvvv'] = {ret_name}_vvvv_bbbb

    {ret_name}['abab_oooo'] = {ret_name}_oooo_abab
    {ret_name}['abab_ooov'] = {ret_name}_ooov_abab
    {ret_name}['abab_oovo'] = {ret_name}_oovo_abab
    {ret_name}['abab_ovoo'] = {ret_name}_ovoo_abab
    {ret_name}['abab_vooo'] = {ret_name}_vooo_abab
    {ret_name}['abab_oovv'] = {ret_name}_oovv_abab
    {ret_name}['abab_ovov'] = {ret_name}_ovov_abab
    {ret_name}['abab_voov'] = {ret_name}_voov_abab
    {ret_name}['abab_ovvo'] = {ret_name}_ovvo_abab
    {ret_name}['abab_vovo'] = {ret_name}_vovo_abab
    {ret_name}['abab_vvoo'] = {ret_name}_vvoo_abab
    {ret_name}['abab_ovvv'] = {ret_name}_ovvv_abab
    {ret_name}['abab_vovv'] = {ret_name}_vovv_abab
    {ret_name}['abab_vvov'] = {ret_name}_vvov_abab
    {ret_name}['abab_vvvo'] = {ret_name}_vvvo_abab
    {ret_name}['abab_vvvv'] = {ret_name}_vvvv_abab

    return {ret_name}
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    return generated_code_string

def eomcc_tpdm(ret_name, 
    T,
    L,
    R, 
    function_name,
    spin_block = True,
    write_function = False,
    operator_type = 'EE',
    is_qed = False,
    pq_graph_options = None):

    """
    derive equations for EOMCC tpdm equations
    
    :param ret_name: name for the variable representing the density matrix
    :param T: list of cluster operators
    :param L: list of left-hand operators
    :param R: list of right-hand operators
    :param function_name: name for the python function
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param operator_type: EE, IP, EA, etc.
    :param is_qed: include qed-cc terms? 
    :param pq_graph_options: options dictionary for pq_graph
    """ 

    if not spin_block:
        raise Exception("spin-orbital eomcc equations not implemented")

    blocks = {
        'oooo' : ('e2(i,j,l,k)', ['i', 'j', 'k', 'l']),
        'oovo' : ('e2(i,j,k,a)', ['i', 'j', 'a', 'k']),
        'ooov' : ('e2(i,j,a,k)', ['i', 'j', 'k', 'a']),
        'ovoo' : ('e2(i,a,k,j)', ['i', 'a', 'j', 'k']),
        'vooo' : ('e2(a,i,k,j)', ['a', 'i', 'j', 'k']),
        'oovv' : ('e2(i,j,b,a)', ['i', 'j', 'a', 'b']),
        'ovvo' : ('e2(i,a,j,b)', ['i', 'a', 'b', 'j']),
        'vovo' : ('e2(a,i,j,b)', ['a', 'i', 'b', 'j']),
        'ovov' : ('e2(i,a,b,j)', ['i', 'a', 'j', 'b']),
        'voov' : ('e2(a,i,b,j)', ['a', 'i', 'j', 'b']),
        'vvoo' : ('e2(a,b,j,i)', ['a', 'b', 'i', 'j']),
        'ovvv' : ('e2(i,a,c,b)', ['i', 'a', 'b', 'c']),
        'vovv' : ('e2(a,i,c,b)', ['a', 'i', 'b', 'c']),
        'vvvo' : ('e2(a,b,i,c)', ['a', 'b', 'c', 'i']),
        'vvov' : ('e2(a,b,c,i)', ['a', 'b', 'i', 'c']),
        'vvvv' : ('e2(a,b,d,c)', ['a', 'b', 'c', 'd']),
    }

    # initialization statements 
    generated_code_string = \
f"""
def {function_name}(self, left_state, right_state):
    # right-hand eom amplitudes

    # r0 is special because it is a scalar
    r0_dict = self.R[right_state].get('0', {{}})
    r0_val = r0_dict.get('', 0.0)

    # Unwrap numpy array/scalar to a raw float if necessary
    r0 = r0_val.item() if hasattr(r0_val, 'item') else r0_val

    r1 = dict(self.R[right_state].get('1', {{}}))
    r2 = dict(self.R[right_state].get('2', {{}}))
    r3 = dict(self.R[right_state].get('3', {{}}))
    r4 = dict(self.R[right_state].get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    r0_1p_dict = self.R[right_state].get('0_1p', {{}})
    r0_1p_val = r0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_1p = r0_1p_val.item() if hasattr(r0_1p_val, 'item') else r0_1p_val

    r1_1p = dict(self.R[right_state].get('1_1p', {{}}))
    r2_1p = dict(self.R[right_state].get('2_1p', {{}}))
    r3_1p = dict(self.R[right_state].get('3_1p', {{}}))
    r4_1p = dict(self.R[right_state].get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    r0_2p_dict = self.R[right_state].get('0_2p', {{}})
    r0_2p_val = r0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_2p = r0_2p_val.item() if hasattr(r0_2p_val, 'item') else r0_2p_val

    r1_2p = dict(self.R[right_state].get('1_2p', {{}}))
    r2_2p = dict(self.R[right_state].get('2_2p', {{}}))
    r3_2p = dict(self.R[right_state].get('3_2p', {{}}))
    r4_2p = dict(self.R[right_state].get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    r0_3p_dict = self.R[right_state].get('0_3p', {{}})
    r0_3p_val = r0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_3p = r0_3p_val.item() if hasattr(r0_3p_val, 'item') else r0_3p_val

    r1_3p = dict(self.R[right_state].get('1_3p', {{}}))
    r2_3p = dict(self.R[right_state].get('2_3p', {{}}))
    r3_3p = dict(self.R[right_state].get('3_3p', {{}}))
    r4_3p = dict(self.R[right_state].get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    r0_4p_dict = self.R[right_state].get('0_4p', {{}})
    r0_4p_val = r0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_4p = r0_4p_val.item() if hasattr(r0_4p_val, 'item') else r0_4p_val

    r1_4p = dict(self.R[right_state].get('1_4p', {{}}))
    r2_4p = dict(self.R[right_state].get('2_4p', {{}}))
    r3_4p = dict(self.R[right_state].get('3_4p', {{}}))
    r4_4p = dict(self.R[right_state].get('4_4p', {{}}))
"""

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    for block, (op, indices) in blocks.items():

        pq = pdaggerq.pq_helper("fermi")
        pq.set_find_paired_permutations(True)

        pq.set_right_operators_type(operator_type)
        pq.set_left_operators_type(operator_type)

        # set bra
        pq.set_left_operators(L)

        # set ket
        pq.set_right_operators(R)

        # add similarity-transformed density operator (or bare Hamiltonian if no T)
        if len(T) > 0:
            pq.add_st_operator(1.0, [op], T)
        else:
            pq.add_operator_product(1.0, [op])

        # cleanup
        pq.simplify()

        # dictionary to store the derived equations
        eqs = {}

        # spin blocking ... the other spin blocking function doesn't work here because it sorts labels
        #block_by_spin(pq, ret_name + "_" + block, L + T + [[op]], eqs)
        spin_map = get_tpdm_spin_map(op)
        for spins, label_to_spin in spin_map.items():
            spin_eqname = f"{ret_name}_{block}_{spins}"
            pq.block_by_spin(label_to_spin)
            eqs[spin_eqname] = pq.clone()

        # Add equations to graph
        for proj_eqname, eq in eqs.items():
            print(f"Adding equation {proj_eqname} to the graph", flush=True)
            graph.add(eq, proj_eqname, indices)

        pq.clear()

        del pq

    # optimize the graph
    graph.optimize()

    generated_code_string += function_initialization_string(extra_class = "cc", is_qed = is_qed)

    # need to redefine l1/l2 because they currently point to the ccsd ones
    generated_code_string += \
f"""

    # transposing left-hand amplitudes is tricky for non-EE methods
    def transpose_left_amplitude(tensor, spaces, spin=None):
        '''
        Transposes left amplitudes by swapping creation and annihilation index blocks. 
        `spaces` is a list/tuple like ['vv', 'ooo'] or ['', 'o'].
        Optionally permutes a spin string key (e.g., 'bab' -> 'abb').
        ''' 
        # 1. Safely extract creation and annihilation spaces
        cr_space = spaces[0] if len(spaces) > 0 else ''
        an_space = spaces[1] if len(spaces) > 1 else ''
            
        n_cr = len(cr_space)  # Number of creation (virtual) indices
        n_an = len(an_space)  # Number of annihilation (occupied) indices
            
        # 2. Compute the dynamic permutation
        perm = tuple(range(n_cr, n_cr + n_an)) + tuple(range(0, n_cr))
        
        # 3. Guard against 0D scalars or empty permutations (e.g., L0)
        if not perm or getattr(tensor, 'ndim', 0) == 0:
            return (tensor, spin) if spin is not None else tensor
    
        # 4. Transpose tensor
        transposed_tensor = tensor.transpose(perm)
        
        # 5. Permute spin string if provided
        if spin is not None:
            transposed_spin = "".join(spin[p] for p in perm)
            return transposed_tensor, transposed_spin
            
        return transposed_tensor

    # transposing left-hand amplitudes is tricky for non-EE methods:
    L_transposed = {{}}
    
    for base_name, spin_dict in self.L[left_state].items():
        L_transposed[base_name] = {{}}
        raw_spaces = self.L_meta[left_state][base_name]['raw_spaces']
        
        for spin, tensor in spin_dict.items():
            # Use the helper function to transpose tensor and remap the spin key
            t_tensor, t_spin = transpose_left_amplitude(tensor, raw_spaces, spin=spin)
            L_transposed[base_name][t_spin] = t_tensor

    # left-hand eom amplitudes

    # l0 is special because it is a scalar
    l0_dict = self.L[left_state].get('0', {{}})
    l0_val = l0_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0 = l0_val.item() if hasattr(l0_val, 'item') else l0_val
   
    l1 = dict(L_transposed.get('1', {{}}))
    l2 = dict(L_transposed.get('2', {{}}))
    l3 = dict(L_transposed.get('3', {{}}))
    l4 = dict(L_transposed.get('4', {{}})) 
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    l0_1p_dict = self.L[left_state].get('0_1p', {{}})
    l0_1p_val = l0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_1p = l0_1p_val.item() if hasattr(l0_1p_val, 'item') else l0_1p_val

    l1_1p = dict(L_transposed.get('1_1p', {{}}))
    l2_1p = dict(L_transposed.get('2_1p', {{}}))
    l3_1p = dict(L_transposed.get('3_1p', {{}}))
    l4_1p = dict(L_transposed.get('4_1p', {{}}))
    
    # Photon-Coupled Amplitudes (2 Photon)
    
    # Photon creation only is special because it is a scalar
    l0_2p_dict = self.L[left_state].get('0_2p', {{}})
    l0_2p_val = l0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_2p = l0_2p_val.item() if hasattr(l0_2p_val, 'item') else l0_2p_val

    l1_2p = dict(L_transposed.get('1_2p', {{}}))
    l2_2p = dict(L_transposed.get('2_2p', {{}}))
    l3_2p = dict(L_transposed.get('3_2p', {{}}))
    l4_2p = dict(L_transposed.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    l0_3p_dict = self.L[left_state].get('0_3p', {{}})
    l0_3p_val = l0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_3p = l0_3p_val.item() if hasattr(l0_3p_val, 'item') else l0_3p_val

    l1_3p = dict(L_transposed.get('1_3p', {{}}))
    l2_3p = dict(L_transposed.get('2_3p', {{}}))
    l3_3p = dict(L_transposed.get('3_3p', {{}}))
    l4_3p = dict(L_transposed.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    l0_4p_dict = self.L[left_state].get('0_4p', {{}})
    l0_4p_val = l0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_4p = l0_4p_val.item() if hasattr(l0_4p_val, 'item') else l0_4p_val

    l1_4p = dict(L_transposed.get('1_4p', {{}}))
    l2_4p = dict(L_transposed.get('2_4p', {{}}))
    l3_4p = dict(L_transposed.get('3_4p', {{}}))
    l4_4p = dict(L_transposed.get('4_4p', {{}}))
"""

    # pq graph output
    generated_code_string += graph_code(graph)

    # return statement
    generated_code_string += \
f"""
    {ret_name} = {{}}
    {ret_name}['aaaa_oooo'] = {ret_name}_oooo_aaaa
    {ret_name}['aaaa_ooov'] = {ret_name}_ooov_aaaa
    {ret_name}['aaaa_oovo'] = {ret_name}_oovo_aaaa
    {ret_name}['aaaa_ovoo'] = {ret_name}_ovoo_aaaa
    {ret_name}['aaaa_vooo'] = {ret_name}_vooo_aaaa
    {ret_name}['aaaa_oovv'] = {ret_name}_oovv_aaaa
    {ret_name}['aaaa_ovov'] = {ret_name}_ovov_aaaa
    {ret_name}['aaaa_voov'] = {ret_name}_voov_aaaa
    {ret_name}['aaaa_ovvo'] = {ret_name}_ovvo_aaaa
    {ret_name}['aaaa_vovo'] = {ret_name}_vovo_aaaa
    {ret_name}['aaaa_vvoo'] = {ret_name}_vvoo_aaaa
    {ret_name}['aaaa_ovvv'] = {ret_name}_ovvv_aaaa
    {ret_name}['aaaa_vovv'] = {ret_name}_vovv_aaaa
    {ret_name}['aaaa_vvov'] = {ret_name}_vvov_aaaa
    {ret_name}['aaaa_vvvo'] = {ret_name}_vvvo_aaaa
    {ret_name}['aaaa_vvvv'] = {ret_name}_vvvv_aaaa

    {ret_name}['bbbb_oooo'] = {ret_name}_oooo_bbbb
    {ret_name}['bbbb_ooov'] = {ret_name}_ooov_bbbb
    {ret_name}['bbbb_oovo'] = {ret_name}_oovo_bbbb
    {ret_name}['bbbb_ovoo'] = {ret_name}_ovoo_bbbb
    {ret_name}['bbbb_vooo'] = {ret_name}_vooo_bbbb
    {ret_name}['bbbb_oovv'] = {ret_name}_oovv_bbbb
    {ret_name}['bbbb_ovov'] = {ret_name}_ovov_bbbb
    {ret_name}['bbbb_voov'] = {ret_name}_voov_bbbb
    {ret_name}['bbbb_ovvo'] = {ret_name}_ovvo_bbbb
    {ret_name}['bbbb_vovo'] = {ret_name}_vovo_bbbb
    {ret_name}['bbbb_vvoo'] = {ret_name}_vvoo_bbbb
    {ret_name}['bbbb_ovvv'] = {ret_name}_ovvv_bbbb
    {ret_name}['bbbb_vovv'] = {ret_name}_vovv_bbbb
    {ret_name}['bbbb_vvov'] = {ret_name}_vvov_bbbb
    {ret_name}['bbbb_vvvo'] = {ret_name}_vvvo_bbbb
    {ret_name}['bbbb_vvvv'] = {ret_name}_vvvv_bbbb
    
    {ret_name}['abab_oooo'] = {ret_name}_oooo_abab
    {ret_name}['abab_ooov'] = {ret_name}_ooov_abab
    {ret_name}['abab_oovo'] = {ret_name}_oovo_abab
    {ret_name}['abab_ovoo'] = {ret_name}_ovoo_abab
    {ret_name}['abab_vooo'] = {ret_name}_vooo_abab
    {ret_name}['abab_oovv'] = {ret_name}_oovv_abab
    {ret_name}['abab_ovov'] = {ret_name}_ovov_abab
    {ret_name}['abab_voov'] = {ret_name}_voov_abab
    {ret_name}['abab_ovvo'] = {ret_name}_ovvo_abab
    {ret_name}['abab_vovo'] = {ret_name}_vovo_abab
    {ret_name}['abab_vvoo'] = {ret_name}_vvoo_abab
    {ret_name}['abab_ovvv'] = {ret_name}_ovvv_abab
    {ret_name}['abab_vovv'] = {ret_name}_vovv_abab
    {ret_name}['abab_vvov'] = {ret_name}_vvov_abab
    {ret_name}['abab_vvvo'] = {ret_name}_vvvo_abab
    {ret_name}['abab_vvvv'] = {ret_name}_vvvv_abab

    return {ret_name}
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    return generated_code_string

def eomcc_phdm(ret_name, 
    T,
    L,
    R, 
    function_name,
    spin_block = True,
    write_function = False,
    operator_type = 'EE',
    is_qed = False,
    pq_graph_options = None):

    """
    derive equations for EOMCC photon and coupled photon-electron density matrix equations
    
    :param ret_name: name for the variable representing the density matrix
    :param T: list of cluster operators
    :param L: list of left-hand operators
    :param R: list of right-hand operators
    :param function_name: name for the python function
    :param spin_block: do spin block the equations?
    :param write_function: do write function to disk?
    :param operator_type: EE, IP, EA, etc.
    :param is_qed: include qed-cc terms? 
    :param pq_graph_options: options dictionary for pq_graph
    """ 

    if not spin_block:
        raise Exception("spin-orbital eomcc equations not implemented")

    blocks = {
        '0'     : (['B+', 'B-'], []),
        'p1'    : (['B+'], []),
        'm1'    : (['B-'], []),
        'oo_p1' : (['B+', 'e1(i,j)'], ['i', 'j']),
        'ov_p1' : (['B+', 'e1(i,a)'], ['i', 'a']),
        'vo_p1' : (['B+', 'e1(a,i)'], ['a', 'i']),
        'vv_p1' : (['B+', 'e1(a,b)'], ['a', 'b']),
        'oo_m1' : (['B-', 'e1(i,j)'], ['i', 'j']),
        'ov_m1' : (['B-', 'e1(i,a)'], ['i', 'a']),
        'vo_m1' : (['B-', 'e1(a,i)'], ['a', 'i']),
        'vv_m1' : (['B-', 'e1(a,b)'], ['a', 'b']),
    }

    # initialization statements 
    generated_code_string = \
f"""
def {function_name}(self, left_state, right_state):
    # right-hand eom amplitudes

    # r0 is special because it is a scalar
    r0_dict = self.R[right_state].get('0', {{}})
    r0_val = r0_dict.get('', 0.0)

    # Unwrap numpy array/scalar to a raw float if necessary
    r0 = r0_val.item() if hasattr(r0_val, 'item') else r0_val

    r1 = dict(self.R[right_state].get('1', {{}}))
    r2 = dict(self.R[right_state].get('2', {{}}))
    r3 = dict(self.R[right_state].get('3', {{}}))
    r4 = dict(self.R[right_state].get('4', {{}}))
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    r0_1p_dict = self.R[right_state].get('0_1p', {{}})
    r0_1p_val = r0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_1p = r0_1p_val.item() if hasattr(r0_1p_val, 'item') else r0_1p_val

    r1_1p = dict(self.R[right_state].get('1_1p', {{}}))
    r2_1p = dict(self.R[right_state].get('2_1p', {{}}))
    r3_1p = dict(self.R[right_state].get('3_1p', {{}}))
    r4_1p = dict(self.R[right_state].get('4_1p', {{}}))

    # Photon-Coupled Amplitudes (2 Photon)

    # Photon creation only is special because it is a scalar
    r0_2p_dict = self.R[right_state].get('0_2p', {{}})
    r0_2p_val = r0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_2p = r0_2p_val.item() if hasattr(r0_2p_val, 'item') else r0_2p_val

    r1_2p = dict(self.R[right_state].get('1_2p', {{}}))
    r2_2p = dict(self.R[right_state].get('2_2p', {{}}))
    r3_2p = dict(self.R[right_state].get('3_2p', {{}}))
    r4_2p = dict(self.R[right_state].get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    r0_3p_dict = self.R[right_state].get('0_3p', {{}})
    r0_3p_val = r0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_3p = r0_3p_val.item() if hasattr(r0_3p_val, 'item') else r0_3p_val

    r1_3p = dict(self.R[right_state].get('1_3p', {{}}))
    r2_3p = dict(self.R[right_state].get('2_3p', {{}}))
    r3_3p = dict(self.R[right_state].get('3_3p', {{}}))
    r4_3p = dict(self.R[right_state].get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    r0_4p_dict = self.R[right_state].get('0_4p', {{}})
    r0_4p_val = r0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    r0_4p = r0_4p_val.item() if hasattr(r0_4p_val, 'item') else r0_4p_val

    r1_4p = dict(self.R[right_state].get('1_4p', {{}}))
    r2_4p = dict(self.R[right_state].get('2_4p', {{}}))
    r3_4p = dict(self.R[right_state].get('3_4p', {{}}))
    r4_4p = dict(self.R[right_state].get('4_4p', {{}}))
"""

    # Enable and configure pq_graph
    graph = configure_graph(pq_graph_options)

    for block, (op, indices) in blocks.items():

        pq = pdaggerq.pq_helper("fermi")
        pq.set_find_paired_permutations(True)
        pq.set_right_operators_type(operator_type)
        pq.set_left_operators_type(operator_type)

        # set bra
        pq.set_left_operators(L)

        # set ket
        pq.set_right_operators(R)

        # add similarity-transformed density operator (or bare Hamiltonian if no T)
        if len(T) > 0:
            pq.add_st_operator(1.0, op, T)
        else:
            pq.add_operator_product(1.0, op)

        # cleanup
        pq.simplify()

        # dictionary to store the derived equations
        eqs = {}

        # spin blocking
        block_by_spin(pq, ret_name + "_" + block, L + T + R + [op], eqs)

        # Add equations to graph
        for proj_eqname, eq in eqs.items():
            print(f"Adding equation {proj_eqname} to the graph", flush=True)
            graph.add(eq, proj_eqname, indices)

        pq.clear()

        del pq

    # optimize the graph
    graph.optimize()

    generated_code_string += function_initialization_string(extra_class = "cc", is_qed = is_qed)

    # need to redefine l1/l2 because they currently point to the ccsd ones
    generated_code_string += \
f"""

    # transposing left-hand amplitudes is tricky for non-EE methods
    def transpose_left_amplitude(tensor, spaces, spin=None):
        '''
        Transposes left amplitudes by swapping creation and annihilation index blocks. 
        `spaces` is a list/tuple like ['vv', 'ooo'] or ['', 'o'].
        Optionally permutes a spin string key (e.g., 'bab' -> 'abb').
        ''' 
        # 1. Safely extract creation and annihilation spaces
        cr_space = spaces[0] if len(spaces) > 0 else ''
        an_space = spaces[1] if len(spaces) > 1 else ''
            
        n_cr = len(cr_space)  # Number of creation (virtual) indices
        n_an = len(an_space)  # Number of annihilation (occupied) indices
            
        # 2. Compute the dynamic permutation
        perm = tuple(range(n_cr, n_cr + n_an)) + tuple(range(0, n_cr))
        
        # 3. Guard against 0D scalars or empty permutations (e.g., L0)
        if not perm or getattr(tensor, 'ndim', 0) == 0:
            return (tensor, spin) if spin is not None else tensor
    
        # 4. Transpose tensor
        transposed_tensor = tensor.transpose(perm)
        
        # 5. Permute spin string if provided
        if spin is not None:
            transposed_spin = "".join(spin[p] for p in perm)
            return transposed_tensor, transposed_spin
            
        return transposed_tensor

    # transposing left-hand amplitudes is tricky for non-EE methods:
    L_transposed = {{}}
    
    for base_name, spin_dict in self.L[left_state].items():
        L_transposed[base_name] = {{}}
        raw_spaces = self.L_meta[left_state][base_name]['raw_spaces']
        
        for spin, tensor in spin_dict.items():
            # Use the helper function to transpose tensor and remap the spin key
            t_tensor, t_spin = transpose_left_amplitude(tensor, raw_spaces, spin=spin)
            L_transposed[base_name][t_spin] = t_tensor

    # left-hand eom amplitudes

    # l0 is special because it is a scalar
    l0_dict = self.L[left_state].get('0', {{}})
    l0_val = l0_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0 = l0_val.item() if hasattr(l0_val, 'item') else l0_val
   
    l1 = dict(L_transposed.get('1', {{}}))
    l2 = dict(L_transposed.get('2', {{}}))
    l3 = dict(L_transposed.get('3', {{}}))
    l4 = dict(L_transposed.get('4', {{}})) 
    
    # Photon-Coupled Amplitudes (1 Photon)

    # Photon creation only is special because it is a scalar
    l0_1p_dict = self.L[left_state].get('0_1p', {{}})
    l0_1p_val = l0_1p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_1p = l0_1p_val.item() if hasattr(l0_1p_val, 'item') else l0_1p_val

    l1_1p = dict(L_transposed.get('1_1p', {{}}))
    l2_1p = dict(L_transposed.get('2_1p', {{}}))
    l3_1p = dict(L_transposed.get('3_1p', {{}}))
    l4_1p = dict(L_transposed.get('4_1p', {{}}))
    
    # Photon-Coupled Amplitudes (2 Photon)
    
    # Photon creation only is special because it is a scalar
    l0_2p_dict = self.L[left_state].get('0_2p', {{}})
    l0_2p_val = l0_2p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_2p = l0_2p_val.item() if hasattr(l0_2p_val, 'item') else l0_2p_val

    l1_2p = dict(L_transposed.get('1_2p', {{}}))
    l2_2p = dict(L_transposed.get('2_2p', {{}}))
    l3_2p = dict(L_transposed.get('3_2p', {{}}))
    l4_2p = dict(L_transposed.get('4_2p', {{}}))

    # Photon-Coupled Amplitudes (3 Photon)

    # Photon creation only is special because it is a scalar
    l0_3p_dict = self.L[left_state].get('0_3p', {{}})
    l0_3p_val = l0_3p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_3p = l0_3p_val.item() if hasattr(l0_3p_val, 'item') else l0_3p_val

    l1_3p = dict(L_transposed.get('1_3p', {{}}))
    l2_3p = dict(L_transposed.get('2_3p', {{}}))
    l3_3p = dict(L_transposed.get('3_3p', {{}}))
    l4_3p = dict(L_transposed.get('4_3p', {{}}))

    # Photon-Coupled Amplitudes (4 Photon)

    # Photon creation only is special because it is a scalar
    l0_4p_dict = self.L[left_state].get('0_4p', {{}})
    l0_4p_val = l0_4p_dict.get('', 0.0)
    
    # Unwrap numpy array/scalar to a raw float if necessary
    l0_4p = l0_4p_val.item() if hasattr(l0_4p_val, 'item') else l0_4p_val

    l1_4p = dict(L_transposed.get('1_4p', {{}}))
    l2_4p = dict(L_transposed.get('2_4p', {{}}))
    l3_4p = dict(L_transposed.get('3_4p', {{}}))
    l4_4p = dict(L_transposed.get('4_4p', {{}}))
"""

    # pq graph output
    generated_code_string += graph_code(graph)

    # return statement
    generated_code_string += \
f"""
    {ret_name} = {{}}
    {ret_name}['0'] = {ret_name}_0
    {ret_name}['+1'] = {ret_name}_p1
    {ret_name}['-1'] = {ret_name}_m1
    {ret_name}['aa_oo_+1'] = {ret_name}_oo_p1_aa
    {ret_name}['aa_ov_+1'] = {ret_name}_ov_p1_aa
    {ret_name}['aa_vo_+1'] = {ret_name}_vo_p1_aa
    {ret_name}['aa_vv_+1'] = {ret_name}_vv_p1_aa
    {ret_name}['bb_oo_+1'] = {ret_name}_oo_p1_bb
    {ret_name}['bb_ov_+1'] = {ret_name}_ov_p1_bb
    {ret_name}['bb_vo_+1'] = {ret_name}_vo_p1_bb
    {ret_name}['bb_vv_+1'] = {ret_name}_vv_p1_bb
    {ret_name}['aa_oo_-1'] = {ret_name}_oo_m1_aa
    {ret_name}['aa_ov_-1'] = {ret_name}_ov_m1_aa
    {ret_name}['aa_vo_-1'] = {ret_name}_vo_m1_aa
    {ret_name}['aa_vv_-1'] = {ret_name}_vv_m1_aa
    {ret_name}['bb_oo_-1'] = {ret_name}_oo_m1_bb
    {ret_name}['bb_ov_-1'] = {ret_name}_ov_m1_bb
    {ret_name}['bb_vo_-1'] = {ret_name}_vo_m1_bb
    {ret_name}['bb_vv_-1'] = {ret_name}_vv_m1_bb

    return {ret_name}
"""

    # write function 
    if write_function:
        write_generated_function(function_name, generated_code_string)

    return generated_code_string
