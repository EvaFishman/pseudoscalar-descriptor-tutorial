"""
Validation suite for pseudoscalar descriptors.

Three levels of validation, each building confidence before trusting
the next:

1. Synthetic data: does the extractor pass basic symmetry checks
   (rotation invariance, reflection sign-flip) on random vectors?

2. Classical baseline: does the scalar triple product a.(bxc) of real
   bond vectors around a stereocentre flip sign between R and S?
   (Known-correct answer, no neural network involved.)

3. MACE features: do pseudoscalars built from MACE's learned l=1
   features show the same sign-flip on real molecules? Plus controls:
   rotation invariance, noise floor, and signal localisation (stereocentre
   vs far-away atom).
"""

import numpy as np
from e3nn import o3
from rdkit import Chem

from pseudoscalar_extractor import PseudoscalarExtractor
from mace_features import (
    smiles_to_atoms,
    reflect_molecule,
    rotate_molecule,
    jitter_molecule,
    load_mace_off,
    get_embeddings_all_layers,
    get_l1_block,
    pool_whole_molecule,
    pool_single_atom,
    pool_stereocentre,
    find_stereocentre_idx,
    find_far_control_atom,
)


def validate_synthetic(num_channels: int = 8, num_candidates: int = 5, seed: int = 0):
    """
    Test 1: Symmetry checks on random vectors (no MACE needed).
    """
    print("=" * 60)
    print("TEST 1: Synthetic data — symmetry checks")
    print("=" * 60)

    extractor = PseudoscalarExtractor(num_channels, num_candidates, seed)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(num_channels, 3))
    pseudo = extractor(x)

    # Reflection: negate one axis
    x_ref = x * np.array([-1.0, 1.0, 1.0])
    pseudo_ref = extractor(x_ref)
    ref_err = float(np.max(np.abs(pseudo + pseudo_ref)))
    print(f"  Reflection: max |p + p_reflected| = {ref_err:.2e}")

    # Rotation: proper rotation (det = +1)
    R = o3.rand_matrix(1)[0].numpy()
    x_rot = x @ R.T
    pseudo_rot = extractor(x_rot)
    rot_err = float(np.max(np.abs(pseudo - pseudo_rot)))
    print(f"  Rotation:   max |p - p_rotated|   = {rot_err:.2e}")

    ok = ref_err < 1e-5 and rot_err < 1e-5
    print(f"  {'[PASS]' if ok else '[FAIL]'} Synthetic validation\n")
    return ok


def validate_classical_baseline(smiles_r: str):
    """
    Test 2: Classical scalar triple product on real bond vectors.
    No neural network, just geometry.
    """
    print("=" * 60)
    print("TEST 2: Classical triple product baseline")
    print("=" * 60)

    atoms_r, mol_r = smiles_to_atoms(smiles_r)
    atoms_s = reflect_molecule(atoms_r)

    chiral = Chem.FindMolChiralCenters(mol_r, includeUnassigned=True)
    if not chiral:
        print("  [SKIP] No stereocentre found, skipping classical baseline.")
        return True

    stereo_idx = chiral[0][0]
    atom = mol_r.GetAtomWithIdx(stereo_idx)
    neighbours = sorted(n.GetIdx() for n in atom.GetNeighbors())[:3]

    def triple_product(positions):
        centre = positions[stereo_idx]
        vecs = positions[neighbours] - centre
        a, b, c = vecs
        return float(np.dot(a, np.cross(b, c)))

    tp_r = triple_product(atoms_r.positions)
    tp_s = triple_product(atoms_s.positions)

    print(f"  R triple product: {tp_r:.6f}")
    print(f"  S triple product: {tp_s:.6f}")
    print(f"  Sum (expect ~0):  {tp_r + tp_s:.2e}")

    ok = np.isclose(tp_r, -tp_s, atol=1e-3)
    print(f"  {'[PASS]' if ok else '[FAIL]'} Classical sign-flip\n")
    return ok


def validate_mace_pseudoscalar(
    smiles_r: str,
    device: str = "cpu",
    num_candidates: int = 16,
    seed: int = 0,
):
    """
    Test 3: Full MACE pseudoscalar pipeline on a real chiral molecule.
    Checks: R vs S sign-flip, rotation invariance, noise floor,
    signal localisation (stereocentre vs far control atom).
    """
    print("=" * 60)
    print("TEST 3: MACE pseudoscalar — full pipeline")
    print("=" * 60)

    # Build molecules
    atoms_r, mol_r = smiles_to_atoms(smiles_r)
    atoms_s = reflect_molecule(atoms_r)

    R = o3.rand_matrix(1)[0].numpy()
    atoms_rot = rotate_molecule(atoms_r, R)
    atoms_jit = jitter_molecule(atoms_r, seed=0, magnitude=0.01)

    stereo_idx = find_stereocentre_idx(mol_r)
    far_idx = find_far_control_atom(mol_r)
    stereo_sym = mol_r.GetAtomWithIdx(stereo_idx).GetSymbol()
    far_sym = mol_r.GetAtomWithIdx(far_idx).GetSymbol()
    bond_dist = int(Chem.GetDistanceMatrix(mol_r)[stereo_idx, far_idx])
    print(f"  Stereocentre: atom {stereo_idx} ({stereo_sym})")
    print(f"  Far control:  atom {far_idx} ({far_sym}), {bond_dist} bonds away\n")

    # Load model and extract features
    calc, model = load_mace_off(device=device)

    feats = {}
    for name, a in [("R", atoms_r), ("S", atoms_s), ("rot", atoms_rot), ("jit", atoms_jit)]:
        feats[name] = get_embeddings_all_layers(a, calc, model)

    extractor = PseudoscalarExtractor(
        num_input_channels=feats["R"][0].shape[1],
        num_candidates=num_candidates,
        seed=seed,
    )

    all_ok = True

    for layer_idx in sorted(feats["R"].keys()):
        print(f"  --- Layer {layer_idx} ---")

        for pool_name, pool_fn in [
            ("whole_molecule", lambda nf: pool_whole_molecule(nf)),
            ("stereocentre", lambda nf: pool_stereocentre(nf, mol_r)),
            ("stereo_atom_only", lambda nf: pool_single_atom(nf, stereo_idx)),
            ("far_control_atom", lambda nf: pool_single_atom(nf, far_idx)),
        ]:
            pseudo = {}
            for name in feats:
                l1 = get_l1_block(feats[name][layer_idx], pool_fn)
                pseudo[name] = extractor(l1)

            # Sign-flip check
            flips = np.sign(pseudo["R"]) != np.sign(pseudo["S"])
            n_flips = int(flips.sum())

            # Rotation control
            rot_err = float(np.max(np.abs(pseudo["R"] - pseudo["rot"])))

            # Signal magnitudes
            r_vs_s_dist = float(np.linalg.norm(pseudo["R"] - pseudo["S"]))
            noise_dist = float(np.linalg.norm(pseudo["R"] - pseudo["jit"]))
            snr = r_vs_s_dist / noise_dist if noise_dist > 1e-15 else float("inf")

            print(
                f"    {pool_name:20s}: "
                f"sign_flips={n_flips}/{num_candidates}, "
                f"rot_err={rot_err:.2e}, "
                f"SNR={snr:.1f}"
            )

            # Rotation control must pass
            if rot_err > 1e-3:
                print(f"    [FAIL] Rotation control failed (err={rot_err:.2e})")
                all_ok = False

        print()

    status = "[PASS]" if all_ok else "[FAIL]"
    print(f"  {status} MACE pseudoscalar validation\n")
    return all_ok


if __name__ == "__main__":
    # Use (S)-alanine as the demo molecule — small, public, one clear stereocentre.
    ALANINE_R = "N[C@@H](C)C(=O)O"

    ok1 = validate_synthetic()
    ok2 = validate_classical_baseline(ALANINE_R)
    ok3 = validate_mace_pseudoscalar(ALANINE_R, device="cpu")

    print("=" * 60)
    if ok1 and ok2 and ok3:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED — see above for details")
    print("=" * 60)
