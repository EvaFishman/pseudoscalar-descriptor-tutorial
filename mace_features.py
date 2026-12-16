"""
MACE feature extraction utilities for pseudoscalar construction.

Loads a pretrained MACE model, runs molecules through it, and extracts
per-atom feature tensors from every interaction layer via forward hooks.
Provides pooling functions to summarise per-atom features into one vector
per molecule (or per stereocentre neighbourhood).

Works with any MACE model (MACE-OFF for organic molecules, MACE-MP for
materials). The feature tensor shape is (num_atoms, num_channels, num_sh),
where num_sh = 1 + 3 + 5 + 7 = 16 for a model with l_max=3.
"""

import copy

import numpy as np
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem

# Column ranges for each angular momentum in the (num_channels, 15)
# higher-order array (l=0 already removed from the 16-wide layout).
L_SLICES = {1: slice(0, 3), 2: slice(3, 8), 3: slice(8, 15)}


# --- Molecule I/O ---

def smiles_to_atoms(smiles: str, seed: int = 42) -> tuple[Atoms, Chem.Mol]:
    """
    Generate a 3D structure from a SMILES string and return both ASE Atoms
    (for MACE) and the RDKit Mol (for stereocentre detection).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    result = AllChem.EmbedMolecule(mol, randomSeed=seed)
    if result == -1:
        raise RuntimeError(f"3D embedding failed for: {smiles}")
    AllChem.MMFFOptimizeMolecule(mol)
    conformer = mol.GetConformer()
    positions = conformer.GetPositions()
    atomic_numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    return Atoms(numbers=atomic_numbers, positions=positions), mol


def sdf_to_atoms(sdf_path: str) -> tuple[Atoms, Chem.Mol]:
    """Read one molecule from an SDF file into ASE Atoms + RDKit Mol."""
    supplier = Chem.SDMolSupplier(sdf_path, removeHs=False)
    mol = next(m for m in supplier if m is not None)
    conformer = mol.GetConformer()
    positions = conformer.GetPositions()
    atomic_numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    return Atoms(numbers=atomic_numbers, positions=positions), mol


def mol_to_atoms(mol: Chem.Mol) -> Atoms:
    """Convert an RDKit Mol (with conformer) to ASE Atoms."""
    conformer = mol.GetConformer()
    positions = conformer.GetPositions()
    atomic_numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    return Atoms(numbers=atomic_numbers, positions=positions)


def reflect_molecule(atoms: Atoms) -> Atoms:
    """
    Return a mirror image of the molecule by negating the x-axis.
    This is an improper transformation (det = -1) that converts R to S.
    """
    reflected = copy.deepcopy(atoms)
    reflected.positions[:, 0] *= -1
    return reflected


def rotate_molecule(atoms: Atoms, rotation_matrix: np.ndarray) -> Atoms:
    """Apply a 3x3 rotation matrix to all atomic positions."""
    rotated = copy.deepcopy(atoms)
    rotated.positions = rotated.positions @ rotation_matrix.T
    return rotated


def jitter_molecule(atoms: Atoms, seed: int = 0, magnitude: float = 0.01) -> Atoms:
    """Add tiny random noise to positions (for noise-floor estimation)."""
    rng = np.random.default_rng(seed)
    jittered = copy.deepcopy(atoms)
    jittered.positions += rng.normal(scale=magnitude, size=jittered.positions.shape)
    return jittered


# --- MACE model loading ---

def load_mace_off(device: str = "cpu"):
    """
    Load pretrained MACE-OFF23 (organic molecules).
    Returns (calculator, model).
    """
    from mace.calculators import mace_off
    calc = mace_off(model="medium", device=device)
    model = calc.models[0]
    return calc, model


# --- Feature extraction ---

def get_embeddings_all_layers(atoms: Atoms, calc, model) -> dict[int, np.ndarray]:
    """
    Run one molecule through MACE and capture per-atom features from every
    interaction layer via forward hooks.

    Returns:
        {layer_idx: node_feats} where node_feats has shape
        (num_atoms, num_channels, num_sh_components).
    """
    captured: dict[int, np.ndarray] = {}

    def make_hook(layer_idx: int):
        def hook_fn(module, inp, out):
            captured[layer_idx] = out[0]
        return hook_fn

    handles = [
        block.register_forward_hook(make_hook(i))
        for i, block in enumerate(model.interactions)
    ]

    atoms.calc = calc
    _ = atoms.get_potential_energy()

    for h in handles:
        h.remove()

    return {i: feats.detach().cpu().numpy() for i, feats in captured.items()}


def split_scalar_and_higher_order(node_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Split (num_atoms, C, 16) into scalar (num_atoms, C) and higher-order
    (num_atoms, C, 15) parts. Index 0 is l=0, indices 1-15 are l=1,2,3.
    """
    return node_feats[:, :, 0], node_feats[:, :, 1:]


def get_l1_block(node_feats: np.ndarray, pool_fn) -> np.ndarray:
    """
    Pool node_feats, extract the l=1 slice -> (num_channels, 3).

    Args:
        node_feats: (num_atoms, C, 16) from one interaction layer.
        pool_fn: callable(node_feats) -> (C, 16) pooled features.
    """
    pooled = pool_fn(node_feats)  # (C, 16)
    _, higher_order = split_scalar_and_higher_order(pooled[None, :, :])
    return higher_order[0][:, L_SLICES[1]]  # (C, 3)


# --- Pooling ---

def pool_whole_molecule(node_feats: np.ndarray) -> np.ndarray:
    """Average all atoms' features. Returns (C, 16)."""
    return node_feats.mean(axis=0)


def pool_stereocentre(node_feats: np.ndarray, mol: Chem.Mol) -> np.ndarray:
    """Average stereocentre atom + its direct neighbours."""
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    if not chiral:
        raise ValueError("No stereocentre found.")
    idx = chiral[0][0]
    atom = mol.GetAtomWithIdx(idx)
    neighbours = [n.GetIdx() for n in atom.GetNeighbors()]
    return node_feats[[idx] + neighbours].mean(axis=0)


def pool_single_atom(node_feats: np.ndarray, atom_idx: int) -> np.ndarray:
    """Single atom's own features, no averaging."""
    return node_feats[atom_idx]


def find_stereocentre_idx(mol: Chem.Mol) -> int:
    """Return the index of the first stereocentre."""
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    if not chiral:
        raise ValueError("No stereocentre found.")
    return chiral[0][0]


def find_far_control_atom(mol: Chem.Mol) -> int:
    """
    Pick the atom topologically farthest from the stereocentre, excluding
    all stereocentres. Useful as a negative control: the pseudoscalar should
    have large magnitude near the stereocentre and near-zero far away.
    """
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    if not chiral:
        raise ValueError("No stereocentre found.")
    stereo_set = {idx for idx, _ in chiral}
    ref = sorted(stereo_set)[0]
    dist_matrix = Chem.GetDistanceMatrix(mol)
    for candidate in np.argsort(-dist_matrix[ref]):
        candidate = int(candidate)
        if candidate not in stereo_set:
            return candidate
    raise ValueError("Every atom is a stereocentre.")
