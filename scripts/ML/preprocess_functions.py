# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 19:35:15 2025

@author: adamc
"""
import numpy as np
import os
import re
import pandas as pd
import numpy as np
def get_onsite_atom_potentials(charges, coords):
    potentials=np.zeros(len(charges))
    E_fields=np.zeros((len(charges),3))
    for j in range(len(charges)):
        potentials[j], E_fields[j] = atomic_centre_potential(j, charges, coords)
    return potentials,E_fields

def calc_FSD_matrices(mo_eigenvals, mo_coeffs, elements):
    C = mo_coeffs
    E_diag = np.diag(mo_eigenvals)
    n_occ = sum(elements)//2+sum(elements)%2
    C_occ = C[:, 0:n_occ]
    C_occT = C_occ.T
    
    S = np.linalg.inv(C @ C.T)
    F = S @ C @ E_diag @ C.T @ S
    D = 2*(C_occ @ C_occT)
    
    return F, S, D


def dist3d(coords_1, coords_2):
    squared_dist = np.sum((coords_1-coords_2)**2, axis=0)
    dist = np.sqrt(squared_dist)
    return dist

def vector_dist3d(coords_1, coords_2):
    dists_components = np.array([coords_1[0]-coords_2[0],
                                 coords_1[1]-coords_2[1],
                                 coords_1[2]-coords_2[2]]) 
    return dists_components

def calc_mulliken_charge(S, D, elements):
    #sum over corresponding AOs, 4 for C, N, O and 1 for H
    # ZINDO minimal basis set
    n_elements = len(elements)
    SD = S*D
    gop = np.zeros(len(SD)) # Gross orbital population
    for i in range(len(gop)): gop[i]=sum(SD[i,:])
    mul_charges=np.zeros(len(elements))
    start_idx = 0
    basis_list=[]
    for i in range(len(elements)):
        if elements[i] > 2: #sum over corresponding AOs, 9 for C, N, O and 2 for H
            basis = 4
            basis_orbs=["S","X","Y","Z"]
        elif elements[i] == 1:
            basis = 1
            basis_orbs=["S"]
        else:
            print("Undefined atom type")
            
        end_idx = start_idx+basis
        mul_charges[i] = elements[i] - sum(gop[start_idx:end_idx])
        start_idx=end_idx
        basis_list=basis_list+basis_orbs
    return mul_charges, gop, basis_list

def atomic_centre_potential(atom_idx, charges, coords):
    """
    Calculates potential at an atomic site due to superposition of potentials
    for all other atoms in the molecule.
    To Do:
        - Add a local neighbourhood cutoff
        
    Parameters
    ----------
    atom_idx : int
        DESCRIPTION.
    charges : TYPE
        DESCRIPTION.
    coords : TYPE
        DESCRIPTION.

    Returns
    -------
    potential : TYPE
        DESCRIPTION.

    """
    atom_coords = np.tile(coords[atom_idx],(len(coords)-1,1))
    charges = np.delete(charges, atom_idx) # remove current atom from pot. calc.
    coords = np.delete(coords, atom_idx, 0)
    dists = dist3d(atom_coords.T,coords.T)
    potential = np.sum(charges/dists)
    dV_dx=charges/(dists**1.5)
    dists_xyz = vector_dist3d(atom_coords.T,coords.T)
    E_field_terms = dists_xyz*dists
    E_field = np.sum(E_field_terms,axis=1)
    

    return potential, E_field

def sum_particle_contributions_by_atom(data):
    atom_hole_totals = {}
    atom_elec_totals = {}
    
    for row in data:
        _, orbital_type, atom_id, _, hole_contrib, elec_contrib = row
        atom_key = atom_id  # e.g., '1(O)', '2(N)' — this uniquely identifies the atom
        hole_contrib,elec_contrib=float(hole_contrib),float(elec_contrib)
        if atom_key not in atom_hole_totals:
            atom_hole_totals[atom_key] = 0.0
        atom_hole_totals[atom_key] += hole_contrib
        if atom_key not in atom_elec_totals:
            atom_elec_totals[atom_key] = 0.0
        atom_elec_totals[atom_key] += elec_contrib

    # Return list of summed hole contributions per atom in order of appearance
    hole_contribs = [atom_hole_totals[k] for k in sorted(atom_hole_totals, key=lambda x: int(x.split('(')[0]))]
    ele_contribs = [atom_elec_totals[k] for k in sorted(atom_elec_totals, key=lambda x: int(x.split('(')[0]))]
    return hole_contribs,ele_contribs

def read_coords_from_log(log_path):
    """
    Read the original input geometry (atomic numbers + XYZ) from a Gaussian log.

    Parameters
    ----------
    log_path : str
        Path to the Gaussian .log file.

    Returns
    -------
    coords : np.ndarray, shape (N_atoms, 3)
        Cartesian coordinates in Angstrom.
    elements : np.ndarray, shape (N_atoms,)
        Atomic numbers.
    """
    coords = []
    elements = []
    with open(log_path, 'r') as f:
        for line in f:
            if "Input orientation:" in line:
                # skip until the header separator
                for line in f:
                    if line.strip().startswith('-----'):
                        break
                # skip the two header lines and the next separator
                next(f); next(f); next(f)
                # now read data until the closing dashes
                for data_line in f:
                    if data_line.strip().startswith('-----'):
                        return np.array(coords), np.array(elements)
                    parts = data_line.split()
                    if len(parts) >= 6:
                        elements.append(int(parts[1]))
                        coords.append([
                            float(parts[3]),
                            float(parts[4]),
                            float(parts[5])
                        ])
                break
    raise RuntimeError("‘Input orientation’ block not found in log.")  # :contentReference[oaicite:0]{index=0}

def read_mo_from_log(log_path):
    """
    Extract the MO eigenvalues and full coefficient matrix from a
    Gaussian log file by parsing the 'Molecular Orbital Coefficients'
    section (up to 'Density Matrix:').

    Parameters
    ----------
    log_path : str
        Path to the Gaussian .log file.

    Returns
    -------
    eigenvals : list of float
        All MO eigenvalues (in Hartree), length = number of MOs.
    coeffs : np.ndarray, shape (n_AO, n_MO)
        AO→MO coefficient matrix (rows = atomic orbitals, columns = MOs).
    """
    # 1) Slurp the file
    with open(log_path, 'r') as f:
        lines = f.readlines()

    # 2) Find the MO‐coeff block
    start = next((i+1 for i,l in enumerate(lines) if 'Molecular Orbital Coefficients:' in l), None)
    if start is None:
        raise RuntimeError("Couldn't find 'Molecular Orbital Coefficients:' in log.")
    end = next((i for i,l in enumerate(lines[start:], start) if 'Density Matrix:' in l), None)
    section = lines[start:end]

    eigenvals = []
    blocks = []

    # Header lines are _only_ digits (the MO indices), e.g. "   1   2   3   4   5"
    header_re = re.compile(r'^\s*\d+(?:\s+\d+)*\s*$')

    i = 0
    while i < len(section):
        # 3) Find the next header‐line of MO indices
        if not header_re.match(section[i]):
            i += 1
            continue

        # parse which MOs this block contains
        indices = [int(x) for x in section[i].split()]
        ncol = len(indices)
        i += 1

        # 4) Skip the element‐symbol line (e.g. "   O   O   O   O   O")
        while i < len(section) and re.match(r'^\s*[A-Z](?:\s+[A-Z])*\s*$', section[i]):
            i += 1

        # 5) Parse the Eigenvalues line
        if i < len(section) and 'Eigenvalues' in section[i]:
            parts = section[i].split('--',1)[1].split()
            block_eigs = [float(x.replace('D','E')) for x in parts]
            eigenvals.extend(block_eigs)
            i += 1
        else:
            raise RuntimeError(f"Expected 'Eigenvalues --' at line {start+i}")

        # 6) Read exactly n_AO rows of coefficients (until the next header or end)
        rows = []
        while i < len(section) and not header_re.match(section[i]):
            line = section[i].strip()
            if line:
                parts = section[i].split()
                # the _last_ ncol tokens on each row are the numeric coefficients
                coeff_tokens = parts[-ncol:]
                rows.append([float(x.replace('D','E')) for x in coeff_tokens])
            i += 1

        blocks.append(np.vstack(rows))

    if not eigenvals or not blocks:
        raise RuntimeError("Failed to parse any MO data from the log.")

    # 7) Stitch all the blocks together (horizontally)
    coeffs = np.hstack(blocks)
    return eigenvals, coeffs

def process_log(mol_id, main_dir):
    log_file_path=main_dir+'/'+mol_id+'_zindo.log'
    coords, elements   = read_coords_from_log(log_file_path)   
    e,c = read_mo_from_log(log_file_path)
    F,S,D=calc_FSD_matrices(e, c, elements)
    pots,fields=get_onsite_atom_potentials(elements, coords)
    mul,gop,basis_set = calc_mulliken_charge(S, D, elements)

    pattern = re.compile(r"Excited State\s+1:\s+(\w+)-\S+\s+([\d.]+)\s+eV\s+([\d.]+)\s+nm\s+f=([\d.]+)\s+<S\*\*2>=([\d.]+)")

    if os.path.isfile(log_file_path):
        with open(log_file_path, 'r') as file:
            # Search for the line that starts with "Excited State   1"
            for line in file:
                match = pattern.search(line)
                if match:
                    # Extracted data from the regex groups
                    state_type = match.group(1)
                    energy_ev = float(match.group(2))
                    wavelength_nm = float(match.group(3))
                    oscillator_strength = float(match.group(4))
                    s_squared = float(match.group(5))
                    # Append the data as a new row in the list
                    data=[mol_id, state_type, energy_ev, wavelength_nm, oscillator_strength, s_squared,
                                 coords, elements, basis_set, e, c, F, S, D, pots, fields, mul, gop]
    return data



from pathlib import Path
from typing import Union

# ---------- Helpers ----------



# Match either ZINC or MCULE id at the start of the filename
ID_RE = re.compile(r"^(ZINC\d+|MCULE-\d+)", re.IGNORECASE)

def extract_id(filename: str) -> str:
    """
    Extract a molecule ID from the filename.
    Handles:
      - ZINC000019125958_atom-particle-dens.out -> ZINC000019125958
      - MCULE-1004925317_atom-particle-dens.out -> MCULE-1004925317
    Falls back to the prefix before '_atom-particle-dens' if pattern expands later.
    """
    fname = Path(filename).name

    # 1) Preferred: regex for known ID prefixes
    m = ID_RE.search(fname)
    if m:
        return m.group(1).upper()

    # 2) Fallback: take everything before the known suffix chunk
    suffix = "_atom-particle-dens"
    if suffix in fname:
        return fname.split(suffix, 1)[0].upper()

    # 3) Last resort: take the chunk before the first underscore
    if "_" in fname:
        return fname.split("_", 1)[0].upper()

    raise ValueError(f"Could not find molecule ID in filename: {filename}")
            
def format_log_to_dataframe(path: Union[str, Path]) -> pd.DataFrame:
    """
    Reads a single .out log file, validates, formats, and returns it as a pandas DataFrame.
    
    This function encapsulates the entire process for a single file:
    1. Ensures the input path is a Path object.
    2. Extracts the molecule ID from the filename.
    3. Reads the CSV data into a DataFrame and validates the header.
    4. Adds the 'Molecule' column.
    5. Renames the 'Atom' column to 'AtomIndex(Element)'.
    6. Selects and reorders columns to the final format, dropping unnecessary ones.
    
    Args:
        path (Union[str, Path]): The file path to the .out log file.

    Returns:
        pd.DataFrame: A formatted DataFrame containing the log data.
    """
    EXPECTED_INPUT_COLUMNS = [
    "Basis", "Type", "Atom", "Shell", "Hole", "Electron", "Overlap", "Diff"
    ]
    
    OUTPUT_COLUMNS = [
        "Molecule", "Basis", "Type", "AtomIndex(Element)", "Shell", "Hole", "Electron"
        ]
    # Ensure path is a Path object to prevent AttributeError
    if not isinstance(path, Path):
        path = Path(path)

    molecule_id = extract_id(path.name)
    
    # First, perform a quick check on the header to ensure it matches expectations.
    with path.open(newline="") as f:
        header = f.readline().strip().split(',')
        if header != EXPECTED_INPUT_COLUMNS:
            raise ValueError(
                f"Unexpected header in {path}.\n"
                f"Found: {header}\n"
                f"Expected: {EXPECTED_INPUT_COLUMNS}"
            )
    
    # If the header is correct, read the entire CSV into a DataFrame.
    # We use `dtype=str` to ensure all data is read as strings initially.
    df = pd.read_csv(path, dtype=str)
    
    # Add the molecule ID
    df['Molecule'] = molecule_id
    
    # Rename the 'Atom' column
    df.rename(columns={"Atom": "AtomIndex(Element)"}, inplace=True)
    
    # Select and reorder columns, which also drops 'Overlap' and 'Diff'
    final_df = df[OUTPUT_COLUMNS]
    
    return final_df

# Create RDF
from math import sqrt, pi, exp

def get_zindo_nocc(elements):
    """Estimate number of occupied orbitals (n_occ) for ZINDO based on valence electrons."""
    # Approximate valence electrons per neutral atom
    valence_electrons = {
        1: 1,   # H
        6: 4,   # C
        7: 5,   # N
        8: 6,   # O
        9: 7,   # F
        15: 5,  # P
        16: 6,  # S
        17: 7,  # Cl
        35: 7,  # Br
        53: 7,  # I
        # Add more if needed
    }
    atom_charges, atom_frequencies = np.unique(elements, return_counts=True)
    num_valence_electrons = 0
    for z, count in zip(atom_charges, atom_frequencies):
        ve = valence_electrons.get(z, 0)
        if ve == 0:
            raise ValueError(f"Unknown valence electrons for atomic number {z}")
        num_valence_electrons += ve * count
    n_occ = num_valence_electrons // 2 + num_valence_electrons % 2
    return n_occ

        
def get_homo_lumo_coeffs(n_occ, coeffs):
    homo_eigvecs = coeffs[:,n_occ]
    lumo_eigvecs = coeffs[:,n_occ+1]
    return homo_eigvecs, lumo_eigvecs


def build_ao_atom_mapping(elements):
    """
    For a list of atomic numbers (elements), build AO-to-atom mapping based on expected AOs per atom.
    
    Parameters:
        elements: list or array of atomic numbers, one per atom
    
    Returns:
        ao_atom_indices: list of atom indices (len = total AOs)
    """
    ao_atom_indices = []
    for atom_idx, Z in enumerate(elements):
        if Z == 1:
            n_ao=1
        else:
            n_ao=4
        if n_ao is None:
            raise ValueError(f"No AO count defined for atomic number {Z}")
        ao_atom_indices.extend([atom_idx] * n_ao)
    return np.array(ao_atom_indices, dtype=int)
def aggregate_orbital_contributions_per_atom(mo_coeffs, ao_atom_indices):
    """
    Convert MO coefficients per AO to per-atom contributions by summing over orbitals.
    Parameters:
        mo_coeffs: (n_ao,) array of MO coefficients (e.g., for HOMO)
        ao_atom_indices: (n_ao,) array mapping each AO to an atom index (0 to n_atoms-1)
    Returns:
        atom_contributions: (n_atoms,) array of per-atom HOMO (or LUMO) contributions
    """
    n_atoms = max(ao_atom_indices) + 1
    atom_contributions = np.zeros(n_atoms)
    for ao_index, atom_index in enumerate(ao_atom_indices):
        atom_contributions[atom_index] += mo_coeffs[ao_index]**2  # square is typical
    return atom_contributions

def set_parameters(r_min=0.5,r_max=12,r_delta = 0.02,sigma = 0.05,threshold = 0.65):
    # define r grid
    r_intervals = int(round((r_max-r_min)/r_delta ))
    r_list = []
    for r in range(r_intervals+1):
        r = r_min + r*r_delta
        r_list.append(r)
    # define Gaussian constants
    g_norm = 1 / ( sigma*sqrt(2*pi) )
    g_const = 1 / ( 2* (sigma**2) )
    return r_list, g_norm, g_const, threshold



def calculate_f(coords,orbs,r_list,g_norm,g_const,threshold):
    # initialize
    final_f = []
    list_r_ij = []
    list_W_i_W_j = []
    N_atoms = len(orbs)
    x_coords,y_coords,z_coords=coords[:,0],coords[:,1],coords[:,2]
    # precompute r_ij
    ###############################
    try:
        for i in range(N_atoms-1):
            for j in range(i+1,N_atoms):
                # if i > N_atoms-4:
                #     print(i,j)
                r_ij = sqrt((x_coords[i]-x_coords[j])**2+(y_coords[i]-y_coords[j])**2+(z_coords[i]-z_coords[j])**2)
                W_i_W_j = orbs[i] * orbs[j]
                list_r_ij.append(r_ij)
                list_W_i_W_j.append(W_i_W_j)
    except Exception as error:
        print("i,j:",i,j)
        print("\nAn exception occurred:", error)
        print("Exception type:", type(error).__name__)
        exit(1)
    ###############################
    # calculate f
    try:
        for r in r_list:
            sum_ij = 0.0
            counter=0
            for a in range(N_atoms-1):
                for b in range(a+1,N_atoms):
                    if abs(r-list_r_ij[counter]) < threshold:
                        diff = r-list_r_ij[counter]
                        g_ij = (g_norm) * exp(-(diff*diff)*g_const)
                        sum_ij = sum_ij + list_W_i_W_j[counter]*g_ij
                    counter=counter+1
            final_f.append(sum_ij)
    except Exception as error:
        print("i,j:",a,b)
        print(r)
        print("counter")
        print("\nAn exception occurred:", error)
        print("Exception type:", type(error).__name__)
        exit(1)
    final_f = np.array(final_f)
    ###############################
    return final_f


###############


from typing import List, Optional

import torch

from torch_geometric.data import Data,Dataset

from rdkit import Chem

from rdkit.Geometry import Point3D
from xyz2mol import xyz2mol


import traceback


class MoleculeDataset(Dataset):
    """
    Single-molecule PyTorch Geometric Dataset.
    Call with a single `data_dict` instead of a dataframe row.
    """
    def __init__(self,
                 data_dict: dict,
                 extra_feature_headers: Optional[List[str]] = None):
        super().__init__()
        self.data_dict = data_dict
        self.extra_feature_headers = extra_feature_headers or None

        # categorical vocabularies (unchanged)
        self.symbols = [
            'H', 'B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'As', 'Se', 'Br',
            'Te', 'I', 'At', 'other'
        ]
        self.hybridizations = [
            Chem.rdchem.HybridizationType.S,
            Chem.rdchem.HybridizationType.SP,
            Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3,
            Chem.rdchem.HybridizationType.SP3D,
            Chem.rdchem.HybridizationType.SP3D2,
            'other',
        ]
        self.stereos = [
            Chem.rdchem.BondStereo.STEREONONE,
            Chem.rdchem.BondStereo.STEREOANY,
            Chem.rdchem.BondStereo.STEREOZ,
            Chem.rdchem.BondStereo.STEREOE,
        ]

        # Build exactly one Data object up front
        self._data = self._build_single_data(self.data_dict)
    def _build_single_data(self, row: dict) -> Data:
        # ----- Extra per-atom features -----
        if self.extra_feature_headers is not None:
            try:
                feature_columns = [row[h] for h in self.extra_feature_headers]
                # list of tuples, one per atom
                extra_features_list = list(zip(*feature_columns))
            except Exception as e:
                raise ValueError(f"Failed assembling extra features {self.extra_feature_headers}: {e}")
        else:
            extra_features_list = None
    
        # ----- Elements: force pure Python ints (avoid numpy.int64 for RDKit) -----
        elements_raw = row['elements']
        if len(elements_raw) == 0:
            raise ValueError("Empty elements list.")
        elements_seq = elements_raw.tolist() if hasattr(elements_raw, "tolist") else elements_raw
        elements = [int(z) for z in elements_seq]  # UNCONDITIONAL coercion
    
        # ----- Coords: force plain floats (avoid np.float32 objects) -----
        coords_np = np.asarray(row['coords'], dtype=float)
        coords = coords_np.tolist()
    
        # (Optional) sanity for per-atom extras length
        if extra_features_list is not None and len(extra_features_list) != len(elements):
            raise ValueError(
                f"Per-atom extra features length {len(extra_features_list)} "
                f"!= number of atoms {len(elements)}"
            )
    
        # ----- Build RDKit mol from xyz2mol (returns a list) -----
        try:
            mol_list = xyz2mol(atoms=elements, coordinates=coords)
            if not mol_list or mol_list[0] is None:
                raise ValueError("xyz2mol returned no molecule")
            mol = mol_list[0]
        except Exception as e:
            raise ValueError(f"xyz2mol failed: {e}")
    
        # Add explicit Hs to mirror your original pipeline
        mol = Chem.AddHs(mol)
    
        # ----- Sanity: RDKit atom order vs provided elements -----
        rdkit_elements = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        if len(rdkit_elements) != len(elements):
            raise ValueError(f"Atom count mismatch after AddHs: RDKit {len(rdkit_elements)} vs input {len(elements)}")
        for j, (z_rd, z_in) in enumerate(zip(rdkit_elements, elements)):
            assert z_rd == int(z_in), f"Atom {j} mismatch: RDKit {z_rd} vs input {z_in}"
    
        # ----- Attach coordinates as conformer -----
        if len(coords) != mol.GetNumAtoms():
            raise ValueError(f"Coords length {len(coords)} != number of atoms {mol.GetNumAtoms()}")
        conf = Chem.Conformer(mol.GetNumAtoms())
        for j, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(j, Point3D(float(x), float(y), float(z)))
        mol.RemoveAllConformers()
        mol.AddConformer(conf)
        pos = torch.tensor(coords, dtype=torch.float32)
    
        # ----- Node & edge features -----
        try:
            x, edge_index, edge_attr = self.get_mol_features(mol, extra_features=extra_features_list)
        except Exception as error:
            raise RuntimeError(
                "Featurisation failed:\n"
                f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
            )

        # ----- Targets & optional fields -----
        # e_zindo/e_tddft may be scalar or length-1 arrays
        def _scalar(v):
            if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 1:
                return float(v[0])
            return float(v)

        e_zindo = torch.tensor([_scalar(row.get('e_zindo', 0.0))], dtype=torch.float32)
        e_tddft = torch.tensor([_scalar(row.get('e_tddft', 0.0))], dtype=torch.float32)

        smiles = row.get('smiles', None)
        mol_id = row.get('mol_id', 'mol_0')

        # Optional extras
        mfp = row.get('morgan_fp', row.get('MorganFP', None))
        mfp_t = torch.tensor(mfp, dtype=torch.float32) if mfp is not None else None

        rdf_homo = row.get('rdf_homo', None)
        rdf_lumo = row.get('rdf_lumo', None)
        rdf      = row.get('rdf', None)  # if you keep a single RDF vector

        data_kwargs = dict(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            e_zindo=e_zindo,
            y=e_tddft,
            z=torch.tensor(elements, dtype=torch.long),
            pos=pos,
            smiles=smiles,
            name=mol_id,
            idx=0,
        )

        if mfp_t is not None:
            data_kwargs["morganfp"] = mfp_t
        if rdf_homo is not None:
            data_kwargs["rdf_homo"] = torch.tensor(rdf_homo, dtype=torch.float32)
        if rdf_lumo is not None:
            data_kwargs["rdf_lumo"] = torch.tensor(rdf_lumo, dtype=torch.float32)
        if rdf is not None:
            data_kwargs["rdf"] = torch.tensor(rdf, dtype=torch.float32)

        return Data(**data_kwargs)

    def get_mol_features(self, mol, extra_features=None):
        xs = []

        for idx, atom in enumerate(mol.GetAtoms()):
            symbol = [0.] * len(self.symbols)
            try:
                symbol_idx = self.symbols.index(atom.GetSymbol())
            except ValueError:
                symbol_idx = self.symbols.index("other")
            symbol[symbol_idx] = 1.

            degree = [0.] * 6
            degree[min(atom.GetDegree(), 5)] = 1.
            formal_charge = atom.GetFormalCharge()
            radical_electrons = atom.GetNumRadicalElectrons()

            hybridization = [0.] * len(self.hybridizations)
            hybrid = atom.GetHybridization()
            try:
                if atom.GetSymbol() == 'H' and hybrid == Chem.rdchem.HybridizationType.UNSPECIFIED:
                    hybridization[0] = 1.
                elif atom.GetSymbol() != 'H' and hybrid == Chem.rdchem.HybridizationType.UNSPECIFIED:
                    hybridization[-1] = 1.
                else:
                    hybridization[self.hybridizations.index(hybrid)] = 1.
            except Exception:
                # keep zeros if something unexpected
                pass

            aromaticity = 1. if atom.GetIsAromatic() else 0.

            hydrogens = [0.] * 5
            hydrogens[min(atom.GetTotalNumHs(), 4)] = 1.

            chirality = 1. if atom.HasProp('_ChiralityPossible') else 0.
            chirality_type = [0.] * 2
            if atom.HasProp('_CIPCode'):
                try:
                    chirality_type[['R', 'S'].index(atom.GetProp('_CIPCode'))] = 1.
                except ValueError:
                    pass

            feature_vector = (
                symbol + degree + [formal_charge] +
                [radical_electrons] + hybridization + [aromaticity] +
                hydrogens + [chirality] + chirality_type
            )

            if extra_features is not None:
                feature_vector += list(extra_features[idx])

            xs.append(torch.tensor(feature_vector, dtype=torch.float32))

        x = torch.stack(xs, dim=0)

        # --- Edges ---
        edge_indices, edge_attrs = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edge_indices += [[i, j], [j, i]]

            bond_type = bond.GetBondType()
            single = 1. if bond_type == Chem.rdchem.BondType.SINGLE else 0.
            double = 1. if bond_type == Chem.rdchem.BondType.DOUBLE else 0.
            triple = 1. if bond_type == Chem.rdchem.BondType.TRIPLE else 0.
            aromatic = 1. if bond_type == Chem.rdchem.BondType.AROMATIC else 0.
            conjugation = 1. if bond.GetIsConjugated() else 0.
            ring = 1. if bond.IsInRing() else 0.

            stereo = [0.] * 4
            try:
                stereo[self.stereos.index(bond.GetStereo())] = 1.
            except ValueError:
                pass

            eattr = torch.tensor([single, double, triple, aromatic, conjugation, ring] + stereo, dtype=torch.float32)
            edge_attrs += [eattr, eattr]

        if len(edge_attrs) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 10), dtype=torch.float32)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.stack(edge_attrs, dim=0)

        return x, edge_index, edge_attr

    # ---- Dataset API for PyTorch/pyG ----
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError("Single-molecule dataset: idx must be 0")
        return self._data
    
def calc_rhoc(x,y):
    ''' 
    Concordance Correlation Coefficient
    https://nirpyresearch.com/concordance-correlation-coefficient/
    '''
    sxy = np.sum((x - x.mean())*(y - y.mean()))/x.shape[0]
    rhoc = 2*sxy / (np.var(x) + np.var(y) + (x.mean() - y.mean())**2)
    return rhoc

def save_full_output(mol_id: str, text_block: str, save_dir: str):
    """
    Save the entire text block (multi-line output) to a .txt file named after the molecule ID.
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{mol_id}.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(text_block)
    print(f"Full output saved to {save_path}")


def save_prediction_values(mol_id: str, pred_avg: float, pred_err: float, save_dir: str):
    """
    Save only the average and error values (comma-separated) to a .txt file.
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{mol_id}.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"{pred_avg:.4f},{pred_err:.4f}")
    print(f"Prediction values saved to {save_path}")