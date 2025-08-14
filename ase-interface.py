# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: psi4_312
#     language: python
#     name: python3
# ---

# %%
import os
from io import StringIO
from pathlib import Path

from ase import Atoms
from ase.calculators.psi4 import Psi4
from ase.io import Trajectory, read
from ase.optimize import LBFGS
from ase.visualize import view
from rdkit import Chem
from rdkit.Chem.rdDistGeom import EmbedMolecule

# %% [markdown]
# ### Set ENV variables

# %%
if hasattr(locals(), "__file__"):
    DIRPATH_ROOT = Path(__file__).parent.resolve()
else:
    DIRPATH_ROOT = Path(os.getcwd()).resolve()

# Directory for storing scratch files
dirpath_psi4_scratch = DIRPATH_ROOT / ".psi4-scratch"
dirpath_psi4_scratch.mkdir(exist_ok=True)
os.environ["PSI_SCRATCH"] = str(dirpath_psi4_scratch)


# %%
def smi2atoms(smiles: str) -> Atoms:
    """
    Generate an ASE Atoms object from a SMILES string.
    Requires RDKit and ASE.
    """
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)

    EmbedMolecule(mol)  # use ETKDG
    # Write to XYZ in-memory
    xyz = Chem.MolToXYZBlock(mol)
    atoms = read(StringIO(xyz), format="xyz")
    assert isinstance(atoms, Atoms)
    return atoms


atoms = smi2atoms("O")  # water
atoms


# %% [markdown]
# ### Define psi4 calculator

# %%
calc = Psi4(
    method="wb97mv",
    basis="def2-tzvpd",
    memory="4GB",  # by default, 500MB
    num_threads=8,
    charge=0,
    multiplicity=1,
)
atoms.calc = calc

# %%
opt = LBFGS(atoms, logfile="h2o.log", trajectory="h2o.traj")
converted = opt.run(fmax=0.05, steps=1000)
print(f"coverged: {converted}")

# %%
atoms.calc.get_forces()

# %%
traj = Trajectory("./h2o.traj")
view(traj, viewer="ngl")
