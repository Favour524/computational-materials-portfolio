import ssl
# Bypass local SSL certificate verification for downloads
ssl._create_default_https_context = ssl._create_unverified_context


import numpy as np
from ase.io import read
from phonopy import Phonopy
# Use the core PhonopyAtoms class directly
from phonopy.structure.atoms import PhonopyAtoms 
from mace.calculators import mace_mp
from ase import Atoms  # Import native ASE Atoms for force tracking

# 1. Read your CIF file cleanly using ASE
unitcell_ase = read("crystal.cif")

# 2. Extract arrays from ASE and convert directly to PhonopyAtoms
unitcell = PhonopyAtoms(
    symbols=unitcell_ase.get_chemical_symbols(),
    positions=unitcell_ase.get_positions(),
    cell=unitcell_ase.get_cell()
)

# 3. Define your 2x2x2 supercell matrix
supercell_matrix = [[2, 0, 0], 
                    [0, 2, 0], 
                    [0, 0, 2]]

# Initialize your phonon calculation smoothly
phonon = Phonopy(unitcell, supercell_matrix, primitive_matrix="auto")

# 4. Generate displacements natively in memory
phonon.generate_displacements(distance=0.01)
supercells = phonon.supercells_with_displacements

print(f"Generated {len(supercells)} displaced supercells for calculation.")

# 5. Initialize your MACE-torch Calculator on CPU
calc = mace_mp(model="mace_medium.model", device="cpu")

# 6. Loop through the supercells and calculate forces
all_forces = []
for idx, sc in enumerate(supercells):
    # Direct mapping back to native ASE structure for your MACE calculator
    ase_sc = Atoms(
        symbols=sc.symbols, 
        positions=sc.positions, 
        cell=sc.cell,
        pbc=True
    )
    ase_sc.calc = calc
    
    # Extract forces and append
    forces = ase_sc.get_forces()
    all_forces.append(forces)
    print(f"Computed forces for supercell {idx + 1}/{len(supercells)}")

# 7. Feed the computed force sets back into Phonopy
phonon.forces = all_forces
phonon.produce_force_constants()  # <-- Change this method name here!

# 8. Save everything as a single phonopy.yaml file
phonon.save("phonopy.yaml")
print("Successfully generated phonopy.yaml with all MACE force constants!")
