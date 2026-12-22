from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read, write
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from mace.calculators import mace_mp
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

# 1. Load your crystal and attach MACE with float64 (crucial for accurate phonons)
atoms = read("crystal.cif")
calc = mace_mp(model="mace_medium.model", device="cpu", default_dtype="float64")
atoms.calc = calc

# 2. Relax both atomic positions and lattice vectors until forces < 0.001 eV/A
print("Relaxing unit cell and atomic positions...")
fcf = FrechetCellFilter(atoms)
opt = BFGS(fcf, logfile="relaxation.log")
opt.run(fmax=0.001)
write("relaxed_crystal.cif", atoms)
print("Relaxation complete! Saved to relaxed_crystal.cif.")

# 3. Convert the RELAXED ASE Atoms to PhonopyAtoms
unitcell = PhonopyAtoms(
    symbols=atoms.get_chemical_symbols(),
    positions=atoms.get_positions(),
    cell=atoms.get_cell()
)

# 4. Initialize Phonopy (2x2x2 supercell) and generate displacements
supercell_matrix = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
phonon = Phonopy(unitcell, supercell_matrix, primitive_matrix="auto")
phonon.generate_displacements(distance=0.01)
supercells = phonon.supercells_with_displacements
print(f"Generated {len(supercells)} displaced supercells.")

# 5. Calculate forces on each displaced supercell
all_forces = []
for idx, sc in enumerate(supercells):
    ase_sc = Atoms(
        symbols=sc.symbols,
        positions=sc.positions,
        cell=sc.cell,
        pbc=True
    )
    ase_sc.calc = calc
    all_forces.append(ase_sc.get_forces())
    print(f"Computed forces for supercell {idx + 1}/{len(supercells)}")

# 6. Build force constants, G-F-Q-Z-G band structure, and Projected DOS
phonon.forces = all_forces
phonon.produce_force_constants()

path = [[
    [0.0, 0.0, 0.0],  # G
    [0.0, 0.5, 0.0],  # F
    [0.0, 0.5, 0.5],  # Q
    [0.0, 0.0, 0.5],  # Z
    [0.0, 0.0, 0.0],  # G
]]
labels = ["G", "F", "Q", "Z", "G"]

qpoints, connections = get_band_qpoints_and_path_connections(path, npoints=101)
phonon.run_band_structure(qpoints, path_connections=connections, labels=labels)
band_dict = phonon.get_band_structure_dict()

# Compute Projected DOS (PDOS) on a 20x20x20 mesh
mesh_grid = tuple((20, 20, 20))
phonon.run_mesh(mesh_grid, with_eigenvectors=True, is_mesh_symmetry=False)
phonon.run_projected_dos()
pdos_dict = phonon.get_projected_dos_dict()

# 7. Plot wide Dispersion (Left) + Elemental PDOS (Right)
ratios = tuple((2.5, 1))
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(9.5, 4.8), sharey=True,
    gridspec_kw={'width_ratios': ratios, 'wspace': 0.06}
)

# Left Panel: Wide Phonon Dispersion
distances_list = band_dict['distances']
frequencies_list = band_dict['frequencies']

for dist_seg, freq_seg in zip(distances_list, frequencies_list):
    for band in freq_seg.T:
        ax1.plot(dist_seg, band, color='#d62728', linewidth=1.5)

# Grab exact start point and end point of each of the 4 segments
special_points = [float(distances_list[0][0])] + [float(seg[-1]) for seg in distances_list]
for pt in special_points:
    ax1.axvline(pt, color='black', linestyle='-', linewidth=0.8)

ax1.axhline(0, color='black', linestyle='--', linewidth=1.0)
ax1.set_xticks(special_points)
ax1.set_xticklabels(labels, fontsize=12, fontweight='bold')
ax1.set_xlim(special_points[0], special_points[-1])
ax1.set_ylabel("Frequency (THz)", fontsize=12, fontweight='bold')
ax1.set_title("Phonon Dispersion", fontsize=12, fontweight='bold')


# Right Panel: Elemental PDOS
freq_dos = pdos_dict['frequency_points']
pdos = pdos_dict['projected_dos']
symbols = phonon.primitive.symbols

colors = {'Al': '#1f77b4', 'Fe': '#2ca02c', 'H': '#ff7f0e', 'Zr': '#9467bd', 'Na': '#8c564b', 'Mg': '#e377c2'}
for el in dict.fromkeys(symbols):
    el_dos = sum(pdos[i] for i, s in enumerate(symbols) if s == el)
    ax2.plot(el_dos, freq_dos, label=el, color=colors.get(el, 'purple'), linewidth=1.6)

ax2.axhline(0, color='black', linestyle='--', linewidth=1.0)
ax2.set_xlabel("PDOS", fontsize=12, fontweight='bold')
ax2.set_title("PDOS", fontsize=12, fontweight='bold')
ax2.set_xlim(left=0)
ax2.legend(loc='upper right', frameon=True, fontsize=10)

plt.tight_layout()
plt.savefig("PDOS.png", dpi=300)
plt.show()
