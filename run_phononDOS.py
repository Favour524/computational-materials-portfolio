import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import gc  # Added for memory cleanup
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read
from mace.calculators import mace_mp
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from ase import Atoms

# 1. Load your crystal structure from Materials Studio
# Ensure "crystal.cif" matches your target formula (AlFe3H, AlFe2ZrH, AlFeZr2H, or AlZr3H)
ase_atoms = read("crystal.cif")

# =======================================================
# ASSIGN INITIAL MAGNETIC MOMENTS FOR METALLIC ELEMENTS
# =======================================================
magmoms = [0.0] * len(ase_atoms)

for i, atom in enumerate(ase_atoms):
    if atom.symbol == "Fe":
        magmoms[i] = 2.2   # Ferromagnetic spin for Iron
    elif atom.symbol == "Ni":
        magmoms[i] = 0.6   
    elif atom.symbol in ["Cu", "Al", "H", "Zr"]: # Added Zr here explicitly
        magmoms[i] = 0.0   

ase_atoms.set_initial_magnetic_moments(magmoms)

# 2. Convert ASE atoms format to Phonopy structure format
unitcell = PhonopyAtoms(
    symbols=ase_atoms.get_chemical_symbols(),
    scaled_positions=ase_atoms.get_scaled_positions(),
    cell=ase_atoms.get_cell()
)

# 3. Setup the Phonopy engine with a 2x2x2 supercell matrix (Safe for 4GB RAM)
phonon = Phonopy(unitcell, supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])
phonon.generate_displacements(distance=0.01)
supercells = phonon.supercells_with_displacements

# 4. Initialize the MACE Machine Learning potential calculator (mh-1 / omat_pbe)
calc = mace_mp(model="mh-1", head="omat_pbe", dispersion=False, device="cpu")

# 5. Calculate forces for each atomic displacement (With Memory Optimization)
print("Calculating forces via MACE... This will take a few minutes on your 4GB RAM.")
set_of_forces = []
for i, sc in enumerate(supercells):
    if sc is not None:
        ase_sc = Atoms(symbols=sc.symbols, scaled_positions=sc.scaled_positions, cell=sc.cell)
        ase_sc.calc = calc
        forces = ase_sc.get_forces()
        set_of_forces.append(forces)
        
        # Free memory aggressively to protect 4GB limit
        del forces
        if i % 2 == 0:
            gc.collect()

# 6. Feed the calculated forces back into Phonopy
phonon.forces = set_of_forces
phonon.produce_force_constants()

# =======================================================
# NEW: ADDED TOTAL PHONON DOS CALCULATION (FIXED FOR ARRAY SIZE)
# =======================================================
print("Calculating Phonon Density of States...")
phonon.run_mesh(mesh=[20, 20, 20])  # Core q-point sampling grid
phonon.run_total_dos()

# FIX: Use Phonopy's native writer to automatically avoid the array size mismatch
phonon.write_total_dos(filename="phonon_dos_origin.txt")
print("Success! DOS data saved to 'phonon_dos_origin.txt' for Origin.")

# Keep this line so the rest of your combined plot script continues to work perfectly!
dos_dict = phonon.get_total_dos_dict()

# 7. Define high-symmetry markers and generate 100 intermediate smooth points
marker_points = [
    [0.0, 0.0, 0.5],  # X 
    [0.5, 0.5, 0.0],  # R
    [0.5, 0.5, 0.5],  # M
    [0.0, 0.0, 0.0],  # G (Gamma)
    [0.0, 0.0, 0.5],  # R 
     
]
labels = ["X", "R", "M", "G", "R"]

q_path = []
for i in range(len(marker_points) - 1):
    start = np.array(marker_points[i])
    end = np.array(marker_points[i+1])
    segment = [start + (end - start) * t for t in np.linspace(0, 1, 100)]
    q_path.append(segment)

# Run the band structure
phonon.run_band_structure(q_path, with_eigenvectors=False)
band_dict = phonon.get_band_structure_dict()

# =======================================================
# 8. NEW UNIFIED PLOTTING (DISPERSION SIDE-BY-SIDE WITH DOS)
# =======================================================
# Creates a figure with a shared Y-axis (Frequency)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharey=True, 
                               gridspec_kw={'width_ratios': [3, 1]})

# --- Left Plot: Phonon Dispersion ---
distances = band_dict['distances']
frequencies = band_dict['frequencies']

for path_dist, path_freqs in zip(distances, frequencies):
    for i in range(path_freqs.shape[1]):
        ax1.plot(path_dist, path_freqs[:, i], color='blue', linewidth=1.5)

tick_positions = [distances[0][0]]
for path_dist in distances:
    tick_positions.append(path_dist[-1])

ax1.set_xlim(tick_positions[0], tick_positions[-1])
ax1.set_xticks(tick_positions)
ax1.set_xticklabels(labels)
ax1.set_ylabel("Frequency (THz)")
ax1.set_title("Phonon Dispersion")
ax1.grid(True, linestyle="--", alpha=0.5)

# Add vertical divider lines at high-symmetry tick markers
for tick in tick_positions:
    ax1.axvline(tick, color='gray', linestyle=':', alpha=0.7)

# --- Right Plot: Phonon Density of States (DOS) ---
# FIX: Extract matching columns directly from the saved file to guarantee equal lengths
dos_data = np.loadtxt("phonon_dos_origin.txt")
clean_frequencies = dos_data[:, 0]  # First column: Frequency
clean_dos = dos_data[:, 1]          # Second column: DOS Array

# Plot using the perfectly matched arrays
ax2.plot(clean_dos, clean_frequencies, color='red', linewidth=1.5)
ax2.set_xlabel("DOS")
ax2.set_title("Phonon DOS")
ax2.set_xlim(0, max(clean_dos) * 1.1)
ax2.grid(True, linestyle="--", alpha=0.5)

# Final formatting adjustments
plt.tight_layout()
plt.savefig("phonon_dispersion_with_dos.png", dpi=300)

# ==========================================
# DISPERSION TEXT EXPORT FOR ORIGIN
# ==========================================
all_distances = []
for path_dist in distances:
    all_distances.extend(path_dist)
all_distances = np.array(all_distances)

all_frequencies = []
for path_freqs in frequencies:
    all_frequencies.extend(path_freqs)
all_frequencies = np.array(all_frequencies)

num_bands = all_frequencies.shape[1]
header_text = "Distance_q\t" + "\t".join([f"Band_{i+1}" for i in range(num_bands)])
origin_data = np.hstack((all_distances.reshape(-1, 1), all_frequencies))

np.savetxt("phonon_data_origin.txt", origin_data, delimiter="\t", header=header_text, comments="")
print("Success! Raw dispersion data saved to 'phonon_data_origin.txt' for Origin.")
print("Origin Ticks Matrix (X-coordinates for your labels):", tick_positions)

plt.show()
