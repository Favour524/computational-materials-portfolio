import phonopy
import numpy as np

# 1. Load your master phonopy.yaml file
print("Reading your master phonopy.yaml file...")
phonon = phonopy.load("phonopy.yaml")

# 2. ACTIVATE FORCE CONSTANTS IN MEMORY (This initializes the Dynamical Matrix!)
print("Activating force constants matrix...")
phonon.set_force_constants(phonon.force_constants)

# 3. Run mesh sampling
print("Computing mesh grids from existing force constants...")
phonon.run_mesh(mesh=[20, 20, 20])

# 4. Compute properties across your 0 to 1000 K spectrum limits
print("Evaluating free energies, entropies, and heat capacities...")
phonon.run_thermal_properties(t_min=0, t_max=1000, t_step=10)

# 5. Extract data arrays
thermal_dict = phonon.get_thermal_properties_dict()

temperatures = thermal_dict['temperatures']
free_energies = thermal_dict['free_energy']     # kJ/mol
entropies = thermal_dict['entropy']             # J/K/mol
heat_capacities = thermal_dict['heat_capacity'] # J/K/mol

# 6. Save to a clean data table file
output_filename = "final_extracted_thermo.txt"
with open(output_filename, "w") as out:
    out.write("Temperature (K) | Free Energy (kJ/mol) | Entropy (J/K/mol) | Cv (J/K/mol)\n")
    out.write("-" * 75 + "\n")
    for t, fe, s, cv in zip(temperatures, free_energies, entropies, heat_capacities):
        out.write(f"{t:15.1f} | {fe:20.4f} | {s:17.4f} | {cv:12.4f}\n")

print(f"\nSUCCESS! Your parameters are written to: '{output_filename}'")

# Display the 0 K Zero Point Energy immediately on screen
zpe_0k_kj = free_energies[0]
print(f"Zero-Point Energy (ZPE) at 0K: {zpe_0k_kj:.4f} kJ/mol")
print(f"Normalized ZPE in eV: {zpe_0k_kj * 0.010364:.4f} eV")
