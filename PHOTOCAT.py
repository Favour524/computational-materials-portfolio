import numpy as np
import matplotlib.pyplot as plt

# 1. DATA INITIALIZATION (Updated with calculated values)
compounds = ["AgO", "Ni@AgO", "NiO", "Ag@NiO"]

# Calculated Electronegativity-based Band Edges (eV vs. NHE for Eg = 0 eV)
# E_CB = E_VB = chi_compound - 4.5
vbm = np.array([1.487, 1.461, 1.142, 1.155])
cbm = np.array([1.487, 1.461, 1.142, 1.155])

# 2. FIGURE SETUP
fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(len(compounds))
marker_width = 0.4  # Width of the band edge horizontal line marker

# 3. PLOT BAND EDGES (Represented as level markers for zero bandgap)
for i in range(len(compounds)):
    # Draw horizontal line marker for E_CB / E_VB level
    ax.hlines(y=vbm[i], xmin=x[i] - marker_width/2, xmax=x[i] + marker_width/2,
              colors='#2c3e50', linewidth=3, zorder=4)
    
    # Add floating text labels for exact potential values
    ax.text(x[i], vbm[i] - 0.08, f"+{vbm[i]:.3f} V", ha='center', va='bottom',
            fontweight='bold', fontsize=10, color='#2c3e50')

# 4. WATER REACTION REDOX LINES & VISUAL STYLING
ax.set_title("Absolute Band Edge Alignment ($E_g = 0$ eV)", fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(compounds, rotation=0, fontsize=11, fontweight='bold')
ax.grid(axis='y', linestyle=':', alpha=0.6, zorder=0)

# Standard Water Splitting Thermodynamic Potentials (pH = 0)
ax.axhline(0.0, color='darkgreen', linestyle='--', linewidth=1.4, label=r'H$^+$/H$_2$ (0.00 V)')
ax.axhline(1.23, color='darkblue', linestyle='--', linewidth=1.4, label=r'O$_2$/H$_2$O (+1.23 V)')

# Standard Electrochemistry View: Invert Y-axis (Negative potentials on top)
ax.set_ylim(2.5, -0.5)

# Shared Axis Labels & Customizations
ax.set_ylabel("Potential vs. NHE (V)", fontsize=12, fontweight='bold')
ax.legend(loc='lower left', framealpha=0.9, fontsize=10)

plt.tight_layout()
plt.savefig("band_edge_alignments_zero_gap.png", dpi=300)
print("Success! Updated alignment graph saved as 'band_edge_alignments_zero_gap.png'.")
plt.show()