from ase.io.cube import read_cube_data
import matplotlib.pyplot as plt

# Read a localized 3D electron grid file
data, atoms = read_cube_data("crystal_elf.cube")

# Extract a 2D slice at half the Z-axis grid height to conserve 4GB RAM
z_slice = data[:, :, data.shape[2] // 2]

plt.imshow(z_slice, cmap="jet", origin="lower")
plt.colorbar(label="ELF Value (0 to 1)") # 1 = Strong Covalent/Lone Pair
plt.savefig("ELF_2D_Slice.png")
