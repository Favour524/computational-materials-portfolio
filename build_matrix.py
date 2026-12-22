import phonopy

# 1. Load the file containing your 36 MACE calculated forces
print("Loading your structural dataset...")
phonon = phonopy.load("phonopy.yaml")

# 2. Force the internal Symfc engine to convert those forces into a full constants matrix
print("Generating the harmonic force constants matrix...")
phonon.produce_force_constants()

# 3. Save the matrix directly back into the file so Phonopy can read it forever
print("Saving the matrix back into phonopy.yaml...")
phonon.save("phonopy.yaml")
print("SUCCESS! Your master file now has the complete matrix.")
