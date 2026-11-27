def property_update(candidates_df):
    """ Create the H-rich smiles string from the H-lean candidate, then calculate the difference in mols of hydrogen and percentage weight hydrogen.
    Parameters:
        candidates_df (Pandas.DataFrame): contains "generated_smiles" column and "novel" column.
    Returns:
        property_updated_df (Pandas.DataFrame): the same columns as candidates_df plus "n_H2" and "pwt_H2".
    """
    # Create the h_rich_smiles from the h_lean_smiles
    atomic_numbers = [6, 7, 8, 15, 16] # Reduce bonds between C, O, N
    for idx, row in candidates_df.iterrows():
        if row["generated_smiles"]:
            h_lean_smiles = row["generated_smiles"]

            # Initialise the molecule
            mol = Chem.MolFromSmiles(h_lean_smiles)
            Chem.Kekulize(mol, clearAromaticFlags=True)

            # Find the number of H atoms in the h_lean
            nH_lean = mol.GetNumAtoms(onlyExplicit=False) - mol.GetNumHeavyAtoms()

            # Find the molecular weight of h_lean
            mw_lean = Descriptors.MolWt(mol)

            # Convert double bonds between chosen elements to single bonds
            if mol:
                for bond in mol.GetBonds():
                    atom1 = bond.GetBeginAtom()
                    atom2 = bond.GetEndAtom()
                    if atom1.GetAtomicNum() in atomic_numbers and atom2.GetAtomicNum() in atomic_numbers:
                        if bond.GetBondType() == Chem.BondType.DOUBLE or bond.GetBondType() == Chem.BondType.TRIPLE:
                            bond.SetBondType(Chem.BondType.SINGLE)
            else:
                print(f'Could not initialise molecule: {h_lean_smiles}.')

            # Find the number of H atoms in the h_rich
            rich_with_H = Chem.AddHs(mol)
            nH_rich = rich_with_H.GetNumAtoms(onlyExplicit=False) - rich_with_H.GetNumHeavyAtoms()
            Chem.SanitizeMol(mol)
            h_rich_smiles = Chem.MolToSmiles(mol)

            # Find the molecular weight of h_rich
            mw_rich = Descriptors.MolWt(h_rich)

            # Calculate % weight hydrogen
            pwt = 100 * ((mw_rich - mw_lean) / mw_rich)

            # Populate the new columns
            row["h_rich_smiles"] = h_rich_smiles
            row["n_H2"] = int(nH_rich - nH_lean)
            row["pwt_H2"] = float(pwt)

            # Output the updated dataframe
            return candidates_df
