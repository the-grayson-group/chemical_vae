import os
from pathlib import Path
import warnings
# Set these before TensorFlow / Keras are imported (which also happens during VAE import)
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
from rdkit import RDLogger
from rdkit.Chem import AllChem as Chem, Draw
from rdkit.Chem import Descriptors
from scipy.spatial import geometric_slerp
RDLogger.logger().setLevel(RDLogger.CRITICAL) # Stops RDKit printing a parse error for every decoded SMILES as most are not valid
from chemvae import mol_utils as mu

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "..", "models")
OUT_DIR = os.path.join(SCRIPT_DIR, "generation_outputs")

def load_vae(model_dir):
    """Load a trained model. TensorFlow must be configured before chemvae is imported."""
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    from chemvae.vae_utils import VAEUtils
    return VAEUtils(directory=model_dir)

def save_mol_grid(mols,out_path,legends=None,mols_per_row=5,sub_img_size=(250, 250)):
    """Save a grid image of RDKit molecules to out_path."""
    mols = list(mols)[:50] # RDKit has default limit of 50 molecules per grid
    if legends is not None:
        legends = [str(l) for l in list(legends)[:50]]
    img = Draw.MolsToGridImage(mols,molsPerRow=mols_per_row,subImgSize=sub_img_size, legends=legends)
    img.save(str(out_path))

def encodable_canonical_smiles(vae_model,smiles):
    """Return canonical SMILES if the model can encode this molecule, otherwise None."""
    if not isinstance(smiles,str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    canon = Chem.MolToSmiles(mol)
    # Will not be able to encode SMILES if longer than 'MAX_LEN' or if it contains a SMILES character unseen during training
    if len(canon) > vae_model.params["MAX_LEN"]:
        return None
    if any(ch not in vae_model.char_indices for ch in canon):
        return None
    return canon

def perturb_latent_point(z,n_points,noise_norm,constant_norm=False):
    """Return n_points perturbed copies of the latent point z, shape (n_points,hidden_dim).
    Each copy is displaced in a random direction by a distance of at most `noise_norm` (uniformly distributed), or by exactly `noise_norm` if constant_norm=True. 
    Unlike VAEUtils.perturb_z, the direction is normalized per row (not per full noise matrix) so the size of displacement does not depend on how many points are sampled.
    """
    z = np.atleast_2d(z)
    direction = np.random.normal(size=(n_points,z.shape[1]))
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    if constant_norm:
        amplitude = np.full((n_points,1),float(noise_norm))
    else:
        amplitude = np.random.uniform(0.0,noise_norm,size=(n_points,1))
    return z + amplitude * direction

def points_between(start_smiles: str, end_smiles: str, vae_model, n_points=5, decode_attempts=500):
    """Return decoded molecules at intermediate latent points between two SMILES.

    The returned DataFrame always includes both endpoints. Each successful
    intermediate decode adds one row, so the number of decoded points between
    the candidates = len(result) - 2.
    """
    if n_points < 0:
        raise ValueError("n_points must be non-negative")
    if decode_attempts < 1:
        raise ValueError("decode_attempts must be at least 1")

    start = encodable_canonical_smiles(vae_model, start_smiles)
    end = encodable_canonical_smiles(vae_model, end_smiles)
    if start is None or end is None:
        raise ValueError("Both candidate SMILES must be valid and encodable by this model.")

    molecule_smiles = [start, end]
    slerp_df = pd.DataFrame({'smiles': molecule_smiles, "slerp": [0.0, 1.0], "name": ["Start", "End"]})
    slerp_df["mol"] = slerp_df['smiles'].apply(mu.smiles_to_mol)
 
    X_mols = vae_model.smiles_to_hot(molecule_smiles, canonize_smiles=True)
    z_mols = vae_model.encode(X_mols)
    sphere_center = 0.5 * z_mols[0] + 0.5 * z_mols[1]
    start_mol_z = z_mols[0] - sphere_center
    end_mol_z = z_mols[1] - sphere_center
    norm_scale = np.linalg.norm(start_mol_z)
    if norm_scale > 0:
        start_mol_z /= norm_scale
        end_mol_z /= norm_scale

    for i in range(1, n_points + 1):
        fraction = i / (n_points + 1.0)
        if norm_scale == 0:
            z_slerped = sphere_center
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                z_slerped = geometric_slerp(start_mol_z, end_mol_z, fraction)
                z_slerped = z_slerped * norm_scale + sphere_center

        Z = np.tile(z_slerped, (decode_attempts, 1))
        X = vae_model.decode(Z)
        smiles = vae_model.hot_to_smiles(X, strip=True)
        df = vae_model.prep_mol_df(smiles, z_slerped)
        if len(df) == 0:
            print(f"Could not decode a valid molecule after {decode_attempts} attempts.")
            continue
        closest_mol = df.iloc[0]
        df_add = pd.DataFrame({"smiles": [closest_mol["smiles"]], "slerp": [fraction],
                               "name": [""], "mol": [closest_mol["mol"]]})
        slerp_df = pd.concat([slerp_df, df_add])
 
    slerp_df = slerp_df.sort_values("slerp")
    return slerp_df

def property_update(candidates_df):
    """ Create the H-rich smiles string from the H-lean candidate, then calculate the difference in mols of hydrogen and percentage weight hydrogen.
    Parameters:
        candidates_df (Pandas.DataFrame): contains "generated_smiles" column and "novel" column.
    Returns:
        property_updated_df (Pandas.DataFrame): the same columns as candidates_df plus "n_H2" and "pwt_H2".
    """
    # Create the h_rich_smiles from the h_lean_smiles
    atomic_numbers = [6, 7, 8] # Reduce bonds between C, O, N
    for idx, row in candidates_df.iterrows():
        if row["generated_smiles"]:
            h_lean_smiles = row["generated_smiles"]

            # Initialise the molecule
            mol = Chem.MolFromSmiles(h_lean_smiles)
            Chem.Kekulize(mol, clearAromaticFlags=True)

            # Find the number of H atoms in the h_lean
            n_heavy= mol.GetNumAtoms()
            mol_with_H = Chem.AddHs(mol)
            n_lean_with_H = mol_with_H.GetNumAtoms()
            nH_lean = n_lean_with_H - n_heavy

            # Find the molecular weight of h_lean
            mw_lean = Descriptors.MolWt(mol_with_H)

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
            # This can require two rounds of Chem.AddHs()
            hydrogenated = Chem.AddHs(mol)
            h_rich = Chem.AddHs(hydrogenated)
            n_rich_with_H = h_rich.GetNumAtoms()
            nH_rich = n_rich_with_H - n_heavy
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


        


def gen_from_good_candidates(input_csv,property_name,vae_model,smiles_col="SMILES",out_dir=None,opt_type="max",target=None,n_best=10,n_perturb=10,noise_norm=2.0,
                             constant_norm=False,n_decode=500,save_images=True,seed=42):
    """Generate new candidate molecules by perturbing and decoding the latent points of the best training molecules.
    Parameters:
        input_csv (str/Path): CSV with one SMILES column and the property column
        property_name (str): Column holding the property to optimize
        vae_model (VAEUtils): Loaded model, produced by calling load_vae()
        smiles_col (str): Name of the SMILES column in the CSV
        out_dir (str/Path): Where to write the CSVs (and images). Default: the folder of input_csv
        opt_type (str): 'max' (larger is better), 'min' (smaller is better) or 'target' (as close to `target` as possible). Default='max'.
        target (float): Required if opt_type='target'
        n_best (int): Number of top training molecules to use as starting points. Molecules the model can't encode and duplicate canonical SMILES are skipped.
        n_perturb (int): Number of perturbed latent points per starting molecule
        noise_norm (float): Maximum distance (L2,standardized latent units) of a perturbed point from the starting point
        constant_norm (bool): If True, every perturbation has distance exactly noise_norm, rather than taking a uniform draw of up to noise_norm
        n_decode (int): Number of times each perturbed point is decoded (the decoder is stochastic)
        save_images (bool): Whether to save one PNG grid of unique generated molecules per starting molecule
        seed (int): Optional seed for reproducibility    
    Returns:
        candidate_gen_csv (Path): Path to CSV containing the valid, generated candidates
        training_candidates_csv (Path): Path to CSV listing the selected 'best' candidates from the training dataset that were used as inputs for generation
    """
    if opt_type == "target" and target is None:
        raise ValueError("A numerical target must be specified if opt_type is set to 'target'")
    if seed is not None:
        np.random.seed(seed)
    input_csv = Path(input_csv).resolve()
    if out_dir is None:
        out_dir = input_csv.parent 
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(mode=0o775,parents=True,exist_ok=True)
    label = f"{property_name}_target_{target}" if opt_type == "target" else f"{property_name}_{opt_type}"
    candidate_gen_csv = out_dir / f"generated_candidates_{label}.csv"
    training_candidates_csv = out_dir / f"selected_training_candidates_{label}.csv"

    # Select best training points to use as inputs for generation
    input_df = pd.read_csv(input_csv)
    input_df_copy = input_df.copy() # preserve a copy of the original df for later
    missing = [c for c in (smiles_col,property_name) if c not in input_df.columns]
    if missing:
        raise KeyError(f"Column(s) {missing} not found in {input_csv}. "
                       f"Available columns: {list(input_df.columns)}")
    input_df[property_name] = pd.to_numeric(input_df[property_name],errors="coerce")
    input_df = input_df.dropna(subset=[smiles_col,property_name])
    prop = input_df[property_name]
    if opt_type == "max":
        score = -prop                      # maximizing == minimizing the negative
    elif opt_type == "min":
        score = prop
    else:
        score = abs(prop - target)
    input_df["score"] = score
    input_df_sorted = input_df.sort_values(by='score',ascending=True)
    
    # Select the required number of top candidates, skipping SMILES which cannot be encoded or which are duplicates
    selected_idx, selected_canon = [], [] 
    seen = set()
    n_skipped = 0
    for idx, smi in input_df_sorted[smiles_col].items():
        canon = encodable_canonical_smiles(vae_model,smi)
        if canon is None:
            n_skipped += 1
            continue
        if canon in seen:
            continue
        seen.add(canon)
        selected_idx.append(idx)
        selected_canon.append(canon)
        if len(selected_idx) == n_best:
            break
    if not selected_idx:
        raise ValueError("None of the training SMILES could be encoded by this model.")
    if n_skipped:
        print(f"Skipped {n_skipped} higher-ranked SMILES as the model cannot encode them or they were duplicates.")
    if len(selected_idx) < n_best:
        print(f"WARNING: only found {len(selected_idx)} encodable, distinct candidates whereas {n_best} were requested.")
        
    best_df = input_df_sorted.loc[selected_idx].drop(columns="score").copy()
    best_df.insert(0,"input_candidate_index",np.arange(len(best_df)))
    best_df["canonical_smiles"] = selected_canon
    # Output selected input candidates to CSV
    best_df.to_csv(training_candidates_csv,index=False)

    # Encode the candidates, perturb and decode to generate new candidates
    records = []
    for cand_i, (input_smiles,input_prop) in enumerate(zip(selected_canon,best_df[property_name])):
        # Encode
        z_parent = vae_model.encode(vae_model.smiles_to_hot(input_smiles)) # shape (1,hidden_dim)
        # Perform desired number of perturbations
        z_perturbed = perturb_latent_point(z_parent,n_perturb,noise_norm,constant_norm)
        cand_records = []
        for pert_j, z_p in enumerate(z_perturbed):
            # Decode each perturbed point n_decode times
            Z = np.tile(z_p,(n_decode,1))
            decoded = vae_model.hot_to_smiles(vae_model.decode(Z),strip=True)
            # Just keep valid, de-duplicated molecules
            df = vae_model.prep_mol_df(decoded,z_parent)
            if len(df) == 0:
                continue
            df = df[df["mol"].apply(lambda m: m.GetNumAtoms() > 0)]
            if len(df) == 0:
                continue
            # Different points can decode to the same SMILES so combine these records
            df = df.assign(generated_smiles=df["mol"].apply(Chem.MolToSmiles))
            df = df.groupby("generated_smiles",as_index=False).agg(latent_distance_to_input=("distance","min"),n_decoded=("count","sum")) # If same generated SMILES, keep entry corresponding to closest distance to parent in latent space and sum up counts across instances
            for row in df.to_dict("records"):
                cand_records.append({"input_candidate_index":cand_i,"input_smiles":input_smiles,f"input_{property_name}":input_prop,"perturbation_index":pert_j,"generated_smiles":row["generated_smiles"],
                                     "latent_distance_to_input":float(row["latent_distance_to_input"]),"n_decoded":int(row["n_decoded"]),"novel": False if row["generated_smiles"] in input_df_copy["smiles"].values.tolist() else True})
        unique_gen = {r["generated_smiles"] for r in cand_records} # set so deduplicates
        n_new = len({r["generated_smiles"] for r in cand_records if r["novel"]})
        print(f"Input candidate {cand_i}: input SMILES {input_smiles}, ({property_name}={input_prop:.4g}): "
              f"{len(unique_gen)} unique valid molecules, {n_new} molecules generated which were different to the input")

        if save_images and cand_records:
            cand_df = pd.DataFrame(cand_records).sort_values("latent_distance_to_input").drop_duplicates("generated_smiles")
            save_mol_grid([Chem.MolFromSmiles(s) for s in cand_df["generated_smiles"]],out_dir/f"generated_from_candidate_{cand_i}_{label}.png",legends=[f"{d:.2f}" for d in cand_df["latent_distance_to_input"]])
        records.extend(cand_records)

    # Output generated candidates to CSV
    columns = ["input_candidate_index","input_smiles",f"input_{property_name}","perturbation_index","generated_smiles","latent_distance_to_input","n_decoded","novel"]
    final_gen_df = pd.DataFrame(records,columns=columns)
    final_gen_df = property_update(final_gen_df)
    final_gen_df.to_csv(candidate_gen_csv,index=False)
    print(f"Wrote {len(records)} rows to {candidate_gen_csv}")

    return candidate_gen_csv, training_candidates_csv

########################################
if __name__ == "__main__":
    os.makedirs(OUT_DIR,exist_ok=True)
    vae = load_vae(os.path.join(MODELS_DIR,"qm9"))
    gen_from_good_candidates(input_csv=os.path.join(SCRIPT_DIR,"test.csv"),property_name="homo",vae_model=vae,smiles_col="smiles",out_dir=OUT_DIR,opt_type="max",n_best=10,n_perturb=10,
                             noise_norm=2.0,n_decode=500,save_images=True,seed=42)
