"""
QM9 chemvae demo, converted from a Jupyter notebook to run as a plain .py script.
 
What changed relative to the notebook version:
  * display(PandasTools.FrameToGridImage(...)) -> save_mol_grid(...), which saves a PNG and
    (optionally) shows it with matplotlib. IPython's display() only renders in a notebook.
  * Every figure is created with plt.figure()/plt.subplots(), saved to OUT_DIR as a PNG, and all
    windows are shown ONCE at the end (so the long computations are never blocked by a window).
  * The working directory is pinned to the script's folder so relative paths like ../models/qm9
    resolve no matter where you launch the script from.
  * Unused imports (pubchempy, IPython, PandasTools, RDConfig, mpl) removed.
"""
import os
import random
import warnings
 
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)                                   # make relative paths behave like the notebook
MODELS_DIR = "../models"                               # relative to SCRIPT_DIR; edit if needed
OUT_DIR = os.path.join(SCRIPT_DIR, "qm9_outputs")      # figures / molecule grids are saved here
SHOW_PLOTS = False                                      # False = only save PNGs, never open windows
os.makedirs(OUT_DIR, exist_ok=True)
 
# tensorflow backend (environment variables must be set before TF / keras are imported)
from os import environ
environ['KERAS_BACKEND'] = 'tensorflow'
environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
 
import matplotlib
# If no windows appear, uncomment ONE of these (it must come before importing pyplot):
# matplotlib.use("TkAgg")
# matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16})
print("Matplotlib backend:", matplotlib.get_backend())
if SHOW_PLOTS and matplotlib.get_backend().lower() == "agg":
    print("WARNING: 'Agg' is a non-interactive backend, so no windows will open. "
          "Figures are still saved to", OUT_DIR)
 
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
 
# vae stuff
from chemvae.vae_utils import VAEUtils
from chemvae import mol_utils as mu
 
# scientific py
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm
from scipy.spatial import geometric_slerp
 
# rdkit stuff
from rdkit import RDLogger
from rdkit.Chem import AllChem as Chem
from rdkit.Chem import Crippen, QED, Draw
#from rdkit.Contrib.SA_Score import sascorer
import sascorer

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)
 
seed = 42
np.random.seed(seed)
random.seed(seed)   # vae.random_molecules() uses Python's random module, not numpy's
 
# Helpers that replace notebook-only display behaviour
def finish_figure(name):
    """Save the current matplotlib figure to OUT_DIR. It stays open for the final plt.show()
    (or is closed immediately if SHOW_PLOTS is False)."""
    path = os.path.join(OUT_DIR, f"{name}.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved figure: {path}")
    if not SHOW_PLOTS:
        plt.close()
 
def save_mol_grid(mols, name, legends=None, mols_per_row=5, sub_img_size=(250, 250)):
    """Replacement for display(PandasTools.FrameToGridImage(...)).
    Draws a grid of RDKit molecules, saves it as a PNG and (optionally) shows it via matplotlib."""
    mols = list(mols)
    if legends is not None:
        legends = [str(l) for l in legends]
    img = Draw.MolsToGridImage(mols, molsPerRow=mols_per_row,
                               subImgSize=sub_img_size, legends=legends)
    path = os.path.join(OUT_DIR, f"{name}.png")
    img.save(path)
    print(f"Saved molecule grid: {path}")
    if SHOW_PLOTS:
        fig_w = min(img.width / 100, 16)           # cap the window width for very wide grids
        fig_h = fig_w * img.height / img.width
        plt.figure(figsize=(fig_w, fig_h))
        plt.imshow(img)
        plt.axis("off")
        plt.tight_layout()
 
# ----------------------------------------------------------------------------------------------
# Load models
# ----------------------------------------------------------------------------------------------
vae = VAEUtils(directory=os.path.join(MODELS_DIR, 'qm9'))
#vae_properties = VAEUtils(directory=os.path.join(MODELS_DIR, 'qm9_properties'))
 
 
######################
# Evaluate model metrics: validity, uniqueness, novelty
def eval_model(model):
    dataset_smiles = vae.random_molecules()
    dataset_smiles = set(dataset_smiles)
 
    z = np.random.randn(10000, 156)
    x = model.decode(z)
 
    gen_smiles = vae.hot_to_smiles(x, strip=True)
    valid_count = 0
    novel_count = 0
    valid_smiles = set()
    for smiles in gen_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            valid_count += 1
            valid_smiles.add(smiles)
            if smiles not in dataset_smiles:
                novel_count += 1
 
    print(f"Validity = {valid_count / len(gen_smiles)}")
    print(f"Uniqueness = {len(valid_smiles) / valid_count}")
    print(f"Novelty = {novel_count / len(valid_smiles)}")
 
print("Generative Model Metrics without property prediction:")
eval_model(vae)
#print("Generative Model Metrics with property prediction:")
#eval_model(vae_properties)
 
 
#####################################
# Kernel density estimate plot i.e. distribution of sampled molecules across each dimension of latent vector
# encode 5000 random molecules and plot a kernel density estimate of their latent representation
# to show that the latent variables follow a gaussian distribution
rand_5000_molecules = vae.random_molecules(size=5000)
X_rand_5000_molecules = vae.smiles_to_hot(rand_5000_molecules, canonize_smiles=True)
z_rand_5000_molecules = vae.encode(X_rand_5000_molecules)
plt.figure(figsize=(8, 5))
 
# For each dimension in the data, compute and plot the KDE
for dim in range(z_rand_5000_molecules.shape[1]):
    sns.kdeplot(z_rand_5000_molecules[:, dim], legend=False, color=sns.color_palette("husl", 156)[dim])
plt.title('KDE of each latent dimension (n=156)')
plt.tight_layout()
finish_figure("latent_kde")
 
 
################################
# Histogram of sampled molecules for 1 point in latent space.
# Distances of molecules from original query are shown by lines corresponding to right axis
# pick a random molecule from the dataset
molecule = vae.random_molecules(size=1)[0]
print(molecule)
X = vae.smiles_to_hot(molecule, canonize_smiles=True)
z = vae.encode(X)
decode_attempts = 200
 
Z = np.tile(z, (decode_attempts, 1))
X = vae.decode(Z)
smiles = vae.hot_to_smiles(X, strip=True)
df = vae.prep_mol_df(smiles, z)
 
if len(df) > 0:
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    colors = sns.color_palette("husl", len(df))
    bars = ax1.bar(df.index, df['frequency'] / df['frequency'].sum(), label='Frequency', color=colors)
 
    for bar, distance in zip(bars, df['distance']):
        ax2.hlines(distance, bar.get_x(), bar.get_x() + bar.get_width(), colors='black', linewidth=2)
 
    ax2.set_ylabel('z-Distance')
    ax1.set_ylabel('Normalized Frequency')
 
    plt.xticks(ticks=[])
    finish_figure("sample_histogram")
 
    save_mol_grid(df['mol'], "sample_histogram_mols", mols_per_row=len(df), sub_img_size=(200, 200))
else:
    print("No valid molecules :,<")
 
 
####################################
# Molecules sampled near the location of a random molecule in latent space.
# The values below the molecules are the distance in latent space of the decoded molecule to the query.
smiles_1 = vae.random_molecules(size=1)
X_1 = vae.smiles_to_hot(smiles_1, canonize_smiles=True)
z_1 = vae.encode(X_1)
noise = 40.0
print('Searching molecules randomly sampled from {:.2f} std (z-distance) from the point'.format(noise))
df = vae.z_to_smiles(z_1, decode_attempts=2000, noise_norm=noise)
if len(df) > 0:
    df.sort_values(by="distance", inplace=True)
    df = df.round({"distance": 2})
    save_mol_grid(df['mol'], "noise_search_mols", legends=df['distance'], mols_per_row=5)
else:
    print("No valid molecules :,<")
 
 
###################################
# Slerp interpolation between 2 points in latent space using 6 steps of equal distance
def plot_latent_slerp(start_smiles: str, end_smiles, name="slerp"):
    molecule_smiles = [start_smiles, end_smiles]
    slerp_df = pd.DataFrame({'smiles': molecule_smiles, "slerp": [0.0, 1.0], "name": ["Start", "End"]})
    slerp_df["mol"] = slerp_df['smiles'].apply(mu.smiles_to_mol)
 
    X_mols = vae.smiles_to_hot(molecule_smiles, canonize_smiles=True)
    z_mols = vae.encode(X_mols)
 
    for i in range(1, 6):
        fraction = i / 7.0
 
        decode_attempts = 500
 
        sphere_center = 0.5 * z_mols[0] + 0.5 * z_mols[1]
 
        start_mol_z = z_mols[0] - sphere_center
        end_mol_z = z_mols[1] - sphere_center
 
        norm_scale = np.linalg.norm(start_mol_z)
        assert np.linalg.norm(start_mol_z) - np.linalg.norm(end_mol_z) < 0.0001
 
        start_mol_z /= norm_scale
        end_mol_z /= norm_scale
 
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            z_slerped = geometric_slerp(start_mol_z, end_mol_z, fraction)
            z_slerped = z_slerped * norm_scale + sphere_center
 
        Z = np.tile(z_slerped, (decode_attempts, 1))
        X = vae.decode(Z)
        smiles = vae.hot_to_smiles(X, strip=True)
        df = vae.prep_mol_df(smiles, z_slerped)
        if len(df) == 0:
            print(f"Could not decode a valid molecule after {decode_attempts} attempts.")
            continue
        closest_mol = df.iloc[0]
        df_add = pd.DataFrame({"smiles": [closest_mol["smiles"]], "slerp": [fraction],
                               "name": [""], "mol": [closest_mol["mol"]]})
        slerp_df = pd.concat([slerp_df, df_add])
 
    slerp_df = slerp_df.sort_values("slerp")
    save_mol_grid(slerp_df['mol'], name, legends=slerp_df["name"], mols_per_row=7)
 
 
# plot interpolation between 3 random molecule pairs
for k in range(1, 4):
    plot_latent_slerp(vae.random_molecules(size=1)[0], vae.random_molecules(size=1)[0],
                      name=f"slerp_{k}")
 
 
###############################################################################
# Figure 3: Representations of sampling results from the variational autoencoder
def pca_latent_vis(vae_model, prop_opt, title, name):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler
 
    Z, data, smiles = vae_model.ls_sampler_w_prop(size=50000, return_smiles=True)
    prop_df = pd.DataFrame(data).reset_index()
    prop_df['smiles'] = smiles
 
    # do pca and normalize
    Z_pca = PCA(n_components=2).fit_transform(Z)
    Z_pca = MinMaxScaler().fit_transform(Z_pca)
 
    df = pd.DataFrame(np.transpose((Z_pca[:, 0], Z_pca[:, 1])))
    df.columns = ['x', 'y']
    df[prop_opt] = prop_df[prop_opt]
 
    plt.figure(figsize=(8, 6))   # new figure each call, otherwise plots would overlay in a script
    scatter = plt.scatter(x=df['x'], y=df['y'], c=df[prop_opt],
                          cmap='viridis', marker='.',
                          s=10, alpha=0.5, edgecolors='none')
    plt.colorbar(scatter, label=prop_opt)
    plt.title(title)
    plt.tight_layout()
    finish_figure(name)
 
 
pca_latent_vis(vae, "lumo", "VAE only", "pca_vae_lumo")
pca_latent_vis(vae_properties, "lumo", "VAE with property prediction", "pca_vae_properties_lumo")
 
#pca_latent_vis(vae, "homo", "VAE only", "pca_vae_homo")
#pca_latent_vis(vae_properties, "homo", "VAE with property prediction", "pca_vae_properties_homo")
 
 
#####################################################################
# Table 1: Comparison of molecular generation results to original datasets
# Compares properties SAS, logP, QED between train-set, molecules sampled from the VAE and
# molecules sampled from random Gaussian noise
 
# generate random by encoding 100 random molecules and decoding them 400 times
seed_size = 100
 
Z, _ = vae.ls_sampler_w_prop(size=seed_size)
generated_smiles = set()
for i in tqdm(range(Z.shape[0])):
    z = Z[i, :]
    decode_attempts = 400
    Z_tiled = np.tile(z, (decode_attempts, 1))
    X = vae.decode(Z_tiled)
    smiles = vae.hot_to_smiles(X, strip=True)
    df = vae.prep_mol_df(smiles, z)
 
    generated_smiles.update(df["smiles"])
 
# generate molecules by decoding random gaussian noise
Z = np.random.normal(0, 1, (1000, 156))
generated_smiles_random = set()
for i in tqdm(range(Z.shape[0])):
    z = Z[i, :]
    decode_attempts = 100
    Z_tiled = np.tile(z, (decode_attempts, 1))
    X = vae.decode(Z_tiled)
    smiles = vae.hot_to_smiles(X, strip=True)
    df = vae.prep_mol_df(smiles, z)
 
    generated_smiles_random.update(df["smiles"])
 
# compute qed, logp and SAS for the whole dataset
dataset_smiles = vae.random_molecules()
 
logP_vals = []
qed_vals = []
sas_vals = []
for mol_smiles in tqdm(dataset_smiles):
    mol = Chem.MolFromSmiles(mol_smiles)
    logP_vals.append(Crippen.MolLogP(mol))
    try:
        qed_vals.append(QED.qed(mol))
    except:
        pass
    sas_vals.append(sascorer.calculateScore(mol))
 
print(f"QM9 samples = {len(dataset_smiles)}")
logP_np = np.array(logP_vals)
print(f"QM9 logP mean(std) = {logP_np.mean():.2f}({logP_np.std():.2f})")
 
sas_np = np.array(sas_vals)
print(f"QM9 SAS mean(std) = {sas_np.mean():.2f}({sas_np.std():.2f})")
 
qed_np = np.array(qed_vals)
print(f"QM9 QED mean(std) = {qed_np.mean():.2f}({qed_np.std():.2f})")
print("-------------------------------------")
 
 
# VAE (encode-decode) generated dataset property stats
logP_vals = []
qed_vals = []
sas_vals = []
for mol_smiles in tqdm(generated_smiles):
    mol = Chem.MolFromSmiles(mol_smiles)
    logP_vals.append(Crippen.MolLogP(mol))
    try:
        qed_vals.append(QED.qed(mol))
    except:
        pass
    sas_vals.append(sascorer.calculateScore(mol))
 
print(f"VAE (encode-decode) samples = {len(generated_smiles)}")
logP_np = np.array(logP_vals)
print(f"VAE (encode-decode) logP mean(std) = {logP_np.mean():.2f}({logP_np.std():.2f})")
 
sas_np = np.array(sas_vals)
print(f"VAE (encode-decode) SAS mean(std) = {sas_np.mean():.2f}({sas_np.std():.2f})")
 
qed_np = np.array(qed_vals)
print(f"VAE (encode-decode) QED mean(std) = {qed_np.mean():.2f}({qed_np.std():.2f})")
print("-------------------------------------")
 
# VAE (random) generated dataset property stats
logP_vals = []
qed_vals = []
sas_vals = []
for mol_smiles in tqdm(generated_smiles_random):
    mol = Chem.MolFromSmiles(mol_smiles)
    logP_vals.append(Crippen.MolLogP(mol))
    try:
        qed_vals.append(QED.qed(mol))
    except:
        pass
    sas_vals.append(sascorer.calculateScore(mol))
 
print(f"VAE (random) samples = {len(generated_smiles_random)}")
logP_np = np.array(logP_vals)
print(f"VAE (random) logP mean(std) = {logP_np.mean():.2f}({logP_np.std():.2f})")
 
sas_np = np.array(sas_vals)
print(f"VAE (random) SAS mean(std) = {sas_np.mean():.2f}({sas_np.std():.2f})")
 
qed_np = np.array(qed_vals)
print(f"VAE (random) QED mean(std) = {qed_np.mean():.2f}({qed_np.std():.2f})")
 
 
##################################################################
# Table 2: MAE prediction error for properties
Z, data = vae_properties.ls_sampler_w_prop(size=50000)
prop_df = pd.DataFrame(data).reset_index()
 
# important detail
hartree_to_electronvolt_scale = 27.2114
 
y_homo_mean = prop_df['homo'].to_numpy().mean()
y_lumo_mean = prop_df['lumo'].to_numpy().mean()
y_r2_mean = prop_df['r2'].to_numpy().mean()
 
# MAEs using the mean of the dataset as the prediction (as a baseline comparison)
print("MAEs using the mean as pred (baseline):")
print(f"homo Mean MAE (eV) = {(np.abs(y_homo_mean - prop_df['homo'].to_numpy())).mean() * hartree_to_electronvolt_scale}")
print(f"lumo Mean MAE (eV) = {(np.abs(y_lumo_mean - prop_df['lumo'].to_numpy())).mean() * hartree_to_electronvolt_scale}")
print(f"r2 Mean MAE (A^2) = {(np.abs(y_r2_mean - prop_df['r2'].to_numpy())).mean()}")
 
# MAEs using the property prediction model from the property VAE
#y_vae = vae_properties.predict_prop_Z(Z, standardized=True)
#print("MAEs from property VAE:")
#print(f"homo VAE MAE (eV) = {(np.abs(y_vae[:, 0] - prop_df['homo'].to_numpy())).mean() * hartree_to_electronvolt_scale}")
#print(f"lumo VAE MAE (eV) = {(np.abs(y_vae[:, 1] - prop_df['lumo'].to_numpy())).mean() * hartree_to_electronvolt_scale}")
#print(f"r2 VAE MAE (A^2) = {(np.abs(y_vae[:, 2] - prop_df['r2'].to_numpy())).mean()}")
 
 
##################################################################
# Show every figure at once (blocks until all windows are closed)
if SHOW_PLOTS:
    plt.show()
 