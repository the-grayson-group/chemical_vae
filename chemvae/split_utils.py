"""
Fixed train/validation split. 
To generate and use the fixed splits, do the following:
1) Create the split ONCE (run from the relevant model subfolder containing exp.json, e.g. for lohc):
       python split_utils.py --exp exp.json --out lohc_split.csv
   It reads data_file, MAX_LEN, batch_size, RAND_SEED and val_split from exp.json (override with --val_frac /
   --seed). The validation set size is rounded to a multiple of batch_size.
2) Add  "split_file": "lohc_split.csv"  to exp.json and apply the three small edits to train_vae.py
   (import load_fixed_split; skip the batch truncation; call load_fixed_split) described in the chat.
"""
import argparse
import json
import numpy as np
import pandas as pd

def make_split(data_file,out_file,max_len,batch_size,val_frac=0.1,seed=42):
    """Write a CSV with columns 'smiles' and 'split' ('train' or 'val')."""
    df = pd.read_csv(data_file)
    smiles = df.iloc[:, 0].astype(str).str.strip()
    smiles = smiles[smiles.str.len() <= max_len].reset_index(drop=True) # same filter as training, ensures all included SMILES have length <= chosen max_len
    n_dup = int(smiles.duplicated().sum())
    if n_dup:
        raise ValueError(f"{n_dup} duplicated SMILES in {data_file}; deduplicate first so that no "
                         f"molecule can end up in both the training and validation sets.")

    n = len(smiles)
    n_val = int(round(n * val_frac / batch_size)) * batch_size              # multiple of batch_size
    n_val = max(n_val, batch_size)
    if n_val >= n:
        raise ValueError(f"Validation size {n_val} is not smaller than the dataset ({n}).")

    perm = np.random.RandomState(seed).permutation(n)
    split = np.full(n, "train", dtype=object)
    split[perm[:n_val]] = "val"
    pd.DataFrame({"smiles":smiles,"split":split}).to_csv(out_file,index=False)
    print(f"Wrote {out_file}: {n} molecules, {n_val} validation, {n - n_val} training "
          f"(training is trimmed to a multiple of batch_size={batch_size} when loaded).")

def load_fixed_split(split_file,smiles,batch_size):
    """Return (train_idx,test_idx): positions in the `smiles` list, to index X / Y in vectorize_data.
    - Raises if any SMILES in `smiles` is missing from the split file.
    - The validation set is never altered; it must already be a multiple of batch_size (the original
      code trims both sets to full batches because the sampling noise has a fixed batch dimension).
    - The training set is trimmed to a multiple of batch_size by dropping its last few molecules. They
      stay out of the validation set, so the held-out molecules are identical whatever the batch size.
    """
    split_df = pd.read_csv(split_file)
    lookup = dict(zip(split_df["smiles"].astype(str).str.strip(),split_df["split"]))
    smiles_arr = np.array([s.strip() for s in smiles],dtype=object)
    labels = np.array([lookup.get(s,"missing") for s in smiles_arr],dtype=object)

    n_missing = int((labels == "missing").sum())
    if n_missing: # Flag if any SMILES are not present in the train/val allocation file
        raise ValueError(f"{n_missing} SMILES in the data file are not in {split_file}, e.g. "
                         f"{list(smiles_arr[labels == 'missing'][:3])}. Regenerate the split.")

    train_idx = np.where(labels == "train")[0]
    test_idx = np.where(labels == "val")[0]

    if len(test_idx) % batch_size:
        raise ValueError(f"The fixed validation set has {len(test_idx)} molecules, which is not a multiple of "
                         f"batch_size={batch_size}. Keep batch_size such that it divides {len(test_idx)}, "
                         f"or regenerate the split for the new batch size (this changes the held-out set).")

    n_drop = len(train_idx) % batch_size
    if n_drop:
        train_idx = train_idx[:-n_drop]
        print(f"Fixed split: dropped {n_drop} training molecules to get full batches of {batch_size}.")
    print(f"Fixed split: {len(train_idx)} training and {len(test_idx)} validation molecules.")
    return train_idx, test_idx

########################################################
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Create the fixed train/validation split")
    ap.add_argument("--exp",default="exp.json",help="Experiment .json file to read settings from")
    ap.add_argument("--out",default="split.csv",help="Split CSV to output")
    ap.add_argument("--val_frac",type=float,default=None,help="Validation fraction")
    ap.add_argument("--seed",type=int,default=None,help="Random seed")
    args = ap.parse_args()

    with open(args.exp) as f:
        p = json.load(f)
    make_split(data_file=p["data_file"],out_file=args.out,max_len=p["MAX_LEN"],batch_size=p.get("batch_size",100),val_frac=args.val_frac if args.val_frac is not None else p.get("val_split",0.1),seed=args.seed if args.seed is not None else p.get("RAND_SEED",42))
