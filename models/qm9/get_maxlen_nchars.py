import numpy as np
import os 
import json
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)                                  

lohc_smiles_csv = "qm9.csv"
lohc_smiles_df = pd.read_csv(lohc_smiles_csv)
all_smiles = list(lohc_smiles_df["smiles"])
# print max length of SMILES
smi_lens = [len(smi) for smi in all_smiles]
print(f"Longest SMILES has {max(smi_lens)} characters") # gave 35 for LOHC set

# Get all unique characters, including the " " white space character to be used for padding
smiles_chars = [" "]+sorted(set(''.join(all_smiles)))
# Write characters to JSON
with open("lohc.json","w") as f:
    json.dump(smiles_chars,f,indent=4)
