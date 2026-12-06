import json
import os
import sys
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

def update_notebook_04():
    nb_path = 'notebooks/04_gdag_gnn_and_bayesian_uncertainty_exp3_exp4.ipynb'
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            src = ''.join(cell['source'])
            if 'X_tab =' in src and 'astype' not in src:
                print(f"Updating cell {i} (standardization) in Notebook 04...")
                new_source = []
                for line in cell['source']:
                    if 'X_tab = (df[tabular_features].values' in line:
                        new_source.append("X_tab_vals = df[tabular_features].values.astype(np.float32)\n")
                        new_source.append("X_tab = (X_tab_vals - np.mean(X_tab_vals, axis=0)) / (np.std(X_tab_vals, axis=0) + 1e-6)\n")
                    elif 'X_comm = (df[commute_features].values' in line:
                        new_source.append("X_comm_vals = df[commute_features].values.astype(np.float32)\n")
                        new_source.append("X_comm = (X_comm_vals - np.mean(X_comm_vals, axis=0)) / (np.std(X_comm_vals, axis=0) + 1e-6)\n")
                    else:
                        new_source.append(line)
                cell['source'] = new_source
            elif 'predict_mc_dropout' in src and 'epistemic_std' not in src:
                print(f"Updating cell {i} (predict_mc_dropout unpack) in Notebook 04...")
                new_source = []
                for line in cell['source']:
                    if 'mc_mean, mc_std = model.predict_mc_dropout(' in line:
                        new_source.append("mc_mean, mc_std, epistemic_std, aleatoric_std = model.predict_mc_dropout(\n")
                    else:
                        new_source.append(line)
                cell['source'] = new_source

    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Notebook 04 updated.")

def execute_all():
    update_notebook_04()
    
    notebooks = [
        'notebooks/01_bangalore_gdag_preprocessing_and_eda.ipynb',
        'notebooks/02_gaussian_dual_adjacency_graph_gdag.ipynb',
        'notebooks/03_baseline_models_exp1_and_exp2.ipynb',
        'notebooks/04_gdag_gnn_and_bayesian_uncertainty_exp3_exp4.ipynb'
    ]

    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')

    for nb_path in notebooks:
        print(f"\n=======================================================")
        print(f"Executing: {nb_path}")
        print(f"=======================================================", flush=True)
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = nbformat.read(f, as_version=4)

        try:
            ep.preprocess(nb, {'metadata': {'path': 'notebooks'}})
            print(f"SUCCESS: {nb_path} executed without errors.", flush=True)
            with open(nb_path, 'w', encoding='utf-8') as f:
                nbformat.write(nb, f)
        except Exception as e:
            print(f"FAILED: {nb_path} with error: {e}", flush=True)
            with open(nb_path, 'w', encoding='utf-8') as f:
                nbformat.write(nb, f)
            raise e

if __name__ == '__main__':
    execute_all()
