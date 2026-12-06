# scripts/execute_master_pipeline.py
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import time

def execute():
    nb_path = 'notebooks/00_complete_research_pipeline.ipynb'
    print(f"Loading {nb_path}...")
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=900, kernel_name='python3')
    
    t0 = time.time()
    print("Executing all cells in notebooks/00_complete_research_pipeline.ipynb...")
    try:
        ep.preprocess(nb, {'metadata': {'path': 'notebooks'}})
        elapsed = time.time() - t0
        print(f"SUCCESS: Executed all cells in {elapsed:.1f}s.")
        with open(nb_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        print(f"Saved executed outputs to {nb_path}.")
    except Exception as e:
        print(f"EXECUTION ERROR: {e}")
        with open(nb_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        raise e

if __name__ == '__main__':
    execute()
