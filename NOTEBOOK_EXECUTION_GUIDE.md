# Google Colab Execution Guide
## `Bangalore_Traffic_House_Price_Prediction_Complete.ipynb`

**Project:** Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads  
**Main Notebook:** `Bangalore_Traffic_House_Price_Prediction_Complete.ipynb`

---

## 1. Obtaining the Notebook

You can obtain `Bangalore_Traffic_House_Price_Prediction_Complete.ipynb` in either of two ways:

1. **From your local project directory:**  
   Locate the file at the repository root:
   ```text
   C:\Users\lalan\Desktop\Deep Learning\Bangalore_Traffic_House_Price_Prediction_Complete.ipynb
   ```
2. **Directly from GitHub (once pushed):**  
   Download `Bangalore_Traffic_House_Price_Prediction_Complete.ipynb` from `https://github.com/hihihi-svg/Does-Bangalore-Traffic-Explain-House-Prices-` or open it via Google Colab's GitHub tab.

---

## 2. Opening the Notebook in Google Colab

1. Go to [https://colab.research.google.com/](https://colab.research.google.com/).
2. Click **File → Upload notebook** (or choose the **Upload** tab in the startup dialog).
3. Select `Bangalore_Traffic_House_Price_Prediction_Complete.ipynb` from your computer.
4. Wait for the notebook (51 cells: 18 Markdown, 33 Code) to load.

---

## 3. Configuring the GPU (Optional, Recommended for Faster Training)

The notebook automatically detects CUDA and falls back to CPU if no GPU is allocated (`DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")`). However, enabling a free Colab GPU reduces total end-to-end runtime (including 5-fold Transductive + Inductive GDAG-GNN LLO) from ~11 minutes on CPU to **~1–2 minutes**:

1. In the Colab top menu, click **Runtime → Change runtime type**.
2. Under **Hardware accelerator**, select **T4 GPU** (or any available GPU).
3. Click **Save**.
4. Verify GPU detection in the output of **Section 1.2** (`Compute Device : CUDA GPU (Tesla T4, ...)`).

---

## 4. How Datasets & Source Modules Are Acquired Automatically

You do **not** need to upload individual CSV or `.py` files manually. **Section 2.1** supports three seamless acquisition paths controlled by `ACQUISITION_MODE`:

### Option A — Automatic GitHub Clone (Default: `ACQUISITION_MODE = "auto"`)
- In Google Colab, Section 2.1 automatically runs:
  ```bash
  git clone --depth 1 https://github.com/hihihi-svg/Does-Bangalore-Traffic-Explain-House-Prices-.git
  ```
- This fetches all **9 CSV datasets** in `data/` and all **5 Python modules** in `src/`:
  - `data/Bengaluru_House_Data.csv`
  - `data/bangalore_housing_cleaned_tabular.csv`
  - `data/bangalore_housing_spatial_commute_dataset.csv`
  - `data/bangalore_localities_master.csv`
  - `data/bangalore_locality_graph_nodes.csv`
  - `data/bangalore_locality_graph_edges.csv`
  - `data/bangalore_locality_traffic_matrix.csv`
  - `data/bangalore_tech_hubs.csv`
  - `data/bangalore_metro_stations.csv`
  - `src/gdag_preprocessing.py`, `src/gdag_spatial_graph.py`, `src/models.py`, `src/evaluation.py`, `src/logger.py`
- If your repository URL changes or you use a fork, simply edit `REPO_URL` in Section 2.1.

### Option B — Project ZIP Upload Fallback (`ACQUISITION_MODE = "zip"`)
If GitHub is unreachable or your repository is private:
1. Zip the local project folder containing `data/` and `src/` (e.g., `bangalore_project.zip`).
2. In Section 2.1, set `ACQUISITION_MODE = "zip"`.
3. Run the cell and upload the `.zip` archive when the Colab file chooser appears.

### Option C — Local Execution (VS Code / JupyterLab / Jupyter Notebook)
If you run the notebook locally from the repository root:
```bash
jupyter notebook Bangalore_Traffic_House_Price_Prediction_Complete.ipynb
```
Section 2.1 automatically detects the local `data/` and `src/` folders and skips cloning.

---

## 5. Executing All Cells End-to-End

1. From the Colab menu, select **Runtime → Run all** (or **Runtime → Restart session and run all** for a clean reproducible verification).
2. Expected runtime:
   - **With Colab T4 GPU:** ~1.5–2.5 minutes total.
   - **On CPU only:** ~8–12 minutes total (most time is spent in Section 11.3 running 5-fold Transductive + Strict Inductive GDAG-GNN LLO).
3. All outputs, 10 high-DPI visualizations, trained checkpoint bundle (`gdag_hybrid_housing_model_colab.pt`), and evaluation CSVs are saved to `outputs_colab_pipeline/`.

### Interactive Property Valuation (Section 15.2)
After running all cells, scroll to **Section 15.2**:
- Select any of the 152 canonical Bangalore localities, BHK, square footage, bathrooms, balconies, and area type using the interactive `ipywidgets` controls.
- Optionally toggle **Override Whitefield Peak Commute** to test traffic scenario sensitivity.
- Click **Estimate Property Price** to display the expected valuation (Lakhs & INR), 90% Split Conformal prediction interval, epistemic/aleatoric uncertainty breakdown, and modelled 5-hub commute profile.

### Exporting Results to Google Drive (Section 16.2)
To persist checkpoints, metrics, and figures after your Colab runtime disconnects:
1. In **Section 16.2**, change `EXPORT_TO_GOOGLE_DRIVE = False` to `EXPORT_TO_GOOGLE_DRIVE = True`.
2. Run the cell and authorize Google Drive access.
3. All artifacts will be copied to `/content/drive/MyDrive/Bangalore_Housing_GDAG_Results/`.

---

## 6. Troubleshooting

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| `FileNotFoundError: Could not locate or acquire project assets` | Private GitHub repo or network timeout during `git clone`. | Set `ACQUISITION_MODE = "zip"` in Section 2.1 and upload a ZIP containing `data/` and `src/`. |
| `ModuleNotFoundError: No module named 'rapidfuzz'` | Section 1.1 was skipped. | Run Section 1.1 first; it automatically installs missing dependencies (`rapidfuzz`, `xgboost`, `ipywidgets`, etc.). |
| Interactive widgets not responding in Colab | Widgets only respond to clicks in an active Colab runtime session (not static GitHub/nbviewer previews). | Ensure you ran Section 15.1 and 15.2 in a live Colab session, or call `predict_single_property(...)` directly in a code cell. |
| Slow execution in Section 11.3 | Running on CPU instead of GPU. | Switch runtime to **T4 GPU** (**Runtime → Change runtime type**) for a ~5–8× speedup. |
| Session disconnected / lost outputs | Colab idle timeout wiped `/content`. | Enable `EXPORT_TO_GOOGLE_DRIVE = True` in Section 16.2 to archive outputs to Drive, or download `outputs_colab_pipeline/` from the Colab left Files pane. |
