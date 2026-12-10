# Hosting & Plug-and-Play Multi-Dataset Guide (Pipeline W / CasMotif)

This repository includes a **plug-and-play dataset hub** (`pipeline_w/hub/`), a **Google Colab notebook** (`notebooks/CasMotif_Pipeline_W_Colab.ipynb`), a **Gradio web app** (`app.py`), and a **Dockerfile** so you can host Pipeline W on Colab or any cloud platform and freely add/remove datasets without editing model code.

---

## 1. How Plug-and-Play Datasets Work

Every dataset is a single JSON config file in `configs/datasets/<name>.json`.
All adapters output Pipeline W's exact **15-dimensional causal temporal-motif features** evaluated on $G_{t^-}$ before edge insertion.

### Supported Built-in Adapters
| Adapter | Use Case | Expected Format |
| :--- | :--- | :--- |
| `edge_list_csv` | **Any custom social network** | CSV/TSV with `cascade_id, src, dst, timestamp` (optional `publish_time`, `total_popularity`; column names customizable) |
| `jsonl_cascades` | Streaming JSON cascades | One JSON object per line: `{"cascade_id": ..., "publish_time": ..., "edges": [[u, v, t], ...]}` |
| `weibo_paths` | Weibo / Twitter / APS | DeepHawkes / CCGL tab-separated propagation paths |
| `synthetic_demo` | Instant smoke tests / demos | Generates realistic temporal-motif cascades with zero downloads |

### Add or Remove Datasets in 1 Command
```bash
# List all registered datasets
python -m pipeline_w.hub list

# Plug in a brand-new CSV dataset (zero code changes!)
python -m pipeline_w.hub add \
  --name my_reddit \
  --adapter edge_list_csv \
  --source data/my_reddit_edges.csv \
  --observation-time 900 \
  --horizon 86400

# Run Stage 1 (cached causal motifs) + Stage 2 (Bi-GRU training & eval)
python -m pipeline_w.hub run --datasets demo_synthetic my_reddit --epochs 20

# Unplug / remove a dataset cleanly
python -m pipeline_w.hub remove --name my_reddit

# Run live inference + attention weights using a pretrained Weibo checkpoint
python -m pipeline_w.hub predict \
  --checkpoint-dir pipeline_w/outputs_3600 \
  --edges "u0,u1,12;u0,u2,25;u1,u3,60;u3,u0,95"
```

---

## 2. Hosting Option A — Google Colab (Free GPU/CPU + Drive Cache)

1. Open `notebooks/CasMotif_Pipeline_W_Colab.ipynb` in Google Colab (or upload it directly).
2. Run **Cell 1** to clone/install the repo and optionally mount Google Drive for persistent `hub_cache/` and `hub_outputs/`.
3. Use **Cell 2–3** to toggle built-in datasets, download the Weibo/CCGL mirror, or upload your own CSV and register/remove datasets.
4. Run **Cell 4** to benchmark all selected datasets and generate a comparison leaderboard.
5. *(Optional)* Run **Cell 5** (`python app.py --share`) to get a **public shareable Gradio URL** running live from Colab!

---

## 3. Hosting Option B — Hugging Face Spaces (Always-On Free Web App)

Because Stage 1 runs on CPU and Stage 2 is only **49,824 parameters**, the full app runs smoothly on a **free Hugging Face Spaces CPU instance (2 vCPU, 16 GB RAM)**:

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) with **SDK = Gradio** (or **Docker** using the included `Dockerfile`).
2. Push this branch to your Space repo (rename `requirements-cloud.txt` → `requirements.txt` if using Gradio SDK, or keep `Dockerfile` as-is for Docker SDK).
3. Your live app exposes 3 tabs:
   - **Plug & Play Datasets**: upload new CSV/JSONL/path datasets, toggle on/off, or remove datasets.
   - **Train & Multi-Dataset Benchmark**: train and compare across any selected datasets.
   - **Live Cascade Inference & Motif Inspector**: test pretrained checkpoints (`outputs_900`, `outputs_3600`, `outputs_7200`, or newly trained models) and inspect causal motif counts + attention weights $\alpha_j$.

---

## 4. Hosting Option C — Docker / Cloud Run / Render / EC2

```bash
docker build -t casmotif-pipeline-w .
docker run -p 7860:7860 -v $(pwd)/hub_cache:/app/hub_cache -v $(pwd)/hub_outputs:/app/hub_outputs casmotif-pipeline-w
```
Then open `http://localhost:7860` (or deploy the container image directly to Google Cloud Run / Render / Railway / AWS ECS).
