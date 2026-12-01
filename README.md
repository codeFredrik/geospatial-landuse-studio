# Land-Use Description and Satellite Image Generation Assistant

**Author:** Fredrik Roshan B (`2548312`) · **Domain:** Geospatial & Earth Observation  
**Repository:** `https://github.com/codeFredrik/geospatial-landuse-studio`

An end-to-end multimodal generative AI system uniting domain language modeling, semantic verification, adversarial/variational image synthesis, cosine diffusion, and downstream land-use classification into an interactive Gradio studio.

---

## System Architecture

```text
User Rough Prompt
   │
   ▼
[1] Fine-Tuned GPT-2 + Custom Top-k Sampler (k=10, LR=5e-5)
   │  └─ Expands rough cues into Sentinel-2 / remote-sensing descriptions (PPL: 47.12 -> 32.81)
   ▼
[2] BERT-base Mean-Pooled Guardrail + Logistic Regression (98.33% Test Acc)
   │  └─ Measures prompt faithfulness (cosine similarity) & on-domain probability
   ▼
[3] Satellite Image Synthesis Backbones
   ├─ Pretrained Stable Diffusion v1-5 (FP16, GS x Steps ablation) -> 512x512 RGB
   ├─ Upgraded Convolutional DCGAN (latent_dim=64, label smoothing=0.9) -> 32x32 RGB
   └─ Convolutional Beta-VAE (beta=2.0, latent_dim=32 + 24-frame Latent Walk GIF)
   │
   ▼
[4] EuroSAT 6-Class CNN Evaluator (84.67% Held-Out Test Acc) & 50-Image Copying Audit
   │  └─ Classifies tiles into AnnualCrop, Forest, Highway, Industrial, Residential, River
   ▼
[5] Interactive Gradio Studio (src/app_gradio.py)
```

### Key Stage Highlights & Observed Metrics

| Stage | Module | Key Outcomes |
|---|---|---|
| **Corpus & Tokenization** | `src/stage1_corpus_tokenization.py` | `3,582` Wikipedia sentences + `60` original captions (`2,913 / 364 / 365` split at `SEED=8312`); GPT-2 BPE (`27.95` mean tok) vs. BERT WordPiece (`27.69` mean tok). |
| **GPT-2 & BERT Analysis** | `src/stage2_gpt2_bert.py` | Custom `sample_top_k_temp` (`Distinct-2=0.9429` at `T=1.0, k=10` vs. greedy `0.7519`); GPT-2 PPL `47.12 -> 32.81`; novelty mean max cosine `0.8365`; on-domain classifier **`98.33%`**. |
| **FC-GAN, DCGAN & $\beta$-VAE** | `src/stage3_gan_vae.py` | Stratified EuroSAT `32×32` splits (`800` train / `300` test); DCGAN (`d_loss=0.8619`, `g_loss=2.2458`); $\beta$-VAE (`beta=2.0`, MSE `0.008091`, 2D PCA `72.2%`) + 24-frame `Forest -> Residential` GIF. |
| **Diffusion & CNN Audit** | `src/stage4_diffusion_eval.py` | Nichol & Dhariwal cosine schedule (`T=500`, `s=0.008`); Stable Diffusion `5×4` ablation (`60.0%` target alignment); EuroSAT CNN **`84.67%`** accuracy; `0` exact copies in 50-image NN check. |
| **Gradio App & Report** | `src/app_gradio.py`, `src/generate_report.py` | End-to-end interactive UI (`0.9906` BERT faithfulness, `94.44%` `AnnualCrop` on smoke test) and compiled 9-page PDF report (`ESE_2548312_Geospatial_Report.pdf`). |

---

## Locked Parameters (`SEED = 8312`)

| Parameter | Value | Parameter | Value |
|---|---:|---|---:|
| `SEED` | `8312` | `GAN_LATENT_DIM` | `64` |
| `TOP_K` | `10` | `VAE_BETA` | `2.0` |
| `LR` | `5e-5` | `DIFFUSION_T` | `500` |
| `IMG_RES` | `32` | `NOISE_SCHEDULE` | `"cosine"` |
| `N_TRAIN_IMAGES` | `800` | `SELECTED_CLASSES` | `AnnualCrop, Forest, Highway, Industrial, Residential, River` |

---

## Repository Structure

```text
geospatial-landuse-studio/
├── data/
│   ├── wiki_geospatial.txt           # 3,582 cleaned Wikipedia remote-sensing sentences
│   ├── my_eurosat_captions.txt       # 60 original EuroSAT satellite-tile captions
│   └── train.txt / val.txt / test.txt
├── models/
│   └── README.md                     # Saved checkpoint manifest & loading guide (weights gitignored)
├── outputs/                          # Stage 1–5 figures, GIFs, and JSON evaluation summaries
├── src/
│   ├── config.py                     # Paths, global seeding, and locked hyperparameters
│   ├── check_dataset.py              # EuroSAT RGB verifier & automatic downloader
│   ├── stage1_corpus_tokenization.py # Corpus curation, splits, and BPE vs. WordPiece study
│   ├── stage2_gpt2_bert.py           # Custom top-k sampler, GPT-2 fine-tuning, and BERT suite
│   ├── stage3_gan_vae.py             # EuroSAT 32x32 prep, FC-GAN -> DCGAN, Beta-VAE & GIF
│   ├── stage4_diffusion_eval.py      # Cosine forward diffusion, SD grid, CNN & copying audit
│   ├── app_gradio.py                 # End-to-end Gradio Blocks studio & --test smoke check
│   └── generate_report.py            # Generates the 9-page academic PDF report
├── ESE_2548312_Geospatial.ipynb      # Master notebook (local .venv & Google Colab ready)
├── ESE_2548312_Geospatial_Report.pdf # Compiled 9-page project report
├── MODEL_CARD.md                     # Model card, biases, dual-use risks, and limitations
├── AI_USE.md                         # AI workflow documentation and engineering fixes
├── HANDWRITTEN_WORKING_GUIDE.md      # Worked Self-Attention & Beta-VAE mathematical derivations
└── requirements.txt
```

---

## Dataset & Model Licences
- **EuroSAT RGB** (`AnnualCrop`, `Forest`, `Highway`, `Industrial`, `Residential`, `River`): **MIT License** (Sentinel-2 Copernicus data).
- **Wikipedia Remote Sensing & Land-Use Corpus**: **CC BY-SA 4.0**.
- **Pretrained Models**: `gpt2` (MIT), `bert-base-uncased` (Apache-2.0), `runwayml/stable-diffusion-v1-5` (CreativeML Open RAIL-M).

---

## Local Setup & Execution

```powershell
# 1. Clone repository and create Python 3.12 virtual environment
git clone https://github.com/codeFredrik/geospatial-landuse-studio.git
cd geospatial-landuse-studio
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CUDA) and remaining dependencies
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt

# 3. Verify/download EuroSAT RGB and run pipeline stages
python src/check_dataset.py
python src/stage1_corpus_tokenization.py
python src/stage2_gpt2_bert.py
python src/stage3_gan_vae.py
python src/stage4_diffusion_eval.py

# 4. Run end-to-end smoke check or launch the Gradio Studio
python src/app_gradio.py --test
python src/app_gradio.py
```

*(Optional: set `HF_TOKEN` in your local `.env` or shell environment for higher Hugging Face Hub rate limits. Never commit `.env` or secrets.)*

---

## Google Colab Execution
1. Clone this repository in a Colab **T4 GPU** runtime and open `ESE_2548312_Geospatial.ipynb`.
2. The setup cell automatically detects `google.colab`, installs `requirements.txt`, and reads `HF_TOKEN` from Colab Secrets if configured.
3. `src/check_dataset.py` automatically downloads and extracts EuroSAT RGB if not already present, and running with `FORCE_RERUN = True` (or on a fresh clone) executes Stages 1–5 end-to-end and launches the Gradio studio with `share=True`.
