# Applied Generative AI Mini-Project — Geospatial Domain (`2548312`)

- **Student:** Fredrik Roshan B
- **Register No:** `2548312`
- **Domain:** Geospatial (EuroSAT RGB Satellite Land-Use Imagery & Remote Sensing Text)

An end-to-end generative AI pipeline spanning geospatial corpus curation, BPE vs. WordPiece tokenization, custom PyTorch autoregressive decoding, GPT-2 domain fine-tuning, BERT semantic & novelty auditing, FC-GAN -> DCGAN, $\beta$-VAE (+ 24-frame latent walk GIF), Nichol & Dhariwal cosine forward diffusion, Stable Diffusion ablations, EuroSAT CNN benchmarking, and a live Gradio studio.

---

## 1. Locked Personal Parameters (`R = 8312`)

| Parameter | Value | Usage |
|---|---:|---|
| `SEED` | `8312` | Global RNG across data splits, sampling, training, diffusion |
| `TOP_K` | `10` | Custom top-$k$ autoregressive sampler cutoff |
| `LR` | `5e-5` | GPT-2 fine-tuning learning rate |
| `IMG_RES` | `32` | EuroSAT RGB tile spatial resolution (`32×32×3`) |
| `N_TRAIN_IMAGES` | `800` | Stratified training subset across 6 EuroSAT classes |
| `GAN_LATENT_DIM` | `64` | Latent dimension for FC-GAN & DCGAN |
| `VAE_BETA` | `2.0` | KL weighting coefficient in Convolutional $\beta$-VAE |
| `DIFFUSION_T` | `500` | Cosine forward diffusion timesteps |
| `NOISE_SCHEDULE` | `"cosine"` | Nichol & Dhariwal (2021) schedule ($s = 0.008$) |

---

## 2. Repository Structure

```text
ESE/
├── data/
│   ├── wiki_geospatial.txt          # 3,582 cleaned Wikipedia remote-sensing sentences
│   ├── my_eurosat_captions.txt      # 60 original EuroSAT satellite-tile captions
│   ├── train.txt / val.txt / test.txt # 80/10/10 corpus splits (2,913 / 364 / 365)
│   └── eurosat_32x32_splits.npz     # Cached 800 train / 300 test 32x32 arrays (gitignored)
├── models/                          # Saved GPT-2, BERT LR, DCGAN, VAE, CNN weights (gitignored)
├── outputs/                         # Stage 1–5 plots, GIF, and JSON summaries
├── src/
│   ├── config.py                    # Central config, paths, and locked parameters
│   ├── check_dataset.py             # EuroSAT RGB verifier & auto-downloader
│   ├── stage1_corpus_tokenization.py # Stage 1: Corpus & BPE vs. WordPiece study
│   ├── stage2_gpt2_bert.py          # Stage 2: Custom decoder, GPT-2 FT & BERT analysis
│   ├── stage3_gan_vae.py            # Stage 3: FC-GAN -> DCGAN, Beta-VAE & Twist #2 GIF
│   ├── stage4_diffusion_eval.py     # Stage 4: Cosine diffusion, SD grid, CNN & copying check
│   └── app_gradio.py                # Stage 5: Interactive Gradio studio & --test smoke check
├── ESE_2548312_Geospatial.ipynb     # Master notebook (local + Google Colab compatible)
├── MODEL_CARD.md                    # Structured model card, metrics, biases & ethics
├── AI_USE.md                        # AI workflow log & concrete engineering corrections
├── HANDWRITTEN_WORKING_GUIDE.md     # Exact worked Self-Attention & Beta-VAE derivations
└── requirements.txt
```

---

## 3. Dataset Licences & Attribution
- **EuroSAT RGB** (`AnnualCrop`, `Forest`, `Highway`, `Industrial`, `Residential`, `River` — `16,500` images in selected 6-class pool): **MIT License** (Sentinel-2 Copernicus data).
- **Wikipedia Remote Sensing & Land-Use Text**: **CC BY-SA 4.0**.
- **Pretrained Models**: `gpt2` (MIT), `bert-base-uncased` (Apache-2.0), `runwayml/stable-diffusion-v1-5` (CreativeML Open RAIL-M).

---

## 4. Running Locally (`.venv`)

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run stages sequentially
python src/check_dataset.py
python src/stage1_corpus_tokenization.py
python src/stage2_gpt2_bert.py
python src/stage3_gan_vae.py
python src/stage4_diffusion_eval.py

# 3. Smoke-test or launch Gradio Studio
python src/app_gradio.py --test
python src/app_gradio.py
```

*(Note: Optional `HF_TOKEN` can be set in your environment or `.env` file for faster Hugging Face Hub downloads; never commit `.env` or tokens.)*

---

## 5. Running on Google Colab
1. Clone/upload this repository to Google Colab and switch runtime to **T4 GPU**.
2. Open `ESE_2548312_Geospatial.ipynb` — the setup cell automatically detects `google.colab` and installs `requirements.txt`.
3. `src/check_dataset.py` automatically downloads and extracts EuroSAT RGB if not present locally, and setting `FORCE_RERUN = True` (or running on a fresh checkout where `outputs/stage*_summary.json` are absent) executes all stages end-to-end before launching `build_gradio_app().launch(share=True)`.
