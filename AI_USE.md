# AI Use & Engineering Audit Log (`AI_USE.md`)

- **Student:** Fredrik Roshan B (`2548312`)
- **Project:** Applied Generative AI Mini-Project — Geospatial Domain
- **AI Assistance:** Antigravity Agentic Coding Assistant (used for modular Python scaffolding, debugging, visualization formatting, and documentation drafting under student-specified hyperparameters and architecture constraints).

---

## 1. Stage-by-Stage Workflow Prompts & Artifacts Kept

| Stage | Task & Prompt Focus | Generated Artifacts Kept |
|---|---|---|
| **Stage 1** | Project scaffolding (`src/config.py` with locked parameters `SEED=8312`, `TOP_K=10`, `LR=5e-5`, `IMG_RES=32`, `N_TRAIN_IMAGES=800`, `GAN_LATENT_DIM=64`, `VAE_BETA=2.0`, `DIFFUSION_T=500`, `NOISE_SCHEDULE="cosine"`), dataset check (`src/check_dataset.py`), Wikipedia CC BY-SA scraping + 60 custom captions + BPE vs. WordPiece tokenization (`src/stage1_corpus_tokenization.py`). | `src/config.py`, `src/check_dataset.py`, `src/stage1_corpus_tokenization.py`, `data/wiki_geospatial.txt` (`3,582` lines), `data/my_eurosat_captions.txt` (`60` lines), `data/train|val|test.txt`, `outputs/stage1_token_stats.json`, `outputs/stage1_token_comparison.png`. |
| **Stage 2** | Scratch `sample_top_k_temp` decoder, 5-strategy decoding study, GPT-2 fine-tuning (`LR=5e-5`, `2` epochs), BERT attention-mask mean-pooling heatmap, novelty check, and `LogisticRegression` on-domain classifier (`src/stage2_gpt2_bert.py`). | `src/stage2_gpt2_bert.py`, `models/gpt2_geospatial/`, `models/bert_ondomain_clf.joblib`, `outputs/stage2_decoding_study.json`, `outputs/stage2_image_prompts.json`, `outputs/stage2_bert_heatmap.png`, `outputs/stage2_novelty_check.json`, `outputs/stage2_summary.json`. |
| **Stage 3** | EuroSAT `32×32` stratified splits (`800` train / `300` test), FC-GAN (`30` ep) -> DCGAN (`120` ep, TensorBoard), Convolutional $\beta$-VAE (`80` ep, $\beta=2.0$), and Personal Twist #2 (`24`-frame latent walk GIF) (`src/stage3_gan_vae.py`). | `src/stage3_gan_vae.py`, `outputs/stage3_data_overview.png`, `outputs/stage3_fcgan_samples.png`, `outputs/stage3_dcgan_progression.png`, `outputs/stage3_vae_analysis.png`, `outputs/stage3_dcgan_vs_vae.png`, `outputs/twist2_vae_latent_walk.gif`, `outputs/twist2_latent_walk_grid.png`, `outputs/stage3_summary.json`. |
| **Stage 4** | Nichol & Dhariwal cosine forward diffusion (`T=500`), `runwayml/stable-diffusion-v1-5` `5×4` ablation grid (`GS=[3.0, 7.5]` × `steps=[25, 50]`), EuroSAT CNN classifier (`>=75%` acc), and 50-image nearest-neighbor copying check (`src/stage4_diffusion_eval.py`). | `src/stage4_diffusion_eval.py`, `models/eurosat_cnn_classifier.keras`, `outputs/stage4_forward_diffusion.png`, `outputs/stage4_sd_grid.png`, `outputs/stage4_cnn_eval.png`, `outputs/stage4_copying_check.png`, `outputs/stage4_summary.json`. |
| **Stage 5** | End-to-end Gradio Blocks studio (`src/app_gradio.py`), notebook execution/verification (`ESE_2548312_Geospatial.ipynb`), `MODEL_CARD.md`, `AI_USE.md`, `HANDWRITTEN_WORKING_GUIDE.md`, and `README.md`. | `src/app_gradio.py`, `ESE_2548312_Geospatial.ipynb`, `MODEL_CARD.md`, `AI_USE.md`, `HANDWRITTEN_WORKING_GUIDE.md`, `README.md`, `outputs/stage5_gradio_smoke.png`, `outputs/stage5_smoke_test.json`. |

---

## 2. Concrete Corrections & Engineering Adjustments Made

1. **GPT-2 Fine-Tuning VRAM Spill on 6 GB Laptop GPU (`src/stage2_gpt2_bert.py`):**
   - *Initial Issue:* Keeping `base_gpt2` on CUDA alongside `ft_model` + `per_device_train_batch_size=8` caused Windows WDDM VRAM usage to hit `5,579 MiB / 6,144 MiB`, spilling optimizer states to system RAM over PCIe (`~4.9 s/step`, projecting ~50 minutes).
   - *Fix Applied:* Offloaded `base_gpt2` to CPU during `Trainer.train()`, set `ft_model.config.use_cache = False`, enabled `gradient_checkpointing=True`, and used `per_device_train_batch_size=4` with `gradient_accumulation_steps=2` (preserving the exact effective batch size of `8` and `LR=5e-5`). Total training time dropped to **`152.9 s`** (`~4.77 steps/s`) with validation perplexity improving from `47.12` to `32.81`.

2. **Nested `EuroSAT_RGB` Folder & Equalized Class Sampling (`src/config.py`, `src/stage3_gan_vae.py`):**
   - *Initial Issue:* `LOCAL_EUROSAT_DIR` (`...\datasets\EuroSAT_RGB`) contained a nested `EuroSAT_RGB\` directory with 10 classes of unequal sizes (`3,000` vs. `2,500` vs. `2,000`), which would trigger a false missing-dataset re-download and skew stratified counts away from `133`–`134` per class.
   - *Fix Applied:* Added `resolve_eurosat_root()` in `src/config.py` to detect `<base>`, `<base>/EuroSAT_RGB`, and `<base>/2750` automatically, and balanced each selected class pool to `2,500` prior to `train_test_split(..., SEED=8312)` to guarantee exactly `50` test images/class (`300` total) and `133`–`134` train images/class (`800` total).

3. **Beta-VAE Loss Scaling & Medoid Twist #2 Endpoints (`src/stage3_gan_vae.py`):**
   - *Initial Issue:* Initial `BetaVAE` training using pixel-summed MSE (`recon ≈ 27.9`) caused `2.0 * KL` to dominate gradients, collapsing KL to `2.58` nats and producing overly flat average reconstructions, while averaging all `Residential` latents erased rooftop structure in Twist #2.
   - *Fix Applied:* Switched reconstruction loss to pixel-summed Binary Cross-Entropy (`recon = 1936.10`, `kl = 4.13`, improving test pixel MSE from `0.009568` to `0.008091`), selected class medoids (nearest test tile to each class centroid) for the 24-frame Twist #2 walk, and added `hspace=0.42` to prevent contact-sheet label collisions.

4. **Additional Runtime Fixes Verified During Execution:**
   - **Wikipedia 429 Throttling (`src/stage1_corpus_tokenization.py`):** Added `0.8 s` inter-request throttling, `Retry-After` backoff on HTTP 429, and inline HTML punctuation cleanup (`observation .` -> `observation.`), yielding `3,582` clean sentences.
   - **`datasets` 5.x & `diffusers` 0.43.0 API Updates (`src/stage2_gpt2_bert.py`, `src/stage4_diffusion_eval.py`):** Updated `load_dataset("ag_news")` -> `load_dataset("fancyzhx/ag_news")` (required `namespace/name` format in `datasets 5.2.0`), and guarded `enable_vae_slicing()` (`hasattr` check in `diffusers 0.43.0`) while passing `dtype=torch.float16` and `safety_checker=None` to prevent false-positive black frames on overhead satellite imagery.
   - **DCGAN One-Sided Label Smoothing (`src/stage3_gan_vae.py`):** Applied `real_labels = 0.9` to prevent discriminator overconfidence during 120-epoch training (`d_loss=0.8619`, `g_loss=2.2458`).
