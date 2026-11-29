# Model Card — Geospatial Generative AI Suite (2548312)

## 1. Model Details
- **Author:** Fredrik Roshan B (Register No: `2548312`)
- **Domain:** Geospatial & Satellite Remote Sensing (Land-Use Text + Overhead RGB Imagery)
- **Project Components:**
  1. **Domain Language Model (`models/gpt2_geospatial/`):** `gpt2` (124.4M parameters, Byte-Level BPE, vocab `50,257`) fine-tuned on curated geospatial text (`LR=5e-5`, `2` epochs, `SEED=8312`) paired with a custom PyTorch `sample_top_k_temp` decoder (`TOP_K=10`).
  2. **Semantic Guardrail (`models/bert_ondomain_clf.joblib`):** `bert-base-uncased` (WordPiece, vocab `30,522`) attention-mask mean-pooled embeddings + `LogisticRegression` binary on-domain classifier.
  3. **Adversarial & Variational Image Generators:** Baseline FC-GAN and upgraded convolutional DCGAN (`models/dcgan_generator.keras`, `GAN_LATENT_DIM=64`, `32×32×3`) plus convolutional $\beta$-VAE (`models/vae_full.keras`, `VAE_BETA=2.0`, `latent_dim=32`).
  4. **Diffusion & Downstream Classifier (`models/eurosat_cnn_classifier.keras`):** Nichol & Dhariwal (2021) cosine schedule (`DIFFUSION_T=500`, `NOISE_SCHEDULE="cosine"`), pretrained `runwayml/stable-diffusion-v1-5` (`fp16`), and a custom Keras EuroSAT 6-class CNN evaluator.

## 2. Intended Use
- **Primary Use:** Academic demonstration of end-to-end multimodal generative AI pipelines: refining rough user prompts into remote-sensing descriptions, verifying domain relevance, synthesizing overhead land-use imagery, and auditing synthetic outputs with an independent classifier and memorization checks.
- **Out-of-Scope Uses:** Operational land-survey mapping, cadastral/legal boundary verification, agricultural yield forecasting, military targeting, or disaster-response decision making.

## 3. Training Data & Licences
- **Text Corpus (`data/train.txt`, `2,913` train / `364` val / `365` test):**
  - `data/wiki_geospatial.txt` (`3,582` cleaned single sentences from 23 Wikipedia articles covering remote sensing and the 6 land-use classes). **Licence:** Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA).
  - `data/my_eurosat_captions.txt` (`60` original domain-written satellite-tile captions across the 6 classes). **Licence:** Project Author (Academic Use).
  - Out-of-domain contrast sentences for the BERT classifier (`300` filtered sentences): `fancyzhx/ag_news`.
- **Image Dataset (`data/eurosat_32x32_splits.npz`):**
  - Subset of **EuroSAT RGB** (`6` selected classes: `AnnualCrop`, `Forest`, `Highway`, `Industrial`, `Residential`, `River`; `800` stratified training images [`133`–`134`/class] and `300` held-out test images [`50`/class], downsampled to `32×32×3`). **Licence:** MIT License (EuroSAT dataset derived from Sentinel-2 Copernicus open data).
- **Pretrained Foundation Checkpoints:** `gpt2` (MIT), `bert-base-uncased` (Apache-2.0), `runwayml/stable-diffusion-v1-5` (CreativeML Open RAIL-M).

## 4. Quantitative Evaluation Metrics (Stages 1–4)
| Stage | Component & Metric | Observed Result |
|---|---|---|
| **Stage 1** | Corpus Tokenization (`3,642` sentences) | GPT-2 BPE mean `27.95` tok (`101,801` total) vs. BERT WordPiece mean `27.69` tok (`100,832` total) |
| **Stage 2 [1(b)]** | Custom Decoding (`T=0.5 / 1.0 / 1.5`, `k=10`) vs. Greedy | Greedy `Distinct-2=0.7519` (`Rep=0.1641`) -> `T=1.0, k=10`: `Distinct-2=0.9429` (`Rep=0.0074`) |
| **Stage 2 [1(c)]** | GPT-2 Fine-Tuning Validation Perplexity | `47.12` (before) -> **`32.81`** (after, `-14.32`) |
| **Stage 2 [1(d)]** | BERT On-Domain Classifier & Novelty Check | **`98.33%`** test accuracy (`N=120`); Novelty mean max cosine sim `0.8365` vs. `2,913` train lines |
| **Stage 3 [2(b)]** | FC-GAN (`30` ep) -> DCGAN (`120` ep) | DCGAN `d_loss=0.8619`, `g_loss=2.2458`; 64-sample `mean_pairwise_l2=9.6300` |
| **Stage 3 [2(c)]** | Convolutional $\beta$-VAE (`80` ep, $\beta=2.0$) | `total_loss=1944.36` (`recon=1936.10`, `kl=4.13`); test pixel MSE `0.008091`; 2D PCA var `72.2%` |
| **Stage 4 [2(d)]** | Cosine Forward Diffusion (`T=500`, `s=0.008`) | $\bar{\alpha}_0=1.0000 \rightarrow \bar{\alpha}_{250}=0.4938 \rightarrow \bar{\alpha}_{499}=0.00001$ |
| **Stage 4 [2(d-2)]** | Stable Diffusion (`20` images, `GS=[3.0, 7.5]`, `steps=[25, 50]`) | CNN target-class alignment `60.0%` (`12/20`); mean confidence `0.7237` (`GS=3.0,25`) -> `0.8192` (`GS=7.5,50`) |
| **Stage 4 [2(e)]** | EuroSAT CNN Classifier (`N_test=300`) | **`84.67%`** test accuracy (`mean_conf=0.9052`); `Residential=1.00`, `Forest=0.98`, `Industrial=0.92`, `AnnualCrop=0.88`, `Highway=0.68`, `River=0.62` |
| **Stage 4 [2(e)]** | 50-Image Nearest-Neighbor Copying Check | **`0`** exact pixel copies; overall L2 `min=0.6861`, `mean=4.3213`, `max=12.0512` |

## 5. Bias & Geographic Representation Risks
- **European Biome Bias:** EuroSAT tiles are sampled exclusively over European cities and landscapes across 34 European countries. Models trained or evaluated on EuroSAT under-represent tropical rainforests, arid desert agriculture, informal settlements, and non-European road grids.
- **Language & Wikipedia Skew:** English Wikipedia articles disproportionately emphasize North American and European land-use terminology (e.g., interstate highways, suburban sprawl), and fine-tuned GPT-2 inherits those regional priors.
- **Perspective Mismatch in Stable Diffusion:** Pretrained `stable-diffusion-v1-5` occasionally defaults to oblique aerial photography (e.g., `Industrial` or `River` banks seen from an angle) rather than strict nadir satellite geometry unless tightly prompted.

## 6. Misuse & Dual-Use Considerations
- **Synthetic Satellite Fabrication:** Photorealistic text-to-satellite generation could be misused to fabricate environmental damage, illegal deforestation, urban encroachment, or false disaster claims if presented without provenance metadata.
- **Unverified Land-Claim Risk:** Downstream CNN classifications (`84.67%` on 6 classes) must never be used as authoritative evidence for property disputes, zoning enforcement, or insurance claims.
- **Surveillance & Dual-Use:** High-resolution overhead synthesis and automated infrastructure classification carry dual-use risks if adapted to sensitive facilities; all generated outputs in this project should be watermarked or clearly labeled as synthetic.

## 7. Technical Limitations
- **Low Spatial Resolution (`32×32`):** DCGAN, $\beta$-VAE, and the EuroSAT CNN operate on `32×32` tiles (`1024` pixels), blurring fine linear features such as narrow rivers (`62%` CNN recall) and secondary highways (`68%` CNN recall).
- **RGB-Only (No Multispectral NIR/SWIR):** Sentinel-2 provides 13 spectral bands including Near-Infrared (B8) and Short-Wave Infrared (B11/B12) essential for NDVI vegetation and water-index separation; discarding non-RGB bands limits vegetation-vs.-water separability.
- **High $\beta$-VAE Regularization Blur:** With `VAE_BETA=2.0` and `N=800` training images, the $\beta$-VAE produces smooth continuous latents ideal for interpolation (`Twist #2`) at the cost of blurry pixel reconstructions and mode concentration (`AnnualCrop` + `Forest` under random prior sampling).
