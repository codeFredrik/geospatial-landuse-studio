# Saved Model Checkpoints Manifest (`models/`)

Large binary model weights and checkpoint directories in `models/` are excluded from Git tracking via `.gitignore` so the repository stays lightweight and well under GitHub's 100 MB file limit. Every artifact below is deterministically reproducible (`SEED = 8312`) using the modular scripts in `src/`.

| Artifact Path | Framework | Architecture & Input/Output Shapes | Parameters | Regenerate Command |
|---|---|---|---|---|
| `models/gpt2_geospatial/` | PyTorch / HF | Fine-tuned `gpt2` causal LM (`LR=5e-5`, 2 epochs, vocab `50,257`) | `124,439,808` | `python src/stage2_gpt2_bert.py` |
| `models/bert_ondomain_clf.joblib` | scikit-learn | `LogisticRegression` on `768`-D mean-pooled `bert-base-uncased` embeddings | `769` | `python src/stage2_gpt2_bert.py` |
| `models/dcgan_generator.keras` | TF / Keras 3 | `Input(64)` -> `Dense(4*4*256)` -> 3x `Conv2DTranspose` -> `(32, 32, 3)` in `[-1, 1]` | `~0.98M` | `python src/stage3_gan_vae.py` |
| `models/dcgan_discriminator.keras` | TF / Keras 3 | `Input(32, 32, 3)` -> 3x `Conv2D` -> `Dense(1)` logits | `~0.66M` | `python src/stage3_gan_vae.py` |
| `models/vae_encoder.keras` | TF / Keras 3 | `Input(32, 32, 3)` -> 3x `Conv2D` -> `z_mean`, `z_log_var`, `z` (`32`-D) | `~0.37M` | `python src/stage3_gan_vae.py` |
| `models/vae_decoder.keras` | TF / Keras 3 | `Input(32)` -> `Dense(4*4*128)` -> 3x `Conv2DTranspose` -> `(32, 32, 3)` in `[0, 1]` | `~0.31M` | `python src/stage3_gan_vae.py` |
| `models/vae_full.keras` | TF / Keras 3 | Custom `BetaVAE` (`VAE_BETA=2.0`) wrapping encoder and decoder | `~0.68M` | `python src/stage3_gan_vae.py` |
| `models/eurosat_cnn_classifier.keras` | TF / Keras 3 | 3-block `Conv2D` + `BatchNorm` + `GAP` -> `Dense(6, softmax)` (`84.67%` test acc) | `~0.31M` | `python src/stage4_diffusion_eval.py` |

## Loading Checkpoints in Code

```python
import joblib
import keras
from transformers import AutoModelForCausalLM, AutoTokenizer
import src.stage3_gan_vae  # Registers Sampling & BetaVAE custom Keras 3 classes

gpt2_tok = AutoTokenizer.from_pretrained("models/gpt2_geospatial")
gpt2_mdl = AutoModelForCausalLM.from_pretrained("models/gpt2_geospatial")
bert_clf = joblib.load("models/bert_ondomain_clf.joblib")
dcgan_g  = keras.models.load_model("models/dcgan_generator.keras")
vae_dec  = keras.models.load_model("models/vae_decoder.keras")
cnn_clf  = keras.models.load_model("models/eurosat_cnn_classifier.keras")
```
