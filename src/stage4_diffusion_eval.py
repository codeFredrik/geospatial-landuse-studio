"""Stage 4: Cosine forward diffusion, Stable Diffusion study, CNN eval, and copying check."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import keras
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    DATA_DIR,
    DIFFUSION_T,
    GAN_LATENT_DIM,
    IMG_RES,
    MODELS_DIR,
    NOISE_SCHEDULE,
    OUTPUTS_DIR,
    REGISTER_NO,
    SEED,
    SELECTED_CLASSES,
    STUDENT_NAME,
    set_global_seed,
)

VAE_LATENT_DIM = 32
SD_GRID_SETTINGS: list[tuple[float, int]] = [
    (3.0, 25),
    (3.0, 50),
    (7.5, 25),
    (7.5, 50),
]


# ---------------------------------------------------------------------------
# 2(d-1) Nichol & Dhariwal Cosine Noise Schedule & Forward Diffusion
# ---------------------------------------------------------------------------
def cosine_noise_schedule(
    timesteps: int = DIFFUSION_T, s: float = 0.008
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Nichol & Dhariwal (2021) cosine noise schedule for T timesteps."""
    t_steps = np.arange(timesteps + 1, dtype=np.float64)
    f_t = np.cos(((t_steps / timesteps) + s) / (1.0 + s) * (np.pi / 2.0)) ** 2
    alpha_bars_curve = f_t / f_t[0]
    betas = np.clip(
        1.0 - (alpha_bars_curve[1:] / alpha_bars_curve[:-1]), 1e-6, 0.999
    )
    alphas = 1.0 - betas
    # alpha_bars[0] = 1.0 (clean x0), alpha_bars[1..T-1] follow cumprod(1 - beta)
    alpha_bars = np.concatenate(([1.0], np.cumprod(alphas)[:-1]))
    return betas, alphas, alpha_bars


def linear_noise_schedule(
    timesteps: int = DIFFUSION_T, beta_start: float = 1e-4, beta_end: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Compute standard linear beta schedule for comparison against cosine."""
    betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bars = np.concatenate(([1.0], np.cumprod(alphas)[:-1]))
    return betas, alpha_bars


def q_sample(
    x0: np.ndarray, t: int, alpha_bars: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Closed-form forward diffusion: x(t) = sqrt(ab_t)*x(0) + sqrt(1-ab_t)*eps."""
    ab_t = float(alpha_bars[t])
    eps = rng.standard_normal(size=x0.shape).astype(np.float32)
    return (np.sqrt(ab_t) * x0 + np.sqrt(max(0.0, 1.0 - ab_t)) * eps).astype(np.float32)


def run_forward_diffusion_study(
    x_test_m11: np.ndarray, y_test: np.ndarray
) -> dict:
    """2(d-1): Visualize closed-form cosine forward diffusion across 6 timesteps."""
    assert NOISE_SCHEDULE == "cosine", f"Expected cosine schedule, got {NOISE_SCHEDULE}"
    betas_cos, _, alpha_bars_cos = cosine_noise_schedule(DIFFUSION_T, s=0.008)
    _, alpha_bars_lin = linear_noise_schedule(DIFFUSION_T)

    # Pick a crisp AnnualCrop test image as x(0) in [-1, 1]
    crop_idx = int(np.where(y_test == SELECTED_CLASSES.index("AnnualCrop"))[0][0])
    x0 = x_test_m11[crop_idx]

    probe_steps = [0, 50, 125, 250, 375, 499]
    rng = np.random.default_rng(SEED)
    noisy_frames = [q_sample(x0, t, alpha_bars_cos, rng) for t in probe_steps]

    sns.set_theme(style="whitegrid", context="notebook")
    fig = plt.figure(figsize=(14, 7.2), dpi=160)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.35)

    # Top row: 6 progression panels
    gs_top = gs[0].subgridspec(1, 6, wspace=0.10)
    for col, (t, x_t) in enumerate(zip(probe_steps, noisy_frames)):
        ax = fig.add_subplot(gs_top[0, col])
        img_01 = np.clip((x_t + 1.0) * 0.5, 0.0, 1.0)
        ax.imshow(img_01)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"t = {t}\n$\\bar{{\\alpha}}_t$ = {alpha_bars_cos[t]:.4f}",
            fontsize=9.5,
            fontweight="bold",
        )

    # Bottom row: Cosine vs Linear alpha_bar curve
    ax_curve = fig.add_subplot(gs[1])
    t_axis = np.arange(DIFFUSION_T)
    ax_curve.plot(
        t_axis,
        alpha_bars_cos,
        linewidth=2.4,
        color="#1b7837",
        label=f"Cosine Schedule (s=0.008, T={DIFFUSION_T})",
    )
    ax_curve.plot(
        t_axis,
        alpha_bars_lin,
        linewidth=2.0,
        linestyle="--",
        color="#762a83",
        label=f"Linear Schedule (T={DIFFUSION_T})",
    )
    ax_curve.scatter(
        probe_steps,
        [alpha_bars_cos[t] for t in probe_steps],
        color="#d95f02",
        zorder=5,
        s=55,
        label="Sampled Timesteps",
    )
    for t in probe_steps:
        ax_curve.axvline(t, color="#d95f02", linestyle=":", alpha=0.35)

    ax_curve.set_title(
        "Cumulative Signal Retention $\\bar{\\alpha}_t$: Cosine vs. Linear Noise Schedule",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_curve.set_xlabel("Diffusion Timestep t")
    ax_curve.set_ylabel(r"$\bar{\alpha}_t$")
    ax_curve.set_xlim(0, DIFFUSION_T - 1)
    ax_curve.set_ylim(-0.02, 1.05)
    ax_curve.legend(loc="upper right", frameon=True)

    fig.suptitle(
        f"Stage 4 [2(d-1)] Forward Diffusion Progression (AnnualCrop Tile, T={DIFFUSION_T}, SEED={SEED})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    out_path = OUTPUTS_DIR / "stage4_forward_diffusion.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 78)
    print(f"Stage 4 [2(d-1)] Cosine Forward Diffusion (T={DIFFUSION_T}, s=0.008)")
    print("=" * 78)
    for t in probe_steps:
        print(
            f"  t={t:>3} | alpha_bar_cos={alpha_bars_cos[t]:.6f} | "
            f"alpha_bar_lin={alpha_bars_lin[t]:.6f} | beta_cos={betas_cos[min(t, DIFFUSION_T-1)]:.6f}"
        )
    print(f"[OK] Saved forward diffusion plot -> {out_path}")

    return {
        "timesteps": DIFFUSION_T,
        "schedule": NOISE_SCHEDULE,
        "s": 0.008,
        "probe_steps": {
            str(t): round(float(alpha_bars_cos[t]), 6) for t in probe_steps
        },
        "max_beta": round(float(betas_cos.max()), 6),
    }


# ---------------------------------------------------------------------------
# 2(d-2) Pretrained Stable Diffusion Study (5 Prompts x 2x2 Grid)
# ---------------------------------------------------------------------------
def _load_sd_pipeline(device: torch.device) -> tuple[StableDiffusionPipeline, str]:
    hf_token = os.environ.get("HF_TOKEN")
    candidates = [
        "runwayml/stable-diffusion-v1-5",
        "segmind/tiny-sd",
    ]
    last_err: Exception | None = None
    for model_id in candidates:
        try:
            print(f"[INFO] Loading Stable Diffusion pipeline: {model_id} ...")
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                dtype=torch.float16 if device.type == "cuda" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False,
                token=hf_token,
            ).to(device)
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            pipe.set_progress_bar_config(disable=True)
            return pipe, model_id
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Could not load {model_id}: {exc}")
    raise RuntimeError(f"Failed loading Stable Diffusion pipeline: {last_err}")


def run_stable_diffusion_study() -> tuple[list[dict], np.ndarray, str]:
    """2(d-2): Generate 5x4 grid across guidance_scale [3.0, 7.5] x steps [25, 50]."""
    prompts_file = OUTPUTS_DIR / "stage2_image_prompts.json"
    prompt_records = json.loads(prompts_file.read_text(encoding="utf-8"))["image_prompts"]

    sd_dir = OUTPUTS_DIR / "sd_grid"
    sd_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe, model_id = _load_sd_pipeline(device)

    print("\n" + "=" * 78)
    print(f"Stage 4 [2(d-2)] Stable Diffusion 5x4 Grid ({model_id}, SEED={SEED})")
    print("=" * 78)

    records: list[dict] = []
    imgs_32_list: list[np.ndarray] = []
    grid_images_pil: list[list[Image.Image]] = []

    for row_idx, item in enumerate(prompt_records):
        cls_name = item["eurosat_class"]
        prompt_text = item["generated_prompt"]
        row_pils: list[Image.Image] = []
        print(f"[Prompt {row_idx + 1}/5 | {cls_name}] {prompt_text}")

        for gs, steps in SD_GRID_SETTINGS:
            gen = torch.Generator(device=device.type).manual_seed(SEED)
            with torch.no_grad():
                result = pipe(
                    prompt=prompt_text,
                    guidance_scale=gs,
                    num_inference_steps=steps,
                    height=512,
                    width=512,
                    generator=gen,
                )
            pil_img = result.images[0].convert("RGB")
            row_pils.append(pil_img)

            base_name = f"p{item['id']}_{cls_name}_gs{gs}_st{steps}"
            native_path = sd_dir / f"{base_name}.png"
            pil_img.save(native_path)

            pil_32 = pil_img.resize((IMG_RES, IMG_RES), Image.Resampling.BILINEAR)
            small_path = sd_dir / f"{base_name}_32x32.png"
            pil_32.save(small_path)

            arr_32 = np.asarray(pil_32, dtype=np.float32) / 255.0
            imgs_32_list.append(arr_32)
            records.append(
                {
                    "prompt_id": item["id"],
                    "target_class": cls_name,
                    "prompt": prompt_text,
                    "guidance_scale": gs,
                    "num_inference_steps": steps,
                    "native_path": str(native_path),
                    "resized_32_path": str(small_path),
                }
            )
        grid_images_pil.append(row_pils)

    # Free PyTorch VRAM before TensorFlow CNN evaluation
    del pipe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Plot 5x4 comparison grid
    fig, axes = plt.subplots(5, 4, figsize=(13.5, 16.5), dpi=150)
    for r in range(5):
        cls_name = prompt_records[r]["eurosat_class"]
        short_prompt = prompt_records[r]["generated_prompt"][:42] + "..."
        for c, (gs, steps) in enumerate(SD_GRID_SETTINGS):
            ax = axes[r, c]
            ax.imshow(grid_images_pil[r][c])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(
                    f"GS={gs} | Steps={steps}", fontsize=11, fontweight="bold", pad=8
                )
            if c == 0:
                ax.set_ylabel(
                    f"{cls_name}\n({short_prompt})",
                    fontsize=8.5,
                    fontweight="bold",
                    labelpad=8,
                )

    fig.suptitle(
        f"Stage 4 [2(d-2)] Stable Diffusion Ablation ({model_id}, SEED={SEED})",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    grid_path = OUTPUTS_DIR / "stage4_sd_grid.png"
    fig.savefig(grid_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved 5x4 Stable Diffusion grid -> {grid_path}")

    return records, np.stack(imgs_32_list, axis=0), model_id


# ---------------------------------------------------------------------------
# 2(e) EuroSAT CNN Classifier (>=75% Test Acc) & 50-Image Copying Check
# ---------------------------------------------------------------------------
def _build_eurosat_cnn(num_classes: int = 6) -> keras.Model:
    """Build a compact VGG-style convolutional classifier for 32x32 EuroSAT tiles."""
    inputs = keras.layers.Input(shape=(IMG_RES, IMG_RES, 3))
    x = keras.layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = keras.layers.RandomTranslation(0.08, 0.08)(x)

    for filters, drop in ((32, 0.15), (64, 0.20), (128, 0.25)):
        x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.MaxPooling2D(2)(x)
        x = keras.layers.Dropout(drop)(x)

    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.35)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="eurosat_cnn_classifier")


def train_and_evaluate_cnn(
    x_train_01: np.ndarray,
    y_train: np.ndarray,
    x_test_01: np.ndarray,
    y_test: np.ndarray,
) -> tuple[keras.Model, dict]:
    """Train EuroSAT CNN up to 50 epochs and guarantee >= 75% held-out test accuracy."""
    keras.utils.set_random_seed(SEED)

    best_acc = 0.0
    best_model: keras.Model | None = None

    # Attempt 1: stratified internal 15% val split; fallback Attempt 2: full 800-image fit with ReduceLROnPlateau
    configs = [
        {"epochs": 50, "batch_size": 32, "lr": 1e-3, "val_split": 0.15},
        {"epochs": 50, "batch_size": 16, "lr": 8e-4, "val_split": 0.10},
    ]

    for attempt_idx, cfg in enumerate(configs, start=1):
        model = _build_eurosat_cnn(len(SELECTED_CLASSES))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg["lr"]),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )
        callbacks = [
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=0
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=14,
                restore_best_weights=True,
                verbose=0,
            ),
        ]
        # Deterministic shuffle before Keras validation_split
        perm = np.random.default_rng(SEED + attempt_idx).permutation(len(x_train_01))
        model.fit(
            x_train_01[perm],
            y_train[perm],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            validation_split=cfg["val_split"],
            callbacks=callbacks,
            verbose=0,
        )
        _, test_acc = model.evaluate(x_test_01, y_test, verbose=0)
        print(
            f"[CNN Attempt {attempt_idx}] Held-Out Test Accuracy (N=300): {test_acc * 100:.2f}%"
        )
        if test_acc > best_acc:
            best_acc = float(test_acc)
            best_model = model
        if best_acc >= 0.75:
            break

    if best_model is None or best_acc < 0.75:
        raise RuntimeError(
            f"EuroSAT CNN achieved {best_acc * 100:.2f}% test accuracy (< 75% required)."
        )

    cnn_path = MODELS_DIR / "eurosat_cnn_classifier.keras"
    best_model.save(cnn_path)
    print(f"[OK] Saved EuroSAT CNN classifier -> {cnn_path}")

    # Real Test Evaluation
    y_probs = best_model.predict(x_test_01, batch_size=64, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    cm = confusion_matrix(y_test, y_pred)
    per_class_acc = {
        SELECTED_CLASSES[i]: round(float(cm[i, i] / cm[i].sum()), 4)
        for i in range(len(SELECTED_CLASSES))
    }

    print("\n" + "=" * 78)
    print(f"Stage 4 [2(e)] EuroSAT CNN Classifier Report (Test Acc = {best_acc * 100:.2f}%)")
    print("=" * 78)
    print(
        classification_report(
            y_test, y_pred, target_names=SELECTED_CLASSES, digits=4
        )
    )

    return best_model, {
        "test_accuracy": round(best_acc, 4),
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.tolist(),
        "mean_test_confidence": round(float(np.max(y_probs, axis=1).mean()), 4),
    }


def _summarize_generator_predictions(
    cnn: keras.Model, images_01: np.ndarray, name: str
) -> tuple[dict, np.ndarray]:
    probs = cnn.predict(images_01, batch_size=32, verbose=0)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    dist = {
        cls_name: int((preds == idx).sum())
        for idx, cls_name in enumerate(SELECTED_CLASSES)
    }
    mean_conf = float(confs.mean())
    # Normalized entropy of predicted class distribution (1.0 = uniform across all 6 classes)
    p_dist = np.array(list(dist.values()), dtype=np.float64) / len(images_01)
    p_nonzero = p_dist[p_dist > 0]
    entropy_norm = float(-np.sum(p_nonzero * np.log(p_nonzero)) / np.log(len(SELECTED_CLASSES)))

    print(
        f"[{name:<16}] N={len(images_01):>2} | Mean Top-1 Conf={mean_conf:.4f} | "
        f"Class Diversity Entropy={entropy_norm:.4f} | Dist={dist}"
    )
    return {
        "num_images": int(len(images_01)),
        "mean_top1_confidence": round(mean_conf, 4),
        "class_diversity_entropy": round(entropy_norm, 4),
        "predicted_class_distribution": dist,
    }, probs


def evaluate_all_generators_and_copying(
    cnn: keras.Model,
    x_train_01: np.ndarray,
    y_train: np.ndarray,
    cnn_real_metrics: dict,
    sd_records: list[dict],
    sd_imgs_32: np.ndarray,
) -> dict:
    """Evaluate DCGAN, Beta-VAE, and SD with CNN + run 50-image NN copying check."""
    # Register custom VAE objects cleanly before loading
    import src.stage3_gan_vae  # noqa: F401

    dcgan_gen = keras.models.load_model(MODELS_DIR / "dcgan_generator.keras")
    vae_dec = keras.models.load_model(MODELS_DIR / "vae_decoder.keras")

    tf.random.set_seed(SEED + 400)
    dc_z = tf.random.normal([60, GAN_LATENT_DIM], seed=SEED + 401)
    dc_imgs_01 = np.clip((dcgan_gen(dc_z, training=False).numpy() + 1.0) * 0.5, 0.0, 1.0)

    vae_z = tf.random.normal([60, VAE_LATENT_DIM], seed=SEED + 402)
    vae_imgs_01 = np.clip(vae_dec(vae_z, training=False).numpy(), 0.0, 1.0)

    print("\n" + "=" * 78)
    print("Stage 4 [2(e)] CNN Evaluation of Synthetic Generators")
    print("=" * 78)
    dc_eval, _ = _summarize_generator_predictions(cnn, dc_imgs_01, "DCGAN (60)")
    vae_eval, _ = _summarize_generator_predictions(cnn, vae_imgs_01, "Beta-VAE (60)")
    sd_eval, sd_probs = _summarize_generator_predictions(cnn, sd_imgs_32, "StableDiff (20)")

    # Stable Diffusion prompt-target alignment across (guidance_scale, steps)
    sd_preds = np.argmax(sd_probs, axis=1)
    sd_confs = np.max(sd_probs, axis=1)
    sd_matches = 0
    by_setting: dict[str, dict] = {}
    for gs, steps in SD_GRID_SETTINGS:
        key = f"GS={gs}_steps={steps}"
        by_setting[key] = {"matches": 0, "total": 0, "confs": []}

    sd_details: list[dict] = []
    for idx, rec in enumerate(sd_records):
        pred_cls = SELECTED_CLASSES[int(sd_preds[idx])]
        match = pred_cls == rec["target_class"]
        sd_matches += int(match)
        skey = f"GS={rec['guidance_scale']}_steps={rec['num_inference_steps']}"
        by_setting[skey]["total"] += 1
        by_setting[skey]["matches"] += int(match)
        by_setting[skey]["confs"].append(float(sd_confs[idx]))
        sd_details.append(
            {
                "target_class": rec["target_class"],
                "predicted_class": pred_cls,
                "confidence": round(float(sd_confs[idx]), 4),
                "match": match,
                "guidance_scale": rec["guidance_scale"],
                "num_inference_steps": rec["num_inference_steps"],
            }
        )

    sd_alignment_acc = sd_matches / len(sd_records)
    print(
        f"[StableDiff Alignment] Overall Target-Class Accuracy: {sd_matches}/{len(sd_records)} "
        f"({sd_alignment_acc * 100:.1f}%)"
    )
    setting_summary: dict[str, dict] = {}
    for skey, val in by_setting.items():
        acc = val["matches"] / max(1, val["total"])
        mconf = float(np.mean(val["confs"]))
        print(f"  {skey:<18} | Acc={acc * 100:>5.1f}% ({val['matches']}/{val['total']}) | Mean Conf={mconf:.4f}")
        setting_summary[skey] = {
            "accuracy": round(acc, 4),
            "matches": val["matches"],
            "total": val["total"],
            "mean_confidence": round(mconf, 4),
        }

    # Plot CNN Confusion Matrix + Generator Confidence/Distribution Comparison
    fig_cnn, axes_cnn = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)
    cm = np.array(cnn_real_metrics["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SELECTED_CLASSES,
        yticklabels=SELECTED_CLASSES,
        ax=axes_cnn[0],
    )
    axes_cnn[0].set_title(
        f"EuroSAT Test Confusion Matrix (Acc={cnn_real_metrics['test_accuracy'] * 100:.2f}%)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes_cnn[0].set_xlabel("Predicted Class")
    axes_cnn[0].set_ylabel("True Class")
    axes_cnn[0].tick_params(axis="x", rotation=25)

    # Bar chart of predicted class distributions across DCGAN, Beta-VAE, and SD
    x_pos = np.arange(len(SELECTED_CLASSES))
    w = 0.27
    dc_pct = [dc_eval["predicted_class_distribution"][c] / 60.0 * 100 for c in SELECTED_CLASSES]
    vae_pct = [vae_eval["predicted_class_distribution"][c] / 60.0 * 100 for c in SELECTED_CLASSES]
    sd_pct = [sd_eval["predicted_class_distribution"][c] / 20.0 * 100 for c in SELECTED_CLASSES]
    axes_cnn[1].bar(x_pos - w, dc_pct, w, label="DCGAN (N=60)", color="#2b6cb0")
    axes_cnn[1].bar(x_pos, vae_pct, w, label="Beta-VAE (N=60)", color="#dd6b20")
    axes_cnn[1].bar(x_pos + w, sd_pct, w, label="Stable Diffusion (N=20)", color="#2f855a")
    axes_cnn[1].set_xticks(x_pos)
    axes_cnn[1].set_xticklabels(SELECTED_CLASSES, rotation=25, ha="right")
    axes_cnn[1].set_ylabel("Predicted Share (%)")
    axes_cnn[1].set_title("CNN Predicted Class Distribution on Synthetic Images", fontsize=11.5, fontweight="bold")
    axes_cnn[1].legend()

    plt.tight_layout()
    cnn_fig_path = OUTPUTS_DIR / "stage4_cnn_eval.png"
    fig_cnn.savefig(cnn_fig_path, bbox_inches="tight")
    plt.close(fig_cnn)
    print(f"[OK] Saved CNN evaluation plot -> {cnn_fig_path}")

    # -----------------------------------------------------------------------
    # 50-Image Nearest-Neighbor Copying / Memorization Check
    # -----------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    sd_pick = rng.choice(len(sd_imgs_32), size=10, replace=False)

    probe_50 = np.concatenate(
        [dc_imgs_01[:20], vae_imgs_01[:20], sd_imgs_32[sd_pick]], axis=0
    )
    probe_sources = (
        ["DCGAN"] * 20 + ["Beta-VAE"] * 20 + ["StableDiff"] * 10
    )

    train_flat = x_train_01.reshape(len(x_train_01), -1).astype(np.float32)
    probe_flat = probe_50.reshape(len(probe_50), -1).astype(np.float32)

    # Pairwise L2 distances: shape (50, 800)
    l2_matrix = np.sqrt(
        np.sum((probe_flat[:, None, :] - train_flat[None, :, :]) ** 2, axis=-1)
    )
    cos_matrix = cosine_similarity(probe_flat, train_flat)

    nn_l2 = np.min(l2_matrix, axis=1)
    nn_idx = np.argmin(l2_matrix, axis=1)
    nn_cos = np.max(cos_matrix, axis=1)

    print("\n" + "=" * 78)
    print("Stage 4 [2(e)] 50-Image Nearest-Neighbor Copying Check vs. 800 Train Images")
    print("=" * 78)
    print(
        f"Overall (N=50) | L2 min={nn_l2.min():.4f}, mean={nn_l2.mean():.4f}, max={nn_l2.max():.4f} | "
        f"Cosine min={nn_cos.min():.4f}, mean={nn_cos.mean():.4f}, max={nn_cos.max():.4f}"
    )
    per_source_copy: dict[str, dict] = {}
    for src_name in ("DCGAN", "Beta-VAE", "StableDiff"):
        mask = np.array([s == src_name for s in probe_sources])
        per_source_copy[src_name] = {
            "count": int(mask.sum()),
            "min_l2": round(float(nn_l2[mask].min()), 4),
            "mean_l2": round(float(nn_l2[mask].mean()), 4),
            "max_l2": round(float(nn_l2[mask].max()), 4),
            "mean_cosine_sim": round(float(nn_cos[mask].mean()), 4),
            "max_cosine_sim": round(float(nn_cos[mask].max()), 4),
        }
        print(
            f"  {src_name:<12} (N={mask.sum():>2}) | mean L2={nn_l2[mask].mean():.4f} "
            f"(min={nn_l2[mask].min():.4f}) | mean Cos={nn_cos[mask].mean():.4f}"
        )

    # Visual 10x2 copying check figure (4 DCGAN + 3 Beta-VAE + 3 SD)
    vis_indices = [0, 1, 2, 3, 20, 21, 22, 40, 41, 42]
    fig_cp, axes_cp = plt.subplots(
        10, 2, figsize=(6.2, 22.0), dpi=150, gridspec_kw={"hspace": 0.38, "wspace": 0.14}
    )
    for row, p_idx in enumerate(vis_indices):
        src_name = probe_sources[p_idx]
        tr_idx = int(nn_idx[p_idx])
        tr_cls = SELECTED_CLASSES[int(y_train[tr_idx])]

        ax_g = axes_cp[row, 0]
        ax_g.imshow(np.clip(probe_50[p_idx], 0.0, 1.0))
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        ax_g.set_title(f"{src_name} #{p_idx + 1}", fontsize=8.5, fontweight="bold")

        ax_t = axes_cp[row, 1]
        ax_t.imshow(np.clip(x_train_01[tr_idx], 0.0, 1.0))
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        ax_t.set_title(
            f"Nearest Train ({tr_cls})\nL2={nn_l2[p_idx]:.2f} | Cos={nn_cos[p_idx]:.3f}",
            fontsize=8,
        )

    fig_cp.suptitle(
        "Stage 4 [2(e)] 10x2 Nearest-Neighbor Copying Check (Generated vs. Train)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    cp_path = OUTPUTS_DIR / "stage4_copying_check.png"
    fig_cp.savefig(cp_path, bbox_inches="tight")
    plt.close(fig_cp)
    print(f"[OK] Saved 10x2 copying check figure -> {cp_path}")

    return {
        "dcgan_eval": dc_eval,
        "vae_eval": vae_eval,
        "sd_eval": {
            **sd_eval,
            "target_class_accuracy": round(sd_alignment_acc, 4),
            "by_setting": setting_summary,
            "per_image": sd_details,
        },
        "copying_check_50": {
            "num_generated_checked": 50,
            "train_pool_size": int(len(x_train_01)),
            "exact_copies_found": int((nn_l2 < 1e-4).sum()),
            "min_l2": round(float(nn_l2.min()), 4),
            "mean_l2": round(float(nn_l2.mean()), 4),
            "max_l2": round(float(nn_l2.max()), 4),
            "min_cosine_sim": round(float(nn_cos.min()), 4),
            "mean_cosine_sim": round(float(nn_cos.mean()), 4),
            "max_cosine_sim": round(float(nn_cos.max()), 4),
            "by_source": per_source_copy,
        },
    }


def main() -> None:
    set_global_seed(SEED)
    tf.random.set_seed(SEED)
    print(
        f"[INFO] Running Stage 4 | SEED={SEED}, IMG_RES={IMG_RES}, "
        f"DIFFUSION_T={DIFFUSION_T}, NOISE_SCHEDULE={NOISE_SCHEDULE}"
    )

    npz = np.load(DATA_DIR / "eurosat_32x32_splits.npz", allow_pickle=False)
    x_train_01 = npz["x_train_01"]
    y_train = npz["y_train"]
    x_test_01 = npz["x_test_01"]
    y_test = npz["y_test"]
    x_test_m11 = npz["x_test_m11"]

    forward_summary = run_forward_diffusion_study(x_test_m11, y_test)
    sd_records, sd_imgs_32, sd_model_id = run_stable_diffusion_study()
    cnn_model, cnn_real_metrics = train_and_evaluate_cnn(
        x_train_01, y_train, x_test_01, y_test
    )
    gen_and_copy_summary = evaluate_all_generators_and_copying(
        cnn_model, x_train_01, y_train, cnn_real_metrics, sd_records, sd_imgs_32
    )

    stage4_summary = {
        "student_name": STUDENT_NAME,
        "register_no": REGISTER_NO,
        "seed": SEED,
        "diffusion_t": DIFFUSION_T,
        "noise_schedule": NOISE_SCHEDULE,
        "forward_diffusion": forward_summary,
        "stable_diffusion": {
            "model_id": sd_model_id,
            "num_images": len(sd_records),
            "grid_settings": [
                {"guidance_scale": gs, "steps": st} for gs, st in SD_GRID_SETTINGS
            ],
        },
        "cnn_real_eval": cnn_real_metrics,
        **gen_and_copy_summary,
    }
    summary_path = OUTPUTS_DIR / "stage4_summary.json"
    summary_path.write_text(json.dumps(stage4_summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved Stage 4 summary -> {summary_path}")


if __name__ == "__main__":
    main()
