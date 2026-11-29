"""Stage 3: EuroSAT 32x32 prep, FC-GAN -> DCGAN, Beta-VAE, and Twist 2 latent walk GIF."""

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
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    GAN_LATENT_DIM,
    IMG_RES,
    LOCAL_EUROSAT_DIR,
    MODELS_DIR,
    N_TRAIN_IMAGES,
    OUTPUTS_DIR,
    REGISTER_NO,
    SEED,
    SELECTED_CLASSES,
    STUDENT_NAME,
    VAE_BETA,
    resolve_eurosat_root,
    set_global_seed,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
VAE_LATENT_DIM = 32
N_TEST_IMAGES = 300  # 50 per class across 6 classes


def _set_tf_seeds(seed: int = SEED) -> None:
    set_global_seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


# ---------------------------------------------------------------------------
# 2(a) EuroSAT RGB Dataset Preparation
# ---------------------------------------------------------------------------
def prepare_eurosat_splits(
    force_rebuild: bool = False,
) -> dict[str, np.ndarray | list[str]]:
    """Load, resize (32x32), stratify-split (800 train / 300 test), and cache splits."""
    npz_path = DATA_DIR / "eurosat_32x32_splits.npz"
    if npz_path.exists() and not force_rebuild:
        data = np.load(npz_path, allow_pickle=False)
        print(
            f"[OK] Loaded cached EuroSAT 32x32 splits <- {npz_path} "
            f"(train={len(data['x_train_01'])}, test={len(data['x_test_01'])})"
        )
        return {k: data[k] for k in data.files}

    eurosat_root = resolve_eurosat_root(LOCAL_EUROSAT_DIR)
    rng = np.random.default_rng(SEED)

    # Balance class pool to min available count (2,500) so stratified sampling yields
    # ~133-134 train images/class (total 800) and exactly 50 test images/class (total 300).
    class_file_lists: dict[str, list[Path]] = {}
    for cls_name in SELECTED_CLASSES:
        cls_dir = eurosat_root / cls_name
        files = sorted(
            p
            for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(f"No images found in {cls_dir}")
        class_file_lists[cls_name] = files

    min_per_class = min(len(v) for v in class_file_lists.values())
    all_paths: list[str] = []
    all_labels: list[int] = []
    for cls_idx, cls_name in enumerate(SELECTED_CLASSES):
        files = list(class_file_lists[cls_name])
        perm = rng.permutation(len(files))[:min_per_class]
        for p_idx in perm:
            all_paths.append(str(files[int(p_idx)]))
            all_labels.append(cls_idx)

    all_paths_arr = np.array(all_paths)
    all_labels_arr = np.array(all_labels, dtype=np.int32)

    rem_paths, test_paths, rem_labels, test_labels = train_test_split(
        all_paths_arr,
        all_labels_arr,
        test_size=N_TEST_IMAGES,
        stratify=all_labels_arr,
        random_state=SEED,
    )

    train_paths, _, train_labels, _ = train_test_split(
        rem_paths,
        rem_labels,
        train_size=N_TRAIN_IMAGES,
        stratify=rem_labels,
        random_state=SEED,
    )

    def _load_resized(paths: np.ndarray) -> np.ndarray:
        imgs = []
        for path_str in paths:
            with Image.open(path_str) as img:
                rgb = img.convert("RGB").resize(
                    (IMG_RES, IMG_RES), Image.Resampling.BILINEAR
                )
                imgs.append(np.asarray(rgb, dtype=np.float32))
        return np.stack(imgs, axis=0) / 255.0

    x_train_01 = _load_resized(train_paths)
    x_test_01 = _load_resized(test_paths)
    x_train_m11 = (x_train_01 * 2.0 - 1.0).astype(np.float32)
    x_test_m11 = (x_test_01 * 2.0 - 1.0).astype(np.float32)

    np.savez_compressed(
        npz_path,
        x_train_01=x_train_01,
        x_test_01=x_test_01,
        x_train_m11=x_train_m11,
        x_test_m11=x_test_m11,
        y_train=train_labels,
        y_test=test_labels,
        class_names=np.array(SELECTED_CLASSES),
        train_paths=train_paths,
        test_paths=test_paths,
    )
    print(
        f"[OK] Saved stratified EuroSAT 32x32 splits -> {npz_path} "
        f"(Train={len(x_train_01)}, Test={len(x_test_01)})"
    )
    return {
        "x_train_01": x_train_01,
        "x_test_01": x_test_01,
        "x_train_m11": x_train_m11,
        "x_test_m11": x_test_m11,
        "y_train": train_labels,
        "y_test": test_labels,
        "class_names": np.array(SELECTED_CLASSES),
        "train_paths": train_paths,
        "test_paths": test_paths,
    }


def plot_data_overview(
    x_train_01: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    out_path: Path = OUTPUTS_DIR / "stage3_data_overview.png",
) -> dict[str, dict[str, int]]:
    """Plot class balance bars and a 6x4 real sample grid."""
    train_counts = [int((y_train == i).sum()) for i in range(len(SELECTED_CLASSES))]
    test_counts = [int((y_test == i).sum()) for i in range(len(SELECTED_CLASSES))]

    print("\n" + "=" * 72)
    print(f"Stage 3 [2(a)] EuroSAT 32x32 Stratified Splits (SEED={SEED})")
    print("=" * 72)
    print(f"{'Class':<18} {'Train (N=800)':>15} {'Test (N=300)':>15}")
    print("-" * 72)
    class_summary: dict[str, dict[str, int]] = {}
    for idx, cls_name in enumerate(SELECTED_CLASSES):
        print(f"{cls_name:<18} {train_counts[idx]:>15} {test_counts[idx]:>15}")
        class_summary[cls_name] = {
            "train": train_counts[idx],
            "test": test_counts[idx],
        }
    print("=" * 72)

    sns.set_theme(style="whitegrid", context="notebook")
    fig = plt.figure(figsize=(14, 7.5), dpi=160)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.22)

    # Left: Class balance grouped bar chart
    ax_bar = fig.add_subplot(gs[0, 0])
    x_pos = np.arange(len(SELECTED_CLASSES))
    width = 0.38
    b1 = ax_bar.bar(x_pos - width / 2, train_counts, width, label="Train (800)", color="#2b6cb0")
    b2 = ax_bar.bar(x_pos + width / 2, test_counts, width, label="Test (300)", color="#dd6b20")
    ax_bar.bar_label(b1, padding=2, fontsize=8.5)
    ax_bar.bar_label(b2, padding=2, fontsize=8.5)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(SELECTED_CLASSES, rotation=25, ha="right")
    ax_bar.set_ylabel("Image Count")
    ax_bar.set_ylim(0, max(train_counts) * 1.18)
    ax_bar.set_title("Stratified Class Distribution", fontsize=12, fontweight="bold")
    ax_bar.legend()

    # Right: 6x4 sample grid
    gs_grid = gs[0, 1].subgridspec(6, 4, hspace=0.18, wspace=0.08)
    for row, cls_name in enumerate(SELECTED_CLASSES):
        cls_indices = np.where(y_train == row)[0][:4]
        for col, img_idx in enumerate(cls_indices):
            ax_img = fig.add_subplot(gs_grid[row, col])
            ax_img.imshow(np.clip(x_train_01[img_idx], 0.0, 1.0))
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            if col == 0:
                ax_img.set_ylabel(cls_name, rotation=0, labelpad=38, va="center", fontsize=9, fontweight="bold")

    fig.suptitle(
        f"EuroSAT RGB {IMG_RES}x{IMG_RES} Dataset Overview (Train={len(x_train_01)}, Test={len(y_test)}, SEED={SEED})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved dataset overview -> {out_path}")
    return class_summary


# ---------------------------------------------------------------------------
# Helpers for GAN/VAE Image Grids & Diversity Metrics
# ---------------------------------------------------------------------------
def _save_square_grid(
    images_01: np.ndarray,
    out_path: Path,
    title: str,
    nrows: int = 4,
    ncols: int = 4,
) -> None:
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.7, nrows * 1.7), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        if idx < len(images_01):
            ax.imshow(np.clip(images_01[idx], 0.0, 1.0))
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_sample_diversity(images_01: np.ndarray) -> dict[str, float]:
    """Quantify generated-sample diversity via mean pairwise L2 and pixel std."""
    flat = images_01.reshape(len(images_01), -1).astype(np.float32)
    # Pairwise Euclidean distance across flattened [0, 1] images
    diffs = flat[:, None, :] - flat[None, :, :]
    dists = np.sqrt(np.sum(diffs ** 2, axis=-1))
    upper = dists[np.triu_indices(len(images_01), k=1)]
    pixel_std = float(np.std(images_01, axis=0).mean())
    return {
        "num_samples": int(len(images_01)),
        "mean_pairwise_l2": round(float(upper.mean()), 4),
        "min_pairwise_l2": round(float(upper.min()), 4),
        "mean_pixel_std": round(pixel_std, 4),
        "channel_mean_r": round(float(images_01[..., 0].mean()), 4),
        "channel_mean_g": round(float(images_01[..., 1].mean()), 4),
        "channel_mean_b": round(float(images_01[..., 2].mean()), 4),
    }


# ---------------------------------------------------------------------------
# 2(b) Baseline FC-GAN -> Upgraded DCGAN
# ---------------------------------------------------------------------------
def build_fcgan(latent_dim: int = GAN_LATENT_DIM) -> tuple[keras.Model, keras.Model]:
    """Build baseline MLP generator and discriminator for 32x32x3 in [-1, 1]."""
    gen = keras.Sequential(
        [
            keras.layers.Input(shape=(latent_dim,)),
            keras.layers.Dense(256),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dense(512),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dense(1024),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dense(IMG_RES * IMG_RES * 3, activation="tanh"),
            keras.layers.Reshape((IMG_RES, IMG_RES, 3)),
        ],
        name="fcgan_generator",
    )

    disc = keras.Sequential(
        [
            keras.layers.Input(shape=(IMG_RES, IMG_RES, 3)),
            keras.layers.Flatten(),
            keras.layers.Dense(512),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(256),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(1),
        ],
        name="fcgan_discriminator",
    )
    return gen, disc


def build_dcgan(latent_dim: int = GAN_LATENT_DIM) -> tuple[keras.Model, keras.Model]:
    """Build upgraded DCGAN generator and discriminator for 32x32x3 in [-1, 1]."""
    gen = keras.Sequential(
        [
            keras.layers.Input(shape=(latent_dim,)),
            keras.layers.Dense(4 * 4 * 256, use_bias=False),
            keras.layers.Reshape((4, 4, 256)),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Conv2DTranspose(
                128, kernel_size=4, strides=2, padding="same", use_bias=False
            ),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Conv2DTranspose(
                64, kernel_size=4, strides=2, padding="same", use_bias=False
            ),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Conv2DTranspose(
                3,
                kernel_size=4,
                strides=2,
                padding="same",
                use_bias=False,
                activation="tanh",
            ),
        ],
        name="dcgan_generator",
    )

    disc = keras.Sequential(
        [
            keras.layers.Input(shape=(IMG_RES, IMG_RES, 3)),
            keras.layers.Conv2D(64, kernel_size=4, strides=2, padding="same"),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dropout(0.3),
            keras.layers.Conv2D(
                128, kernel_size=4, strides=2, padding="same", use_bias=False
            ),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dropout(0.3),
            keras.layers.Conv2D(
                256, kernel_size=4, strides=2, padding="same", use_bias=False
            ),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(0.2),
            keras.layers.Dropout(0.3),
            keras.layers.Flatten(),
            keras.layers.Dense(1),
        ],
        name="dcgan_discriminator",
    )
    return gen, disc


def _train_gan(
    generator: keras.Model,
    discriminator: keras.Model,
    x_train_m11: np.ndarray,
    epochs: int,
    batch_size: int = 32,
    latent_dim: int = GAN_LATENT_DIM,
    fixed_noise: tf.Tensor | None = None,
    checkpoint_epochs: tuple[int, ...] = (),
    tb_log_dir: Path | None = None,
    label: str = "GAN",
) -> tuple[dict[str, list[float]], dict[int, np.ndarray]]:
    """Train a GAN with one-sided label smoothing (0.9) and optional TensorBoard logs."""
    bce = keras.losses.BinaryCrossentropy(from_logits=True)
    g_opt = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)
    d_opt = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)

    dataset = (
        tf.data.Dataset.from_tensor_slices(x_train_m11)
        .shuffle(len(x_train_m11), seed=SEED, reshuffle_each_iteration=True)
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )

    writer = tf.summary.create_file_writer(str(tb_log_dir)) if tb_log_dir else None
    history: dict[str, list[float]] = {"d_loss": [], "g_loss": []}
    snapshots: dict[int, np.ndarray] = {}

    @tf.function
    def _train_step(real_imgs: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        bs = tf.shape(real_imgs)[0]
        noise = tf.random.normal([bs, latent_dim])

        with tf.GradientTape() as d_tape:
            fake_imgs = generator(noise, training=True)
            real_logits = discriminator(real_imgs, training=True)
            fake_logits = discriminator(fake_imgs, training=True)
            # One-sided label smoothing on real labels (0.9)
            real_labels = tf.fill([bs, 1], 0.9)
            fake_labels = tf.zeros([bs, 1])
            d_loss = bce(real_labels, real_logits) + bce(fake_labels, fake_logits)

        d_grads = d_tape.gradient(d_loss, discriminator.trainable_variables)
        d_opt.apply_gradients(zip(d_grads, discriminator.trainable_variables))

        noise_g = tf.random.normal([bs, latent_dim])
        with tf.GradientTape() as g_tape:
            gen_imgs = generator(noise_g, training=True)
            gen_logits = discriminator(gen_imgs, training=True)
            g_loss = bce(tf.ones([bs, 1]), gen_logits)

        g_grads = g_tape.gradient(g_loss, generator.trainable_variables)
        g_opt.apply_gradients(zip(g_grads, generator.trainable_variables))
        return d_loss, g_loss

    for epoch in range(1, epochs + 1):
        d_losses: list[float] = []
        g_losses: list[float] = []
        for batch in dataset:
            dl, gl = _train_step(batch)
            d_losses.append(float(dl.numpy()))
            g_losses.append(float(gl.numpy()))

        d_mean = float(np.mean(d_losses))
        g_mean = float(np.mean(g_losses))
        history["d_loss"].append(d_mean)
        history["g_loss"].append(g_mean)

        if writer is not None:
            with writer.as_default():
                tf.summary.scalar("d_loss", d_mean, step=epoch)
                tf.summary.scalar("g_loss", g_mean, step=epoch)

        if fixed_noise is not None and epoch in checkpoint_epochs:
            imgs = generator(fixed_noise, training=False).numpy()
            snapshots[epoch] = np.clip((imgs + 1.0) * 0.5, 0.0, 1.0)

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(
                f"[{label}] Epoch {epoch:>3}/{epochs} | d_loss={d_mean:.4f} | g_loss={g_mean:.4f}"
            )

    if writer is not None:
        writer.flush()
        writer.close()

    return history, snapshots


def run_gan_experiments(x_train_m11: np.ndarray) -> tuple[keras.Model, dict]:
    """Train baseline FC-GAN (30 ep) and upgraded DCGAN (120 ep)."""
    fixed_noise = tf.random.normal([16, GAN_LATENT_DIM], seed=SEED)
    eval_noise = tf.random.normal([64, GAN_LATENT_DIM], seed=SEED + 1)

    print("\n" + "=" * 72)
    print(f"Stage 3 [2(b)] Baseline FC-GAN (30 epochs, latent_dim={GAN_LATENT_DIM})")
    print("=" * 72)
    fc_gen, fc_disc = build_fcgan(GAN_LATENT_DIM)
    fc_hist, _ = _train_gan(
        fc_gen,
        fc_disc,
        x_train_m11,
        epochs=30,
        batch_size=32,
        latent_dim=GAN_LATENT_DIM,
        label="FC-GAN",
    )
    fc_fixed_01 = np.clip((fc_gen(fixed_noise, training=False).numpy() + 1.0) * 0.5, 0.0, 1.0)
    _save_square_grid(
        fc_fixed_01,
        OUTPUTS_DIR / "stage3_fcgan_samples.png",
        "Baseline FC-GAN Samples (Epoch 30, latent_dim=64)",
    )
    fc_eval_01 = np.clip((fc_gen(eval_noise, training=False).numpy() + 1.0) * 0.5, 0.0, 1.0)
    fc_div = compute_sample_diversity(fc_eval_01)
    print(f"[OK] Saved FC-GAN grid -> {OUTPUTS_DIR / 'stage3_fcgan_samples.png'}")

    print("\n" + "=" * 72)
    print(f"Stage 3 [2(b)] Upgraded DCGAN (120 epochs, latent_dim={GAN_LATENT_DIM})")
    print("=" * 72)
    dc_gen, dc_disc = build_dcgan(GAN_LATENT_DIM)
    tb_dir = OUTPUTS_DIR / "tb_logs" / "dcgan"
    tb_dir.mkdir(parents=True, exist_ok=True)
    dc_hist, dc_snaps = _train_gan(
        dc_gen,
        dc_disc,
        x_train_m11,
        epochs=120,
        batch_size=32,
        latent_dim=GAN_LATENT_DIM,
        fixed_noise=fixed_noise,
        checkpoint_epochs=(1, 60, 120),
        tb_log_dir=tb_dir,
        label="DCGAN",
    )

    # Save 3-checkpoint progression figure (Epoch 1, 60, 120)
    fig = plt.figure(figsize=(14.5, 5.2), dpi=160)
    outer = fig.add_gridspec(1, 3, wspace=0.16)
    for panel_idx, ep in enumerate((1, 60, 120)):
        sub = outer[0, panel_idx].subgridspec(4, 4, wspace=0.05, hspace=0.05)
        imgs = dc_snaps[ep]
        for k in range(16):
            r, c = divmod(k, 4)
            ax = fig.add_subplot(sub[r, c])
            ax.imshow(imgs[k])
            ax.axis("off")
            if k == 1:
                ax.set_title(f"Epoch {ep}", fontsize=11, fontweight="bold", pad=6)

    fig.suptitle(
        f"DCGAN Fixed-Noise Training Progression (latent_dim={GAN_LATENT_DIM}, Label Smoothing=0.9)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    prog_path = OUTPUTS_DIR / "stage3_dcgan_progression.png"
    fig.savefig(prog_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved DCGAN progression -> {prog_path}")

    dc_gen.save(MODELS_DIR / "dcgan_generator.keras")
    dc_disc.save(MODELS_DIR / "dcgan_discriminator.keras")
    print(f"[OK] Saved DCGAN models -> {MODELS_DIR / 'dcgan_generator.keras'}")

    dc_eval_01 = np.clip((dc_gen(eval_noise, training=False).numpy() + 1.0) * 0.5, 0.0, 1.0)
    dc_div = compute_sample_diversity(dc_eval_01)

    print(
        f"[Diversity] FC-GAN L2={fc_div['mean_pairwise_l2']:.3f} (pix_std={fc_div['mean_pixel_std']:.4f}) | "
        f"DCGAN L2={dc_div['mean_pairwise_l2']:.3f} (pix_std={dc_div['mean_pixel_std']:.4f})"
    )

    gan_summary = {
        "fcgan": {
            "epochs": 30,
            "final_d_loss": round(fc_hist["d_loss"][-1], 4),
            "final_g_loss": round(fc_hist["g_loss"][-1], 4),
            "diversity": fc_div,
        },
        "dcgan": {
            "epochs": 120,
            "final_d_loss": round(dc_hist["d_loss"][-1], 4),
            "final_g_loss": round(dc_hist["g_loss"][-1], 4),
            "min_g_loss": round(float(min(dc_hist["g_loss"])), 4),
            "diversity": dc_div,
        },
    }
    return dc_gen, gan_summary


# ---------------------------------------------------------------------------
# 2(c) Convolutional Beta-VAE
# ---------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="geospatial_vae")
class Sampling(keras.layers.Layer):
    """Reparameterization trick layer: z = z_mean + exp(0.5 * z_log_var) * eps."""

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        z_mean, z_log_var = inputs
        eps = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * eps


@keras.saving.register_keras_serializable(package="geospatial_vae")
class BetaVAE(keras.Model):
    """Convolutional Beta-VAE with pixel-summed MSE reconstruction + beta * KL loss."""

    def __init__(
        self,
        encoder: keras.Model,
        decoder: keras.Model,
        beta: float = VAE_BETA,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = float(beta)
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self) -> list[keras.metrics.Metric]:
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
        ]

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        _, _, z = self.encoder(inputs, training=training)
        return self.decoder(z, training=training)

    def _compute_losses(
        self, data: tf.Tensor, training: bool
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        z_mean, z_log_var, z = self.encoder(data, training=training)
        recon = self.decoder(z, training=training)
        recon_clipped = tf.clip_by_value(recon, 1e-6, 1.0 - 1e-6)
        bce_elem = -(
            data * tf.math.log(recon_clipped)
            + (1.0 - data) * tf.math.log(1.0 - recon_clipped)
        )
        recon_loss = tf.reduce_mean(tf.reduce_sum(bce_elem, axis=(1, 2, 3)))
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1
            )
        )
        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss

    def train_step(self, data: tf.Tensor | tuple[tf.Tensor, ...]) -> dict[str, tf.Tensor]:
        x = data[0] if isinstance(data, tuple) else data
        with tf.GradientTape() as tape:
            total_loss, recon_loss, kl_loss = self._compute_losses(x, training=True)
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "total_loss": self.total_loss_tracker.result(),
            "recon_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data: tf.Tensor | tuple[tf.Tensor, ...]) -> dict[str, tf.Tensor]:
        x = data[0] if isinstance(data, tuple) else data
        total_loss, recon_loss, kl_loss = self._compute_losses(x, training=False)
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "total_loss": self.total_loss_tracker.result(),
            "recon_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "encoder": keras.saving.serialize_keras_object(self.encoder),
                "decoder": keras.saving.serialize_keras_object(self.decoder),
                "beta": self.beta,
            }
        )
        return config

    @classmethod
    def from_config(cls, config: dict) -> "BetaVAE":
        encoder = keras.saving.deserialize_keras_object(config.pop("encoder"))
        decoder = keras.saving.deserialize_keras_object(config.pop("decoder"))
        beta = config.pop("beta", VAE_BETA)
        return cls(encoder=encoder, decoder=decoder, beta=beta, **config)


def build_vae(latent_dim: int = VAE_LATENT_DIM) -> tuple[keras.Model, keras.Model, BetaVAE]:
    """Build convolutional encoder, decoder, and BetaVAE (beta=2.0)."""
    enc_in = keras.layers.Input(shape=(IMG_RES, IMG_RES, 3), name="vae_img_in")
    x = keras.layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(enc_in)
    x = keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = keras.layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    z_mean = keras.layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = keras.layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z")([z_mean, z_log_var])
    encoder = keras.Model(enc_in, [z_mean, z_log_var, z], name="vae_encoder")

    dec_in = keras.layers.Input(shape=(latent_dim,), name="vae_z_in")
    d = keras.layers.Dense(4 * 4 * 128, activation="relu")(dec_in)
    d = keras.layers.Reshape((4, 4, 128))(d)
    d = keras.layers.Conv2DTranspose(
        128, 3, strides=2, padding="same", activation="relu"
    )(d)
    d = keras.layers.Conv2DTranspose(
        64, 3, strides=2, padding="same", activation="relu"
    )(d)
    d = keras.layers.Conv2DTranspose(
        32, 3, strides=2, padding="same", activation="relu"
    )(d)
    dec_out = keras.layers.Conv2D(3, 3, padding="same", activation="sigmoid")(d)
    decoder = keras.Model(dec_in, dec_out, name="vae_decoder")

    vae = BetaVAE(encoder=encoder, decoder=decoder, beta=VAE_BETA, name="beta_vae")
    return encoder, decoder, vae


def run_vae_and_twist2(
    x_train_01: np.ndarray,
    x_test_01: np.ndarray,
    y_test: np.ndarray,
    dcgan_gen: keras.Model,
) -> dict:
    """Train Beta-VAE (80 epochs), generate 3-panel & comparison plots, and Twist 2 GIF."""
    print("\n" + "=" * 72)
    print(f"Stage 3 [2(c)] Convolutional Beta-VAE (epochs=80, beta={VAE_BETA}, latent={VAE_LATENT_DIM})")
    print("=" * 72)

    encoder, decoder, vae = build_vae(VAE_LATENT_DIM)
    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))

    tb_vae_dir = OUTPUTS_DIR / "tb_logs" / "vae"
    tb_vae_dir.mkdir(parents=True, exist_ok=True)
    tb_cb = keras.callbacks.TensorBoard(log_dir=str(tb_vae_dir), write_graph=False)

    history = vae.fit(
        x_train_01,
        epochs=80,
        batch_size=32,
        validation_data=(x_test_01,),
        callbacks=[tb_cb],
        verbose=0,
    )

    for ep in (0, 19, 39, 59, 79):
        print(
            f"[Beta-VAE] Epoch {ep + 1:>2}/80 | "
            f"total={history.history['total_loss'][ep]:.2f} | "
            f"recon={history.history['recon_loss'][ep]:.2f} | "
            f"kl={history.history['kl_loss'][ep]:.2f} | "
            f"val_total={history.history['val_total_loss'][ep]:.2f}"
        )

    _ = vae(x_train_01[:1], training=False)
    encoder.save(MODELS_DIR / "vae_encoder.keras")
    decoder.save(MODELS_DIR / "vae_decoder.keras")
    vae.save(MODELS_DIR / "vae_full.keras")
    print(f"[OK] Saved Beta-VAE models -> {MODELS_DIR}")

    # Encode all test images
    z_mean_test, _, _ = encoder.predict(x_test_01, batch_size=64, verbose=0)
    recon_test = decoder.predict(z_mean_test, batch_size=64, verbose=0)
    test_mse = float(np.mean((x_test_01 - recon_test) ** 2))

    # 8 real vs reconstructed test samples across classes
    sample_indices = [np.where(y_test == c)[0][0] for c in range(6)] + [
        np.where(y_test == 0)[0][1],
        np.where(y_test == 4)[0][1],
    ]
    real_8 = x_test_01[sample_indices]
    recon_8 = np.clip(recon_test[sample_indices], 0.0, 1.0)

    # 2D PCA projection of z_mean across test set
    pca = PCA(n_components=2, random_state=SEED)
    z_2d = pca.fit_transform(z_mean_test)
    pca_var = pca.explained_variance_ratio_.sum()

    # 8-step Forest -> Residential static interpolation
    forest_idx = int(np.where(y_test == SELECTED_CLASSES.index("Forest"))[0][0])
    res_idx = int(np.where(y_test == SELECTED_CLASSES.index("Residential"))[0][0])
    z_forest = z_mean_test[forest_idx]
    z_res = z_mean_test[res_idx]
    alphas_8 = np.linspace(0.0, 1.0, 8)
    z_interp_8 = np.array([(1.0 - a) * z_forest + a * z_res for a in alphas_8])
    imgs_interp_8 = np.clip(decoder.predict(z_interp_8, verbose=0), 0.0, 1.0)

    # 3-Panel VAE Analysis Figure
    sns.set_theme(style="whitegrid", context="notebook")
    fig = plt.figure(figsize=(14, 12.5), dpi=160)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.1, 1.45, 0.75], hspace=0.32)

    # Panel 1: 8 Real vs Reconstructed
    gs_top = outer[0].subgridspec(2, 8, wspace=0.06, hspace=0.12)
    for col in range(8):
        ax_r = fig.add_subplot(gs_top[0, col])
        ax_r.imshow(real_8[col])
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        ax_r.set_title(SELECTED_CLASSES[y_test[sample_indices[col]]][:6], fontsize=8.5)
        if col == 0:
            ax_r.set_ylabel("Real", fontsize=9.5, fontweight="bold")

        ax_p = fig.add_subplot(gs_top[1, col])
        ax_p.imshow(recon_8[col])
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        if col == 0:
            ax_p.set_ylabel("Recon", fontsize=9.5, fontweight="bold")

    # Panel 2: 2D PCA of z_mean
    ax_pca = fig.add_subplot(outer[1])
    palette = sns.color_palette("tab10", len(SELECTED_CLASSES))
    for cls_idx, cls_name in enumerate(SELECTED_CLASSES):
        mask = y_test == cls_idx
        ax_pca.scatter(
            z_2d[mask, 0],
            z_2d[mask, 1],
            s=36,
            alpha=0.82,
            color=palette[cls_idx],
            label=cls_name,
            edgecolors="white",
            linewidths=0.4,
        )
    ax_pca.set_title(
        f"Test-Set Latent Space PCA (beta={VAE_BETA}, Explained Var={pca_var * 100:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_pca.set_xlabel("PC1")
    ax_pca.set_ylabel("PC2")
    ax_pca.legend(ncol=3, loc="best", frameon=True, fontsize=8.5)

    # Panel 3: 8-step Forest -> Residential linear interpolation
    gs_bot = outer[2].subgridspec(1, 8, wspace=0.06)
    for col in range(8):
        ax_i = fig.add_subplot(gs_bot[0, col])
        ax_i.imshow(imgs_interp_8[col])
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        ax_i.set_xlabel(f"a={alphas_8[col]:.2f}", fontsize=8.5)
        if col == 0:
            ax_i.set_title("Forest", fontsize=9, fontweight="bold")
        elif col == 7:
            ax_i.set_title("Residential", fontsize=9, fontweight="bold")

    fig.suptitle(
        f"Stage 3 Convolutional Beta-VAE Analysis (MSE={test_mse:.4f}, beta={VAE_BETA})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    vae_fig_path = OUTPUTS_DIR / "stage3_vae_analysis.png"
    fig.savefig(vae_fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved 3-panel VAE analysis -> {vae_fig_path}")

    # Side-by-side DCGAN vs Beta-VAE random prior samples (4x4 each)
    dc_z16 = tf.random.normal([16, GAN_LATENT_DIM], seed=SEED + 7)
    vae_z16 = tf.random.normal([16, VAE_LATENT_DIM], seed=SEED + 7)
    dc_imgs = np.clip((dcgan_gen(dc_z16, training=False).numpy() + 1.0) * 0.5, 0.0, 1.0)
    vae_imgs = np.clip(decoder(vae_z16, training=False).numpy(), 0.0, 1.0)

    vae_eval_z = tf.random.normal([64, VAE_LATENT_DIM], seed=SEED + 9)
    vae_eval_01 = np.clip(decoder(vae_eval_z, training=False).numpy(), 0.0, 1.0)
    vae_div = compute_sample_diversity(vae_eval_01)

    fig_cmp = plt.figure(figsize=(11.5, 5.4), dpi=160)
    outer_cmp = fig_cmp.add_gridspec(1, 2, wspace=0.14)
    for idx, (title_txt, imgs) in enumerate(
        (
            (
                f"DCGAN Random Samples (L2={compute_sample_diversity(dc_imgs)['mean_pairwise_l2']:.2f})",
                dc_imgs,
            ),
            (
                f"Beta-VAE Prior N(0,I) Samples (L2={compute_sample_diversity(vae_imgs)['mean_pairwise_l2']:.2f})",
                vae_imgs,
            ),
        )
    ):
        sub = outer_cmp[0, idx].subgridspec(4, 4, wspace=0.05, hspace=0.05)
        for k in range(16):
            r, c = divmod(k, 4)
            ax = fig_cmp.add_subplot(sub[r, c])
            ax.imshow(imgs[k])
            ax.axis("off")
            if k == 1:
                ax.set_title(title_txt, fontsize=10.5, fontweight="bold", pad=6)
    cmp_path = OUTPUTS_DIR / "stage3_dcgan_vs_vae.png"
    fig_cmp.savefig(cmp_path, bbox_inches="tight")
    plt.close(fig_cmp)
    print(f"[OK] Saved DCGAN vs Beta-VAE grid -> {cmp_path}")

    # -----------------------------------------------------------------------
    # Personal Twist #2: Smooth 24-frame VAE Latent Walk GIF (Forest -> Residential)
    # -----------------------------------------------------------------------
    forest_mask = y_test == SELECTED_CLASSES.index("Forest")
    res_mask = y_test == SELECTED_CLASSES.index("Residential")
    forest_centroid = z_mean_test[forest_mask].mean(axis=0)
    res_centroid = z_mean_test[res_mask].mean(axis=0)

    # Select medoid (representative test tile closest to each class centroid)
    forest_candidates = np.where(forest_mask)[0]
    res_candidates = np.where(res_mask)[0]
    forest_medoid_idx = forest_candidates[
        int(np.argmin(np.linalg.norm(z_mean_test[forest_candidates] - forest_centroid, axis=1)))
    ]
    res_medoid_idx = res_candidates[
        int(np.argmin(np.linalg.norm(z_mean_test[res_candidates] - res_centroid, axis=1)))
    ]
    z_walk_start = z_mean_test[forest_medoid_idx]
    z_walk_end = z_mean_test[res_medoid_idx]

    n_frames = 24
    # Smooth cosine-eased interpolation alpha in [0, 1]
    t_vals = np.linspace(0.0, 1.0, n_frames)
    alphas_24 = 0.5 * (1.0 - np.cos(np.pi * t_vals))
    z_walk = np.array([(1.0 - a) * z_walk_start + a * z_walk_end for a in alphas_24])
    walk_imgs = np.clip(decoder.predict(z_walk, verbose=0), 0.0, 1.0)

    gif_frames: list[Image.Image] = []
    for step_idx in range(n_frames):
        arr_u8 = (walk_imgs[step_idx] * 255.0).astype(np.uint8)
        tile = Image.fromarray(arr_u8).resize((256, 256), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (256, 292), color=(20, 24, 30))
        canvas.paste(tile, (0, 36))
        draw = ImageDraw.Draw(canvas)
        label_txt = (
            f"Forest -> Residential | Step {step_idx + 1:02d}/{n_frames} "
            f"(a={alphas_24[step_idx]:.2f})"
        )
        draw.text((10, 11), label_txt, fill=(235, 242, 250))
        gif_frames.append(canvas)

    gif_path = OUTPUTS_DIR / "twist2_vae_latent_walk.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=140,
        loop=0,
    )
    print(f"[OK] Saved Twist #2 24-frame latent walk GIF -> {gif_path}")

    # Static 16-frame contact sheet sampled evenly across the 24 steps
    sheet_indices = np.linspace(0, n_frames - 1, 16, dtype=int)
    fig_sheet, axes_sheet = plt.subplots(
        2, 8, figsize=(14.5, 4.6), dpi=160, gridspec_kw={"hspace": 0.42, "wspace": 0.12}
    )
    for idx, ax in enumerate(axes_sheet.ravel()):
        f_idx = int(sheet_indices[idx])
        ax.imshow(walk_imgs[f_idx])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Step {f_idx + 1}/{n_frames}\n(a={alphas_24[f_idx]:.2f})", fontsize=8.5, pad=4)
    fig_sheet.suptitle(
        "Twist #2: Beta-VAE Latent Walk Contact Sheet (Forest Medoid -> Residential Medoid)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    sheet_path = OUTPUTS_DIR / "twist2_latent_walk_grid.png"
    fig_sheet.savefig(sheet_path, bbox_inches="tight")
    plt.close(fig_sheet)
    print(f"[OK] Saved Twist #2 16-frame contact sheet -> {sheet_path}")

    return {
        "epochs": 80,
        "beta": VAE_BETA,
        "latent_dim": VAE_LATENT_DIM,
        "final_total_loss": round(float(history.history["total_loss"][-1]), 4),
        "final_recon_loss": round(float(history.history["recon_loss"][-1]), 4),
        "final_kl_loss": round(float(history.history["kl_loss"][-1]), 4),
        "final_val_total_loss": round(float(history.history["val_total_loss"][-1]), 4),
        "test_pixel_mse": round(test_mse, 6),
        "pca_2d_explained_variance": round(float(pca_var), 4),
        "prior_diversity": vae_div,
        "twist2_gif_frames": n_frames,
    }


def main(vae_only: bool = False) -> None:
    _set_tf_seeds(SEED)
    print(
        f"[INFO] Running Stage 3 (TF {tf.__version__}, Keras {keras.__version__}) | "
        f"SEED={SEED}, IMG_RES={IMG_RES}, N_TRAIN={N_TRAIN_IMAGES}, "
        f"GAN_LATENT_DIM={GAN_LATENT_DIM}, VAE_BETA={VAE_BETA}"
    )

    splits = prepare_eurosat_splits()
    x_train_01 = splits["x_train_01"]
    x_test_01 = splits["x_test_01"]
    x_train_m11 = splits["x_train_m11"]
    y_train = splits["y_train"]
    y_test = splits["y_test"]

    summary_path = OUTPUTS_DIR / "stage3_summary.json"
    if vae_only and summary_path.exists() and (MODELS_DIR / "dcgan_generator.keras").exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        class_summary = prev["class_distribution"]
        gan_summary = prev["gan_experiments"]
        dcgan_gen = keras.models.load_model(MODELS_DIR / "dcgan_generator.keras")
    else:
        class_summary = plot_data_overview(x_train_01, y_train, y_test)
        dcgan_gen, gan_summary = run_gan_experiments(x_train_m11)

    vae_summary = run_vae_and_twist2(x_train_01, x_test_01, y_test, dcgan_gen)

    stage3_summary = {
        "student_name": STUDENT_NAME,
        "register_no": REGISTER_NO,
        "seed": SEED,
        "img_res": IMG_RES,
        "n_train_images": int(len(x_train_01)),
        "n_test_images": int(len(x_test_01)),
        "class_distribution": class_summary,
        "gan_experiments": gan_summary,
        "beta_vae": vae_summary,
    }
    summary_path.write_text(json.dumps(stage3_summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved Stage 3 summary -> {summary_path}")


if __name__ == "__main__":
    main(vae_only="--vae-only" in sys.argv)
