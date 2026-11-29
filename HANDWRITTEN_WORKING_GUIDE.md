# Handwritten Working Guide (`HANDWRITTEN_WORKING_GUIDE.md`)

- **Student:** Fredrik Roshan B | **Register No:** `2548312` | **Domain:** Geospatial
- Choose **either Option A or Option B** below to copy neatly by hand onto paper, scan, and attach to your project PDF report. All arithmetic is exact and pre-verified.

---

## Option A — $3\times 3$ Scaled Dot-Product Self-Attention on Geospatial Tokens

We compute self-attention over $N = 3$ domain tokens from our corpus (`["satellite", "forest", "canopy"]`) with key/value dimension $d_k = d_v = 4$, so the scaling factor is:
$$\sqrt{d_k} = \sqrt{4} = 2$$

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

### Step 1: Define $Q, K, V \in \mathbb{R}^{3 \times 4}$
Let the projected query, key, and value matrices for rows `t1="satellite"`, `t2="forest"`, `t3="canopy"` be:

$$Q = \begin{bmatrix} 2 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 2 & 0 & 0 \end{bmatrix}, \quad
K = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 2 \\ 0 & 2 & 1 & 0 \end{bmatrix}, \quad
V = \begin{bmatrix} 1.0 & 0.0 & 0.5 & 0.0 \\ 0.0 & 1.0 & 0.0 & 0.5 \\ 0.5 & 1.0 & 0.5 & 0.0 \end{bmatrix}$$

### Step 2: Raw Attention Scores $S = QK^T$
Compute each dot product $S_{ij} = q_i \cdot k_j$:
- **Row 1 (`satellite`):**
  - $S_{11} = 2(1) + 0(0) + 1(1) + 0(0) = 3$
  - $S_{12} = 2(0) + 0(1) + 1(0) + 0(2) = 0$
  - $S_{13} = 2(0) + 0(2) + 1(1) + 0(0) = 1$
- **Row 2 (`forest`):**
  - $S_{21} = 0(1) + 2(0) + 0(1) + 1(0) = 0$
  - $S_{22} = 0(0) + 2(1) + 0(0) + 1(2) = 4$
  - $S_{23} = 0(0) + 2(2) + 0(1) + 1(0) = 4$
- **Row 3 (`canopy`):**
  - $S_{31} = 1(1) + 2(0) + 0(1) + 0(0) = 1$
  - $S_{32} = 1(0) + 2(1) + 0(0) + 0(2) = 2$
  - $S_{33} = 1(0) + 2(2) + 0(1) + 0(0) = 4$

$$S = QK^T = \begin{bmatrix} 3 & 0 & 1 \\ 0 & 4 & 4 \\ 1 & 2 & 4 \end{bmatrix}$$

### Step 3: Scale by $\frac{1}{\sqrt{d_k}} = \frac{1}{2}$

$$\tilde{S} = \frac{QK^T}{2} = \begin{bmatrix} 1.5 & 0.0 & 0.5 \\ 0.0 & 2.0 & 2.0 \\ 0.5 & 1.0 & 2.0 \end{bmatrix}$$

### Step 4: Row-Wise Softmax Attention Weights $A = \text{softmax}(\tilde{S})$
Using $e^0 = 1.0000$, $e^{0.5} \approx 1.6487$, $e^{1.0} \approx 2.7183$, $e^{1.5} \approx 4.4817$, $e^{2.0} \approx 7.3891$:

1. **Row 1 (`satellite`):** $[e^{1.5}, e^0, e^{0.5}] = [4.4817, 1.0000, 1.6487]$, sum $= 7.1304$
   $$a_1 = \left[\frac{4.4817}{7.1304},\; \frac{1.0000}{7.1304},\; \frac{1.6487}{7.1304}\right] = [0.6285,\; 0.1402,\; 0.2312]$$
2. **Row 2 (`forest`):** $[e^0, e^{2.0}, e^{2.0}] = [1.0000, 7.3891, 7.3891]$, sum $= 15.7782$
   $$a_2 = \left[\frac{1.0000}{15.7782},\; \frac{7.3891}{15.7782},\; \frac{7.3891}{15.7782}\right] = [0.0634,\; 0.4683,\; 0.4683]$$
   *(Notice `forest` attends almost equally to `forest` and `canopy` — `0.4683` each!)*
3. **Row 3 (`canopy`):** $[e^{0.5}, e^{1.0}, e^{2.0}] = [1.6487, 2.7183, 7.3891]$, sum $= 11.7561$
   $$a_3 = \left[\frac{1.6487}{11.7561},\; \frac{2.7183}{11.7561},\; \frac{7.3891}{11.7561}\right] = [0.1402,\; 0.2312,\; 0.6285]$$

### Step 5: Weighted Context Output $Z = AV$
- **Row 1 (`satellite`):**
  $$z_1 = 0.6285[1, 0, 0.5, 0] + 0.1402[0, 1, 0, 0.5] + 0.2312[0.5, 1, 0.5, 0] = [0.7441,\; 0.3714,\; 0.4299,\; 0.0701]$$
- **Row 2 (`forest`):**
  $$z_2 = 0.0634[1, 0, 0.5, 0] + 0.4683[0, 1, 0, 0.5] + 0.4683[0.5, 1, 0.5, 0] = [0.2976,\; 0.9366,\; 0.2659,\; 0.2342]$$
- **Row 3 (`canopy`):**
  $$z_3 = 0.1402[1, 0, 0.5, 0] + 0.2312[0, 1, 0, 0.5] + 0.6285[0.5, 1, 0.5, 0] = [0.4545,\; 0.8597,\; 0.3844,\; 0.1156]$$

---

## Option B — $\beta$-VAE Reparameterization Trick & KL Divergence ($\beta = 2.0$)

In Stage 3 (`src/stage3_gan_vae.py`), our convolutional $\beta$-VAE uses `VAE_BETA = 2.0` (`SEED = 8312`). Consider a 2-dimensional latent slice ($d = 2$) for an encoded EuroSAT `Forest` tile:

### Step 1: Encoder Outputs ($\mu, \log\sigma^2$) and Standard Deviation $\sigma$
Let the encoder output:
$$\mu = \begin{bmatrix} 1.20 \\ -0.80 \end{bmatrix}, \qquad \log\sigma^2 = \begin{bmatrix} 0.0000 \\ -1.3863 \end{bmatrix}$$

Compute the latent standard deviation $\sigma_j = \exp\!\left(\tfrac{1}{2}\log\sigma_j^2\right)$ and variance $\sigma_j^2 = \exp(\log\sigma_j^2)$:
- Dimension 1: $\sigma_1 = \exp(0) = 1.0000$, $\quad \sigma_1^2 = 1.0000$
- Dimension 2: $\sigma_2 = \exp(-0.69315) = 0.5000$, $\quad \sigma_2^2 = \exp(-1.3863) = 0.2500$

### Step 2: Reparameterization Trick ($z = \mu + \sigma \odot \epsilon$)
Sample standard normal noise $\epsilon \sim \mathcal{N}(0, I_2)$, e.g., $\epsilon = [0.50,\; -1.00]^T$:
$$z_1 = \mu_1 + \sigma_1 \epsilon_1 = 1.20 + (1.0000)(0.50) = 1.7000$$
$$z_2 = \mu_2 + \sigma_2 \epsilon_2 = -0.80 + (0.5000)(-1.00) = -1.3000$$
$$\implies z = \begin{bmatrix} 1.70 \\ -1.30 \end{bmatrix}$$
*(Because sampling is isolated in $\epsilon$, gradients $\frac{\partial z}{\partial \mu} = 1$ and $\frac{\partial z}{\partial \sigma} = \epsilon$ flow cleanly back into the encoder during backpropagation!)*

### Step 3: Exact Analytical KL Divergence $D_{\text{KL}}(q(z|x)\,\|\,\mathcal{N}(0, I))$
Using the closed-form Gaussian KL formula implemented in `BetaVAE._compute_losses`:
$$D_{\text{KL}} = -\frac{1}{2} \sum_{j=1}^{d} \left( 1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2 \right)$$

Evaluate each latent dimension:
- **Dimension 1:**
  $$1 + \log\sigma_1^2 - \mu_1^2 - \sigma_1^2 = 1 + 0.0000 - (1.20)^2 - 1.0000 = 1 - 1.44 - 1.00 = -1.4400$$
- **Dimension 2:**
  $$1 + \log\sigma_2^2 - \mu_2^2 - \sigma_2^2 = 1 + (-1.3863) - (-0.80)^2 - 0.2500 = 1 - 1.3863 - 0.6400 - 0.2500 = -1.2763$$

Sum and multiply by $-\frac{1}{2}$:
$$D_{\text{KL}} = -\frac{1}{2}(-1.4400 - 1.2763) = -\frac{1}{2}(-2.7163) = 1.35815\text{ nats}$$

### Step 4: Weighted $\beta$-VAE Total Loss ($\beta = 2.0$)
With our locked parameter $\beta = 2.0$ and suppose pixel-summed BCE reconstruction loss on this $32\times 32\times 3$ tile is $\mathcal{L}_{\text{recon}} = 1936.10$:
$$\mathcal{L}_{\beta\text{-VAE}} = \mathcal{L}_{\text{recon}} + \beta \cdot D_{\text{KL}} = 1936.10 + 2.0 \times 1.35815 = 1936.10 + 2.7163 = \mathbf{1938.8163}$$
*(Across all 32 latent dimensions at Epoch 80 in Stage 3, average KL converged to `4.13` nats, giving $\mathcal{L}_{\text{total}} = 1936.10 + 2.0(4.13) = 1944.36$.)*
