"""Stage 2: Custom GPT-2 decoding study, domain fine-tuning, and BERT embedding analysis."""

from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.config import (
    DATA_DIR,
    LR,
    MODELS_DIR,
    OUTPUTS_DIR,
    REGISTER_NO,
    SEED,
    SELECTED_CLASSES,
    STUDENT_NAME,
    TOP_K,
    set_global_seed,
)

GEOSPATIAL_PROMPTS: list[str] = [
    "Satellite imagery of agricultural cropland shows",
    "Dense coniferous forest canopies exhibit",
    "Multi-lane asphalt highways intersect",
    "Industrial warehouse complexes are characterized by",
    "Suburban residential neighborhoods display",
]

EXTRA_RIVER_PROMPT = "Meandering river channels wind across"

CLASS_CONDITIONING_SEEDS: list[tuple[str, str]] = [
    (
        "AnnualCrop",
        "Overhead Sentinel-2 satellite view of AnnualCrop agricultural fields showing",
    ),
    (
        "Forest",
        "Nadir satellite imagery of dense Forest canopy and woodland cover revealing",
    ),
    (
        "Highway",
        "Top-down remote sensing image of a multi-lane Highway corridor intersecting",
    ),
    (
        "Industrial",
        "Aerial satellite tile of an Industrial warehouse and factory park featuring",
    ),
    (
        "River",
        "High-resolution Earth observation view of a winding River channel flowing through",
    ),
]

OOD_FILTER_KEYWORDS = (
    "satellite",
    "geospatial",
    "topography",
    "forest",
    "river",
    "estuary",
    "highway",
    "cropland",
    "arable",
    "chlorophyll",
    "remote sensing",
    "cartography",
    "landsat",
    "sentinel",
    "residential",
    "industrial",
)


def sample_top_k_temp(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 35,
    temperature: float = 1.0,
    top_k: int = TOP_K,
    top_p: float | None = None,
    seed: int = SEED,
) -> str:
    """Custom PyTorch autoregressive sampler with temperature, top-k, and optional top-p.

    Extracts ``outputs.logits[:, -1, :]``, scales by ``temperature``, masks logits outside
    the top-k (and optionally outside nucleus top-p) to ``-inf``, applies softmax, and
    samples via ``torch.multinomial``.
    """
    device = next(model.parameters()).device
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)

    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    generated_ids = encoded["input_ids"]

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated_ids)
            next_logits = outputs.logits[:, -1, :].float()

            if temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / temperature

                if top_k is not None and top_k > 0:
                    k = min(top_k, scaled_logits.size(-1))
                    top_vals, _ = torch.topk(scaled_logits, k, dim=-1)
                    cutoff = top_vals[:, [-1]]
                    scaled_logits = scaled_logits.masked_fill(
                        scaled_logits < cutoff, float("-inf")
                    )

                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        scaled_logits, descending=True, dim=-1
                    )
                    sorted_probs = torch.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_remove = cumulative_probs > top_p
                    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                    sorted_remove[..., 0] = False
                    remove_mask = sorted_remove.scatter(
                        1, sorted_indices, sorted_remove
                    )
                    scaled_logits = scaled_logits.masked_fill(
                        remove_mask, float("-inf")
                    )

                probs = torch.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(
                    probs, num_samples=1, generator=generator
                )

            generated_ids = torch.cat([generated_ids, next_token], dim=-1)
            if (
                tokenizer.eos_token_id is not None
                and next_token.item() == tokenizer.eos_token_id
            ):
                break

    return tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())


def compute_diversity_metrics(texts: list[str]) -> dict[str, float | int]:
    """Compute corpus-level Distinct-2 and 3-gram Repetition Rate across generated texts."""
    all_bigrams: list[tuple[str, str]] = []
    all_trigrams: list[tuple[str, str, str]] = []
    total_words = 0

    for text in texts:
        words = _tokenize_words(text)
        total_words += len(words)
        if len(words) >= 2:
            all_bigrams.extend(zip(words[:-1], words[1:]))
        if len(words) >= 3:
            all_trigrams.extend(zip(words[:-2], words[1:-1], words[2:]))

    distinct_2 = len(set(all_bigrams)) / len(all_bigrams) if all_bigrams else 0.0
    rep_rate = (
        1.0 - (len(set(all_trigrams)) / len(all_trigrams)) if all_trigrams else 0.0
    )
    return {
        "num_generations": len(texts),
        "total_words": total_words,
        "total_bigrams": len(all_bigrams),
        "unique_bigrams": len(set(all_bigrams)),
        "distinct_2": round(distinct_2, 4),
        "total_trigrams": len(all_trigrams),
        "unique_trigrams": len(set(all_trigrams)),
        "repetition_rate": round(rep_rate, 4),
    }


def _hf_generate(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 35,
    do_sample: bool = False,
    top_k: int = 0,
    top_p: float = 1.0,
    temperature: float = 1.0,
    seed: int = SEED,
) -> str:
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update({"top_k": top_k, "top_p": top_p, "temperature": temperature})

    with torch.no_grad():
        out_ids = model.generate(**encoded, **gen_kwargs)
    return tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()


def run_decoding_study(
    base_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
) -> dict:
    """1(b): Evaluate 5 decoding strategies across 5 geospatial prompts (25 outputs)."""
    strategies = [
        ("greedy", {"mode": "hf_greedy"}),
        ("custom_T0.5_k10", {"mode": "custom", "temperature": 0.5, "top_k": TOP_K}),
        ("custom_T1.0_k10", {"mode": "custom", "temperature": 1.0, "top_k": TOP_K}),
        ("custom_T1.5_k10", {"mode": "custom", "temperature": 1.5, "top_k": TOP_K}),
        ("hf_nucleus_p0.9", {"mode": "hf_nucleus", "top_p": 0.9}),
    ]

    study_results: dict = {
        "seed": SEED,
        "top_k": TOP_K,
        "max_new_tokens": 35,
        "prompts": GEOSPATIAL_PROMPTS,
        "strategies": {},
    }

    print("\n" + "=" * 86)
    print("Stage 2 [1(b)] Custom Decoding Study on Pretrained GPT-2")
    print("=" * 86)
    print(
        f"{'Strategy':<20} {'Distinct-2':>12} {'Repetition Rate':>17} {'Total Words':>14}"
    )
    print("-" * 86)

    for strat_name, cfg in strategies:
        generations: list[dict] = []
        completions_only: list[str] = []

        for idx, prompt in enumerate(GEOSPATIAL_PROMPTS):
            run_seed = SEED + idx * 17
            if cfg["mode"] == "hf_greedy":
                full_text = _hf_generate(
                    base_model, tokenizer, prompt, do_sample=False, seed=run_seed
                )
            elif cfg["mode"] == "hf_nucleus":
                full_text = _hf_generate(
                    base_model,
                    tokenizer,
                    prompt,
                    do_sample=True,
                    top_k=0,
                    top_p=cfg["top_p"],
                    temperature=1.0,
                    seed=run_seed,
                )
            else:
                full_text = sample_top_k_temp(
                    base_model,
                    tokenizer,
                    prompt,
                    max_new_tokens=35,
                    temperature=cfg["temperature"],
                    top_k=cfg["top_k"],
                    seed=run_seed,
                )

            completion = full_text[len(prompt) :].strip() if full_text.startswith(prompt) else full_text
            completions_only.append(completion)
            generations.append(
                {
                    "prompt": prompt,
                    "full_text": full_text,
                    "completion": completion,
                }
            )

        metrics = compute_diversity_metrics(completions_only)
        study_results["strategies"][strat_name] = {
            "config": cfg,
            "metrics": metrics,
            "generations": generations,
        }
        print(
            f"{strat_name:<20} {metrics['distinct_2']:>12.4f} "
            f"{metrics['repetition_rate']:>17.4f} {metrics['total_words']:>14}"
        )

    print("-" * 86)
    out_path = OUTPUTS_DIR / "stage2_decoding_study.json"
    out_path.write_text(json.dumps(study_results, indent=2), encoding="utf-8")
    print(f"[OK] Saved decoding study -> {out_path}")
    return study_results


def _build_lm_dataset(
    lines: list[str], tokenizer: AutoTokenizer, max_length: int = 128
) -> Dataset:
    raw_ds = Dataset.from_dict({"text": lines})

    def _tokenize(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return raw_ds.map(_tokenize, batched=True, remove_columns=["text"])


def _clean_generated_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    # Trim cleanly at the last sentence-ending punctuation if present after min length
    match = re.match(r"^(.{30,}?[.!?])(?:\s|$)", text)
    if match:
        return match.group(1).strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


def run_gpt2_finetuning(
    base_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> tuple[AutoModelForCausalLM, dict]:
    """1(c): Fine-tune GPT-2 on geospatial corpus, compare PPL & generate prompts."""
    # Free GPU VRAM held by base_model during Trainer optimization (prevents 6GB WDDM spill)
    base_model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_lines = (DATA_DIR / "train.txt").read_text(encoding="utf-8").splitlines()
    val_lines = (DATA_DIR / "val.txt").read_text(encoding="utf-8").splitlines()

    train_ds = _build_lm_dataset(train_lines, tokenizer, max_length=128)
    val_ds = _build_lm_dataset(val_lines, tokenizer, max_length=128)

    ft_model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    ft_model.config.use_cache = False
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=str(MODELS_DIR / "gpt2_geospatial_runs"),
        learning_rate=LR,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=4,
        eval_strategy="epoch",
        save_strategy="no",
        fp16=(device.type == "cuda"),
        gradient_checkpointing=True,
        dataloader_pin_memory=False,
        seed=SEED,
        data_seed=SEED,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=ft_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    pre_eval = trainer.evaluate()
    ppl_before = math.exp(pre_eval["eval_loss"])

    print("\n" + "=" * 86)
    print(f"Stage 2 [1(c)] GPT-2 Fine-Tuning (LR={LR}, Epochs=2, SEED={SEED})")
    print("=" * 86)
    print(
        f"Validation BEFORE Fine-Tuning | Loss: {pre_eval['eval_loss']:.4f} | "
        f"Perplexity: {ppl_before:.2f}"
    )

    trainer.train()

    post_eval = trainer.evaluate()
    ppl_after = math.exp(post_eval["eval_loss"])
    print(
        f"Validation AFTER  Fine-Tuning | Loss: {post_eval['eval_loss']:.4f} | "
        f"Perplexity: {ppl_after:.2f} "
        f"(Delta: {ppl_after - ppl_before:+.2f})"
    )

    save_dir = MODELS_DIR / "gpt2_geospatial"
    save_dir.mkdir(parents=True, exist_ok=True)
    ft_model.config.use_cache = True
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"[OK] Saved fine-tuned GPT-2 model & tokenizer -> {save_dir}")

    # Release optimizer states before moving base_model back for side-by-side inference
    del trainer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    base_model.to(device).eval()

    ft_model.eval()
    print("\n--- Base vs. Fine-Tuned GPT-2 Side-by-Side Completions (T=0.85, top_k=10) ---")
    comparisons: list[dict] = []
    for idx, prompt in enumerate(GEOSPATIAL_PROMPTS):
        base_out = sample_top_k_temp(
            base_model,
            tokenizer,
            prompt,
            max_new_tokens=35,
            temperature=0.85,
            top_k=TOP_K,
            seed=SEED + idx,
        )
        ft_out = sample_top_k_temp(
            ft_model,
            tokenizer,
            prompt,
            max_new_tokens=35,
            temperature=0.85,
            top_k=TOP_K,
            seed=SEED + idx,
        )
        comparisons.append(
            {"prompt": prompt, "base_gpt2": base_out, "finetuned_gpt2": ft_out}
        )
        print(f"\n[Prompt {idx + 1}] {prompt}")
        print(f"  Base GPT-2      : {base_out}")
        print(f"  Fine-Tuned GPT-2: {ft_out}")

    # Generate 5 detailed satellite-image prompts across EuroSAT classes for Stage 2(d) & Gradio
    image_prompts: list[dict] = []
    for idx, (cls_name, cond_seed) in enumerate(CLASS_CONDITIONING_SEEDS):
        raw_gen = sample_top_k_temp(
            ft_model,
            tokenizer,
            cond_seed,
            max_new_tokens=40,
            temperature=0.85,
            top_k=TOP_K,
            seed=SEED + 100 + idx,
        )
        cleaned_prompt = _clean_generated_sentence(raw_gen)
        image_prompts.append(
            {
                "id": idx + 1,
                "eurosat_class": cls_name,
                "seed_prefix": cond_seed,
                "generated_prompt": cleaned_prompt,
            }
        )

    prompts_payload = {
        "student_name": STUDENT_NAME,
        "register_no": REGISTER_NO,
        "seed": SEED,
        "top_k": TOP_K,
        "selected_classes": SELECTED_CLASSES,
        "image_prompts": image_prompts,
    }
    prompts_path = OUTPUTS_DIR / "stage2_image_prompts.json"
    prompts_path.write_text(json.dumps(prompts_payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved 5 satellite-image prompts -> {prompts_path}")
    for item in image_prompts:
        print(f"  [{item['eurosat_class']}] {item['generated_prompt']}")

    ft_summary = {
        "eval_loss_before": round(float(pre_eval["eval_loss"]), 4),
        "perplexity_before": round(float(ppl_before), 4),
        "eval_loss_after": round(float(post_eval["eval_loss"]), 4),
        "perplexity_after": round(float(ppl_after), 4),
        "side_by_side_comparisons": comparisons,
    }
    return ft_model, ft_summary


def mean_pool_embeddings(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    batch_size: int = 64,
    max_length: int = 128,
) -> np.ndarray:
    """Compute attention-mask mean-pooled BERT embeddings over last_hidden_state."""
    device = next(model.parameters()).device
    model.eval()
    all_vecs: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = (
                encoded["attention_mask"]
                .unsqueeze(-1)
                .expand(token_embeddings.size())
                .float()
            )
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
            sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask
            pooled = F.normalize(pooled, p=2, dim=1)
            all_vecs.append(pooled.cpu().numpy())

    return np.vstack(all_vecs)


def _load_ood_sentences(target_count: int = 300, seed: int = SEED) -> list[str]:
    """Load non-geospatial out-of-domain sentences from AG News."""
    ag = load_dataset("fancyzhx/ag_news", split="train[:3000]")
    candidates: list[str] = []
    seen: set[str] = set()
    for row in ag:
        # Focus on Sports (1) and Sci/Tech or Business without geospatial terms
        text = re.sub(r"\s+", " ", row["text"]).strip()
        first_sent = text.split(". ")[0].strip()
        if not first_sent.endswith("."):
            first_sent += "."
        words = first_sent.split()
        if len(words) < 8 or len(words) > 45:
            continue
        lower = first_sent.lower()
        if any(kw in lower for kw in OOD_FILTER_KEYWORDS):
            continue
        if lower not in seen:
            seen.add(lower)
            candidates.append(first_sent)

    rng = random.Random(seed)
    rng.shuffle(candidates)
    if len(candidates) < target_count:
        raise RuntimeError(
            f"Only collected {len(candidates)} OOD sentences; needed {target_count}."
        )
    return candidates[:target_count]


def run_bert_analysis(
    base_model: AutoModelForCausalLM,
    ft_model: AutoModelForCausalLM,
    gpt2_tokenizer: AutoTokenizer,
    ft_summary: dict,
    device: torch.device,
) -> dict:
    """1(d): BERT mean-pooled heatmap (20x20), novelty check, and on-domain classifier."""
    test_lines = (DATA_DIR / "test.txt").read_text(encoding="utf-8").splitlines()
    train_lines = (DATA_DIR / "train.txt").read_text(encoding="utf-8").splitlines()

    rng = random.Random(SEED)
    real_7 = rng.sample(test_lines, 7)

    # 6 base GPT-2 generations (5 domain prompts + 1 river prompt)
    base_prompts_6 = GEOSPATIAL_PROMPTS + [EXTRA_RIVER_PROMPT]
    base_6 = [
        _clean_generated_sentence(
            sample_top_k_temp(
                base_model,
                gpt2_tokenizer,
                p,
                max_new_tokens=35,
                temperature=0.9,
                top_k=TOP_K,
                seed=SEED + 200 + i,
            )
        )
        for i, p in enumerate(base_prompts_6)
    ]

    # 7 fine-tuned GPT-2 generations (5 domain prompts + river + aerial cropland)
    ft_prompts_7 = GEOSPATIAL_PROMPTS + [
        EXTRA_RIVER_PROMPT,
        "Remote sensing spectral bands distinguish irrigated crops from",
    ]
    ft_7 = [
        _clean_generated_sentence(
            sample_top_k_temp(
                ft_model,
                gpt2_tokenizer,
                p,
                max_new_tokens=35,
                temperature=0.85,
                top_k=TOP_K,
                seed=SEED + 300 + i,
            )
        )
        for i, p in enumerate(ft_prompts_7)
    ]

    # Offload GPT-2 models before loading BERT on GPU
    base_model.to("cpu")
    ft_model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    bert_model = AutoModel.from_pretrained("bert-base-uncased").to(device).eval()

    all_20 = real_7 + base_6 + ft_7
    labels_20 = (
        [f"Real-{i+1}" for i in range(7)]
        + [f"Base-{i+1}" for i in range(6)]
        + [f"FT-{i+1}" for i in range(7)]
    )

    emb_20 = mean_pool_embeddings(bert_model, bert_tok, all_20, batch_size=20)
    sim_20 = cosine_similarity(emb_20)

    # Plot 20x20 heatmap
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=160)
    sns.heatmap(
        sim_20,
        xticklabels=labels_20,
        yticklabels=labels_20,
        cmap="YlGnBu",
        vmin=0.45,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        linewidths=0.4,
        ax=ax,
    )
    for boundary in (7, 13):
        ax.axhline(boundary, color="crimson", linewidth=1.8)
        ax.axvline(boundary, color="crimson", linewidth=1.8)
    ax.set_title(
        "BERT Mean-Pooled Cosine Similarity (7 Real Test | 6 Base GPT-2 | 7 Fine-Tuned GPT-2)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    heatmap_path = OUTPUTS_DIR / "stage2_bert_heatmap.png"
    fig.savefig(heatmap_path, bbox_inches="tight")
    plt.close(fig)

    real_base_sim = float(sim_20[:7, 7:13].mean())
    real_ft_sim = float(sim_20[:7, 13:].mean())
    real_real_offdiag = sim_20[:7, :7][np.triu_indices(7, k=1)]
    real_real_sim = float(real_real_offdiag.mean())

    print("\n" + "=" * 86)
    print("Stage 2 [1(d)] BERT Embedding Analysis & Novelty Check")
    print("=" * 86)
    print(f"[OK] Saved 20x20 cosine similarity heatmap -> {heatmap_path}")
    print(
        f"Mean Cosine Sim | Real<->Real: {real_real_sim:.4f} | "
        f"Real<->BaseGPT2: {real_base_sim:.4f} | Real<->FT-GPT2: {real_ft_sim:.4f}"
    )

    # Novelty Check against all train.txt sentences
    train_emb = mean_pool_embeddings(bert_model, bert_tok, train_lines, batch_size=64)
    ft_emb = emb_20[13:]
    train_sim_matrix = cosine_similarity(ft_emb, train_emb)

    novelty_entries: list[dict] = []
    print("\n--- Novelty Check: Generated Fine-Tuned Sentences vs. Closest Train Sentence ---")
    for idx, gen_sent in enumerate(ft_7):
        row_sims = train_sim_matrix[idx]
        best_idx = int(np.argmax(row_sims))
        best_sim = float(row_sims[best_idx])
        closest_train = train_lines[best_idx]
        gen_words = set(_tokenize_words(gen_sent))
        tr_words = set(_tokenize_words(closest_train))
        jaccard = len(gen_words & tr_words) / max(1, len(gen_words | tr_words))

        novelty_entries.append(
            {
                "generated_sentence": gen_sent,
                "max_cosine_similarity": round(best_sim, 4),
                "word_jaccard": round(jaccard, 4),
                "closest_train_index": best_idx,
                "closest_train_sentence": closest_train,
            }
        )
        print(
            f"[{idx + 1}] Sim={best_sim:.4f} (Jaccard={jaccard:.3f})\n"
            f"    Gen  : {gen_sent}\n"
            f"    Train: {closest_train}"
        )

    novelty_payload = {
        "seed": SEED,
        "train_corpus_size": len(train_lines),
        "mean_max_similarity": round(
            float(np.mean([e["max_cosine_similarity"] for e in novelty_entries])), 4
        ),
        "results": novelty_entries,
    }
    novelty_path = OUTPUTS_DIR / "stage2_novelty_check.json"
    novelty_path.write_text(json.dumps(novelty_payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved novelty check -> {novelty_path}")

    # On-Domain Binary Classifier (300 Geospatial vs. 300 Out-of-Domain AG News)
    geo_300 = rng.sample(train_lines, 300)
    ood_300 = _load_ood_sentences(target_count=300, seed=SEED)

    X_texts = geo_300 + ood_300
    y_labels = np.array([1] * 300 + [0] * 300)

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        X_texts,
        y_labels,
        test_size=0.20,
        stratify=y_labels,
        random_state=SEED,
    )

    X_train_emb = mean_pool_embeddings(bert_model, bert_tok, X_train_txt, batch_size=64)
    X_test_emb = mean_pool_embeddings(bert_model, bert_tok, X_test_txt, batch_size=64)

    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(X_train_emb, y_train)

    y_pred = clf.predict(X_test_emb)
    test_acc = float(accuracy_score(y_test, y_pred))
    cls_report = classification_report(
        y_test,
        y_pred,
        target_names=["out_of_domain (0)", "geospatial (1)"],
        digits=4,
    )

    print("\n--- On-Domain LogisticRegression Classifier (BERT Mean-Pooled) ---")
    print(f"Train samples: {len(X_train_txt)} | Test samples: {len(X_test_txt)}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(cls_report)

    if test_acc < 0.75:
        raise RuntimeError(f"On-domain classifier accuracy {test_acc:.4f} < 0.75 threshold!")

    clf_path = MODELS_DIR / "bert_ondomain_clf.joblib"
    joblib.dump(clf, clf_path)
    print(f"[OK] Saved on-domain classifier -> {clf_path}")

    return {
        "mean_cosine_real_real": round(real_real_sim, 4),
        "mean_cosine_real_base_gpt2": round(real_base_sim, 4),
        "mean_cosine_real_ft_gpt2": round(real_ft_sim, 4),
        "ondomain_test_accuracy": round(test_acc, 4),
        "ondomain_train_size": len(X_train_txt),
        "ondomain_test_size": len(X_test_txt),
    }


def main() -> None:
    set_global_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running Stage 2 on device: {device} (SEED={SEED}, TOP_K={TOP_K}, LR={LR})")

    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    gpt2_tok.pad_token = gpt2_tok.eos_token
    base_gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    decoding_summary = run_decoding_study(base_gpt2, gpt2_tok)
    ft_gpt2, ft_summary = run_gpt2_finetuning(base_gpt2, gpt2_tok, device)
    bert_summary = run_bert_analysis(base_gpt2, ft_gpt2, gpt2_tok, ft_summary, device)

    stage2_summary = {
        "student_name": STUDENT_NAME,
        "register_no": REGISTER_NO,
        "seed": SEED,
        "top_k": TOP_K,
        "lr": LR,
        "decoding_metrics": {
            k: v["metrics"] for k, v in decoding_summary["strategies"].items()
        },
        "finetuning": ft_summary,
        "bert_analysis": bert_summary,
    }
    summary_path = OUTPUTS_DIR / "stage2_summary.json"
    summary_path.write_text(json.dumps(stage2_summary, indent=2), encoding="utf-8")
    print(f"[OK] Saved Stage 2 master summary -> {summary_path}")


if __name__ == "__main__":
    main()
