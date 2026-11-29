"""Stage 5: End-to-End Gradio Geospatial Studio integrating GPT-2, BERT, SD, and CNN."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
import joblib
import keras
import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from src.config import (
    IMG_RES,
    MODELS_DIR,
    OUTPUTS_DIR,
    REGISTER_NO,
    SEED,
    SELECTED_CLASSES,
    STUDENT_NAME,
    TOP_K,
    set_global_seed,
)
from src.stage2_gpt2_bert import mean_pool_embeddings, sample_top_k_temp


def _load_prompt_presets() -> list[tuple[str, str]]:
    """Load the 5 class-conditioned prompts generated in Stage 2 (1c)."""
    prompts_path = OUTPUTS_DIR / "stage2_image_prompts.json"
    if not prompts_path.exists():
        return [
            (
                "AnnualCrop: Overhead Sentinel-2 agricultural fields",
                "Overhead Sentinel-2 satellite view of geometric annual cropland fields.",
            )
        ]
    data = json.loads(prompts_path.read_text(encoding="utf-8"))
    return [
        (f"[{item['eurosat_class']}] {item['generated_prompt'][:72]}...", item["generated_prompt"])
        for item in data.get("image_prompts", [])
    ]


def _clean_refined_text(text: str, min_prefix_len: int = 0) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    # Look for sentence-ending punctuation after the user's prefix so GPT-2's expansion is preserved
    search_start = max(25, min_prefix_len + 12)
    if len(text) > search_start:
        match = re.search(r"[.!?](?:\s|$)", text[search_start:])
        if match:
            return text[: search_start + match.start() + 1].strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


class GeospatialStudioBackend:
    """Lazy-loaded bundle of GPT-2, BERT + LogisticRegression, Stable Diffusion, and EuroSAT CNN."""

    def __init__(self) -> None:
        self._loaded = False
        self.sd_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nlp_device = torch.device("cpu")  # Keep 6GB GPU VRAM free for Stable Diffusion
        self.gpt2_tok = None
        self.gpt2_model = None
        self.bert_tok = None
        self.bert_model = None
        self.ondomain_clf = None
        self.sd_pipe = None
        self.cnn_model = None

    def load(self) -> None:
        if self._loaded:
            return
        set_global_seed(SEED)

        gpt2_dir = MODELS_DIR / "gpt2_geospatial"
        self.gpt2_tok = AutoTokenizer.from_pretrained(str(gpt2_dir))
        self.gpt2_tok.pad_token = self.gpt2_tok.eos_token
        self.gpt2_model = AutoModelForCausalLM.from_pretrained(str(gpt2_dir)).to(
            self.nlp_device
        ).eval()

        self.bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.bert_model = AutoModel.from_pretrained("bert-base-uncased").to(
            self.nlp_device
        ).eval()
        self.ondomain_clf = joblib.load(MODELS_DIR / "bert_ondomain_clf.joblib")

        hf_token = os.environ.get("HF_TOKEN")
        self.sd_pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            dtype=torch.float16 if self.sd_device.type == "cuda" else torch.float32,
            safety_checker=None,
            requires_safety_checker=False,
            token=hf_token,
        ).to(self.sd_device)
        if hasattr(self.sd_pipe, "enable_attention_slicing"):
            self.sd_pipe.enable_attention_slicing()
        self.sd_pipe.set_progress_bar_config(disable=True)

        self.cnn_model = keras.models.load_model(
            MODELS_DIR / "eurosat_cnn_classifier.keras"
        )
        self._loaded = True

    def run_pipeline(
        self,
        rough_prompt: str,
        temperature: float = 0.8,
        top_k: int = TOP_K,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 25,
    ) -> tuple[str, str, Image.Image, dict[str, float]]:
        """Execute GPT-2 refinement -> BERT faithfulness/domain check -> SD -> EuroSAT CNN."""
        self.load()

        prompt_clean = rough_prompt.strip() or "Overhead satellite view of agricultural cropland."
        # Strip trailing sentence-ending punctuation so GPT-2 naturally continues and enriches it
        prompt_for_gpt2 = prompt_clean.rstrip(".!? ").strip()

        # 1. Refine prompt with fine-tuned GPT-2 custom top-k/temperature sampler
        raw_refined = sample_top_k_temp(
            self.gpt2_model,
            self.gpt2_tok,
            prompt_for_gpt2,
            max_new_tokens=35,
            temperature=float(temperature),
            top_k=int(top_k),
            seed=SEED,
        )
        refined_prompt = _clean_refined_text(raw_refined, min_prefix_len=len(prompt_for_gpt2))

        # 2. BERT mean-pooled cosine similarity & on-domain probability
        embs = mean_pool_embeddings(
            self.bert_model,
            self.bert_tok,
            [prompt_clean, refined_prompt],
            batch_size=2,
        )
        cosine_sim = float(np.dot(embs[0], embs[1]))
        ondomain_prob = float(self.ondomain_clf.predict_proba(embs[1:2])[0, 1])
        domain_tag = "Geospatial (On-Domain)" if ondomain_prob >= 0.5 else "Out-of-Domain"
        bert_report = (
            f"**BERT Prompt Faithfulness (Cosine Similarity):** `{cosine_sim:.4f}`  \n"
            f"**On-Domain Classifier:** `{domain_tag}` (`P(Geospatial) = {ondomain_prob * 100:.2f}%`)"
        )

        # 3. Generate 512x512 satellite image using Stable Diffusion (SEED=8312)
        gen = torch.Generator(device=self.sd_device.type).manual_seed(SEED)
        with torch.no_grad():
            sd_out = self.sd_pipe(
                prompt=refined_prompt,
                guidance_scale=float(guidance_scale),
                num_inference_steps=int(num_inference_steps),
                height=512,
                width=512,
                generator=gen,
            )
        pil_img = sd_out.images[0].convert("RGB")

        # 4. Resize to 32x32 and classify with EuroSAT CNN
        tile_32 = pil_img.resize((IMG_RES, IMG_RES), Image.Resampling.BILINEAR)
        arr_32 = (np.asarray(tile_32, dtype=np.float32) / 255.0)[None, ...]
        probs = self.cnn_model.predict(arr_32, verbose=0)[0]
        class_probs = {
            cls_name: round(float(probs[idx]), 4)
            for idx, cls_name in enumerate(SELECTED_CLASSES)
        }

        return refined_prompt, bert_report, pil_img, class_probs


BACKEND = GeospatialStudioBackend()


def build_gradio_app() -> gr.Blocks:
    """Build the Gradio Blocks interface for the Geospatial GenAI Studio."""
    presets = _load_prompt_presets()
    preset_choices = [label for label, _ in presets]
    preset_map = dict(presets)
    default_prompt = presets[0][1] if presets else ""

    with gr.Blocks(
        title=f"Land-Use Description & Satellite Image Generation Assistant — {REGISTER_NO}"
    ) as demo:
        gr.Markdown(
            f"# Land-Use Description & Satellite Image Generation Assistant — {REGISTER_NO}\n"
            f"**Student:** {STUDENT_NAME} | **Domain:** Geospatial (EuroSAT RGB) | "
            f"**Locked Seed:** `{SEED}` | **Pipeline:** Fine-Tuned GPT-2 -> BERT Guardrail -> "
            f"Stable Diffusion v1.5 -> EuroSAT CNN"
        )

        with gr.Row():
            with gr.Column(scale=1):
                preset_dd = gr.Dropdown(
                    choices=preset_choices,
                    value=preset_choices[0] if preset_choices else None,
                    label="Stage 2 [1(c)] Preset Prompts",
                )
                rough_box = gr.Textbox(
                    value=default_prompt,
                    lines=3,
                    label="Rough Geospatial Prompt",
                    placeholder="Enter a rough land-use or satellite scene description...",
                )
                with gr.Row():
                    temp_slider = gr.Slider(
                        0.1, 2.0, value=0.8, step=0.05, label="Temperature"
                    )
                    topk_slider = gr.Slider(
                        1, 50, value=TOP_K, step=1, label="Top-k"
                    )
                with gr.Row():
                    gs_slider = gr.Slider(
                        1.0, 15.0, value=7.5, step=0.5, label="Guidance Scale"
                    )
                    steps_slider = gr.Slider(
                        10, 60, value=25, step=5, label="Inference Steps"
                    )
                run_btn = gr.Button(
                    "Refine, Generate & Classify", variant="primary"
                )

            with gr.Column(scale=1):
                refined_box = gr.Textbox(
                    lines=3, label="Fine-Tuned GPT-2 Refined Prompt"
                )
                bert_md = gr.Markdown(label="BERT Faithfulness & On-Domain Check")
                img_out = gr.Image(
                    type="pil", label="Generated Satellite Image (512x512)", height=360
                )
                cnn_label = gr.Label(
                    num_top_classes=6,
                    label="EuroSAT CNN Predicted Land-Use Class (32x32)",
                )

        preset_dd.change(
            fn=lambda key: preset_map.get(key, default_prompt),
            inputs=preset_dd,
            outputs=rough_box,
        )

        run_btn.click(
            fn=BACKEND.run_pipeline,
            inputs=[rough_box, temp_slider, topk_slider, gs_slider, steps_slider],
            outputs=[refined_box, bert_md, img_out, cnn_label],
        )

    return demo


def run_smoke_test() -> dict:
    """Execute a non-blocking end-to-end smoke test using Stage 2 prompt #1."""
    presets = _load_prompt_presets()
    test_prompt = presets[0][1]
    print("=" * 78)
    print("Stage 5 Gradio Pipeline End-to-End Smoke Test")
    print("=" * 78)
    print(f"Input Prompt : {test_prompt}")

    refined, bert_md, pil_img, class_probs = BACKEND.run_pipeline(
        rough_prompt=test_prompt,
        temperature=0.8,
        top_k=TOP_K,
        guidance_scale=7.5,
        num_inference_steps=25,
    )
    top_class = max(class_probs.items(), key=lambda kv: kv[1])

    smoke_img_path = OUTPUTS_DIR / "stage5_gradio_smoke.png"
    pil_img.save(smoke_img_path)

    summary = {
        "input_prompt": test_prompt,
        "refined_prompt": refined,
        "bert_summary": bert_md.replace("  \n", " | "),
        "top_predicted_class": top_class[0],
        "top_confidence": top_class[1],
        "class_probabilities": class_probs,
        "output_image_path": str(smoke_img_path),
        "output_image_size": list(pil_img.size),
    }
    smoke_json_path = OUTPUTS_DIR / "stage5_smoke_test.json"
    smoke_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Refined Prompt : {refined}")
    print(f"BERT Analysis  : {summary['bert_summary']}")
    print(f"CNN Prediction : {top_class[0]} ({top_class[1] * 100:.2f}%)")
    print(f"All Class Probs: {class_probs}")
    print(f"[OK] Saved smoke image -> {smoke_img_path}")
    print(f"[OK] Saved smoke JSON  -> {smoke_json_path}")
    print("=" * 78)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Geospatial GenAI Gradio Studio")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run non-blocking end-to-end inference smoke test and exit.",
    )
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link.")
    args = parser.parse_args()

    if args.test:
        run_smoke_test()
    else:
        app = build_gradio_app()
        app.launch(share=args.share, theme=gr.themes.Soft())
