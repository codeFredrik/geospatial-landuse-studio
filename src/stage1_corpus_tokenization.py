"""Stage 1: Geospatial Wikipedia corpus curation, splitting, and BPE vs. WordPiece study."""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import nltk
import requests
import seaborn as sns
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.config import (
    DATA_DIR,
    OUTPUTS_DIR,
    REGISTER_NO,
    SEED,
    STUDENT_NAME,
    TARGET_WORDS,
    set_global_seed,
)

WIKI_ARTICLES: list[str] = [
    # Remote Sensing, Land Cover & Cartography
    "Remote sensing",
    "Satellite imagery",
    "Sentinel-2",
    "Multispectral image",
    "Land cover",
    "Cartography",
    # AnnualCrop / Arable Land
    "Arable land",
    "Crop rotation",
    "Precision agriculture",
    # Forest
    "Forest",
    "Coniferous forest",
    "Deforestation",
    # Highway
    "Highway",
    "Controlled-access highway",
    "Asphalt concrete",
    # Industrial
    "Industrial park",
    "Industrialisation",
    "Impervious surface",
    # Residential
    "Residential area",
    "Suburb",
    "Urban sprawl",
    # River / Estuary
    "River",
    "Estuary",
    "Meander",
]

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
REQUEST_HEADERS = {
    "User-Agent": f"AppliedGenAIGeospatialProject/1.0 (Academic; Student:{REGISTER_NO})",
    "Accept": "application/json",
}
MIN_WORDS = 6
MAX_WORDS = 65
MIN_WIKI_SENTENCES = 850


def _ensure_nltk_punkt() -> None:
    """Ensure NLTK sentence tokenizer resources are available locally."""
    for resource, path in (
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("punkt", "tokenizers/punkt"),
    ):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


def _clean_text_fragment(text: str) -> str:
    """Strip citations, parenthetical artifacts, and normalize whitespace/punctuation."""
    # Remove reference brackets like [1], [23], [a], [citation needed]
    text = re.sub(r"\[[^\]]*\]", "", text)
    # Remove stray URLs
    text = re.sub(r"https?://\S+", "", text)
    # Collapse whitespace and non-breaking spaces
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    # Fix spacing introduced around HTML inline anchor tags before punctuation
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return text.strip()


def _is_valid_sentence(sentence: str) -> bool:
    """Filter out fragments, headings, equations, and < 6 word sentences."""
    if not sentence:
        return False
    words = sentence.split()
    if len(words) < MIN_WORDS or len(words) > MAX_WORDS:
        return False
    if not sentence[0].isalnum() or sentence[-1] not in ".!?":
        return False
    if sentence.endswith(("e.g.", "i.e.", "etc.", "vs.", "Fig.", "Dr.")):
        return False
    if sentence.count("(") != sentence.count(")"):
        return False
    bad_markers = (
        "displaystyle",
        "{\\",
        "ISBN",
        "ISSN",
        "doi:",
        "Coordinates:",
        "See also:",
        "Main article:",
    )
    if any(marker in sentence for marker in bad_markers):
        return False
    alpha_chars = sum(c.isalpha() for c in sentence)
    if alpha_chars < len(sentence) * 0.55:
        return False
    ascii_chars = sum(ord(c) < 128 for c in sentence)
    if ascii_chars < len(sentence) * 0.88:
        return False
    return True


def _fetch_article_html(session: requests.Session, title: str, max_retries: int = 3) -> str:
    """Fetch parsed Wikipedia article HTML with polite throttling and 429 retry."""
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "format": "json",
        "redirects": 1,
    }
    for attempt in range(max_retries):
        try:
            resp = session.get(WIKI_API_URL, params=params, timeout=30)
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", 3 * (attempt + 1)))
                time.sleep(min(retry_after, 12.0))
                continue
            resp.raise_for_status()
            payload = resp.json()
            return payload.get("parse", {}).get("text", {}).get("*", "")
        except Exception as exc:
            if attempt == max_retries - 1:
                print(f"[WARN] Failed fetching '{title}': {exc}")
                return ""
            time.sleep(2.0 * (attempt + 1))
    return ""


def fetch_wikipedia_sentences(
    articles: list[str] = WIKI_ARTICLES,
    output_path: Path = DATA_DIR / "wiki_geospatial.txt",
) -> list[str]:
    """Fetch CC BY-SA Wikipedia paragraphs, extract clean sentences, and save."""
    _ensure_nltk_punkt()
    collected: list[str] = []
    seen_norm: set[str] = set()
    session = requests.Session()
    session.headers.update(REQUEST_HEADERS)

    for idx, title in enumerate(articles):
        if idx > 0:
            time.sleep(0.8)
        html = _fetch_article_html(session, title)
        if not html:
            print(f"[WARN] Empty HTML returned for article: {title}")
            continue

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.select(
            "sup.reference, span.mw-editsection, table, div.hatnote, style, script"
        ):
            tag.decompose()

        for p_tag in soup.find_all("p"):
            raw_para = _clean_text_fragment(p_tag.get_text(" ", strip=True))
            if not raw_para:
                continue
            for sent in nltk.sent_tokenize(raw_para):
                sent = _clean_text_fragment(sent)
                if not _is_valid_sentence(sent):
                    continue
                norm_key = re.sub(r"[^a-z0-9]+", " ", sent.lower()).strip()
                if norm_key and norm_key not in seen_norm:
                    seen_norm.add(norm_key)
                    collected.append(sent)

    if len(collected) < MIN_WIKI_SENTENCES:
        raise RuntimeError(
            f"Fetched only {len(collected)} sentences; required >= {MIN_WIKI_SENTENCES}."
        )

    output_path.write_text("\n".join(collected) + "\n", encoding="utf-8")
    print(
        f"[OK] Saved {len(collected)} clean Wikipedia sentences -> {output_path}"
    )
    return collected


def load_clean_lines(path: Path) -> list[str]:
    """Load, HTML/citation-clean, length-filter, and deduplicate lines from a file."""
    if not path.exists():
        raise FileNotFoundError(f"Expected corpus file not found: {path}")

    cleaned: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        plain = BeautifulSoup(line, "html.parser").get_text(" ", strip=True)
        plain = _clean_text_fragment(plain)
        if len(plain.split()) < MIN_WORDS:
            continue
        key = re.sub(r"\s+", " ", plain.lower()).strip()
        if key not in seen:
            seen.add(key)
            cleaned.append(plain)
    return cleaned


def build_combined_splits(
    wiki_sentences: list[str],
    caption_sentences: list[str],
    seed: int = SEED,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Combine both corpora, deduplicate, and split 80/10/10 deterministically."""
    combined: list[str] = []
    seen: set[str] = set()
    for sent in wiki_sentences + caption_sentences:
        key = re.sub(r"\s+", " ", sent.lower()).strip()
        if key not in seen and len(sent.split()) >= MIN_WORDS:
            seen.add(key)
            combined.append(sent)

    train_lines, temp_lines = train_test_split(
        combined, test_size=0.20, random_state=seed, shuffle=True
    )
    val_lines, test_lines = train_test_split(
        temp_lines, test_size=0.50, random_state=seed, shuffle=True
    )

    (DATA_DIR / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (DATA_DIR / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    (DATA_DIR / "test.txt").write_text("\n".join(test_lines) + "\n", encoding="utf-8")

    print(
        f"[OK] Combined Corpus: {len(combined)} sentences | "
        f"Train={len(train_lines)}, Val={len(val_lines)}, Test={len(test_lines)} (SEED={seed})"
    )
    return combined, train_lines, val_lines, test_lines


def _compute_token_stats(lengths: list[int]) -> dict[str, float | int]:
    return {
        "num_sentences": len(lengths),
        "total_tokens": int(sum(lengths)),
        "mean_tokens": round(float(statistics.mean(lengths)), 4),
        "median_tokens": round(float(statistics.median(lengths)), 4),
        "std_tokens": round(float(statistics.pstdev(lengths)), 4),
        "min_tokens": int(min(lengths)),
        "max_tokens": int(max(lengths)),
    }


def run_tokenization_study(corpus: list[str]) -> dict:
    """Compare GPT-2 (BPE) vs. bert-base-uncased (WordPiece) on the combined corpus."""
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")

    gpt2_lengths = [
        len(gpt2_tok.encode(sent, add_special_tokens=False)) for sent in corpus
    ]
    bert_lengths = [
        len(bert_tok.encode(sent, add_special_tokens=False)) for sent in corpus
    ]

    word_comparison: list[dict] = []
    for word in TARGET_WORDS:
        bpe_tokens = gpt2_tok.tokenize(word)
        wp_tokens = bert_tok.tokenize(word)
        word_comparison.append(
            {
                "word": word,
                "gpt2_bpe_tokens": bpe_tokens,
                "gpt2_bpe_count": len(bpe_tokens),
                "bert_wordpiece_tokens": wp_tokens,
                "bert_wordpiece_count": len(wp_tokens),
            }
        )

    stats = {
        "student_name": STUDENT_NAME,
        "register_no": REGISTER_NO,
        "seed": SEED,
        "corpus_size": len(corpus),
        "tokenizers": {
            "gpt2_bpe": {
                "model_name": "gpt2",
                "algorithm": "Byte-Level BPE",
                "vocab_size": int(gpt2_tok.vocab_size),
                **_compute_token_stats(gpt2_lengths),
            },
            "bert_wordpiece": {
                "model_name": "bert-base-uncased",
                "algorithm": "WordPiece",
                "vocab_size": int(bert_tok.vocab_size),
                **_compute_token_stats(bert_lengths),
            },
        },
        "domain_word_comparison": word_comparison,
    }

    stats_path = OUTPUTS_DIR / "stage1_token_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[OK] Saved tokenization stats -> {stats_path}")

    _print_comparison_table(stats)
    _plot_token_distributions(gpt2_lengths, bert_lengths, stats)
    return stats


def _print_comparison_table(stats: dict) -> None:
    """Print summary stats and the 10-word domain sub-word split comparison table."""
    bpe = stats["tokenizers"]["gpt2_bpe"]
    wp = stats["tokenizers"]["bert_wordpiece"]

    print("\n" + "=" * 78)
    print("Stage 1 Tokenization Summary (BPE vs. WordPiece)")
    print("=" * 78)
    print(
        f"{'Tokenizer':<22} {'Vocab':>8} {'Mean':>8} {'Median':>8} "
        f"{'Min':>6} {'Max':>6} {'Total Tokens':>14}"
    )
    print("-" * 78)
    for label, d in (("GPT-2 (BPE)", bpe), ("BERT (WordPiece)", wp)):
        print(
            f"{label:<22} {d['vocab_size']:>8,} {d['mean_tokens']:>8.2f} "
            f"{d['median_tokens']:>8.2f} {d['min_tokens']:>6} {d['max_tokens']:>6} "
            f"{d['total_tokens']:>14,}"
        )

    print("\n" + "=" * 78)
    print("10-Word Geospatial Domain Sub-Word Split Comparison")
    print("=" * 78)
    print(f"{'Word':<16} {'GPT-2 (BPE)':<30} {'BERT (WordPiece)':<30}")
    print("-" * 78)
    for row in stats["domain_word_comparison"]:
        bpe_str = f"[{row['gpt2_bpe_count']}] " + " | ".join(row["gpt2_bpe_tokens"])
        wp_str = f"[{row['bert_wordpiece_count']}] " + " | ".join(
            row["bert_wordpiece_tokens"]
        )
        print(f"{row['word']:<16} {bpe_str:<30} {wp_str:<30}")
    print("=" * 78 + "\n")


def _plot_token_distributions(
    gpt2_lengths: list[int],
    bert_lengths: list[int],
    stats: dict,
    out_path: Path = OUTPUTS_DIR / "stage1_token_comparison.png",
) -> None:
    """Plot overlapping token-length histograms & KDE for GPT-2 BPE vs. BERT WordPiece."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    bpe_mean = stats["tokenizers"]["gpt2_bpe"]["mean_tokens"]
    wp_mean = stats["tokenizers"]["bert_wordpiece"]["mean_tokens"]

    # Left panel: Overlapping distribution
    sns.histplot(
        gpt2_lengths,
        bins=35,
        kde=True,
        stat="density",
        color="#1f77b4",
        alpha=0.45,
        label=f"GPT-2 BPE (mean={bpe_mean:.2f})",
        ax=axes[0],
    )
    sns.histplot(
        bert_lengths,
        bins=35,
        kde=True,
        stat="density",
        color="#d95f02",
        alpha=0.45,
        label=f"BERT WordPiece (mean={wp_mean:.2f})",
        ax=axes[0],
    )
    axes[0].axvline(bpe_mean, color="#1f77b4", linestyle="--", linewidth=1.6)
    axes[0].axvline(wp_mean, color="#d95f02", linestyle="--", linewidth=1.6)
    axes[0].set_title("Sentence Token-Length Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Tokens per Sentence")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True)

    # Right panel: Boxplot comparison
    sns.boxplot(
        data=[gpt2_lengths, bert_lengths],
        palette=["#1f77b4", "#d95f02"],
        width=0.45,
        ax=axes[1],
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["GPT-2 (BPE)", "BERT-base (WordPiece)"])
    axes[1].set_title("Token Length Spread (Min / IQR / Max)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Tokens per Sentence")

    fig.suptitle(
        f"Stage 1 Geospatial Corpus Tokenization ({stats['corpus_size']} Sentences | SEED={SEED})",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved token-length comparison plot -> {out_path}")


def main() -> None:
    set_global_seed(SEED)
    wiki_path = DATA_DIR / "wiki_geospatial.txt"
    captions_path = DATA_DIR / "my_eurosat_captions.txt"

    wiki_sentences = fetch_wikipedia_sentences(output_path=wiki_path)
    caption_sentences = load_clean_lines(captions_path)
    print(f"[OK] Loaded {len(caption_sentences)} custom EuroSAT captions <- {captions_path}")

    combined, _, _, _ = build_combined_splits(wiki_sentences, caption_sentences, seed=SEED)
    run_tokenization_study(combined)


if __name__ == "__main__":
    main()
