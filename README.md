# Tokenizer Comparison Dashboard

An interactive Streamlit application for comparing how three popular subword tokenization approaches split text: BERT WordPiece, GPT byte-pair encoding (BPE), and SentencePiece Unigram.

![Architecture diagram](assets/architecture_diagram.svg)

## Overview

Give the dashboard any text, choose one or more tokenizers, and inspect their tokens, speed, length characteristics, and vocabulary metadata side by side. The project is designed as a compact NLP benchmarking and visualization portfolio piece.

## Features

- BERT (`bert-base-uncased`) WordPiece, GPT `cl100k_base` BPE, and mT5 SentencePiece tokenization
- Per-tokenizer token count, average/minimum/maximum length, and primary-call speed in milliseconds
- Token cards that make subword boundaries easy to read
- Rare-word/OOV-style analysis for `hihowareyou`, `tellmeyourself`, and `supercalifragilisticexpialidocious`
- Token-length distribution histogram and vocabulary/algorithm statistics
- Text statistics for characters, words, sentences, and lines
- Sidebar tokenizer selection, dark-theme-friendly presentation, Plotly charts, and CSV export

## Tech Stack

- Python 3.10+
- Streamlit and Plotly
- Hugging Face Transformers
- tiktoken
- SentencePiece
- pandas

## Installation

```bash
git clone <your-repository-url>
cd tokenizer-dashboard
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the required Hugging Face tokenizer files.

## Screenshots

### Dashboard Home

![Dashboard home](screenshots/dashboard_home.png)

### Tokenizer Comparison

![Tokenizer comparison results](screenshots/comparison_example.png)

### Rare Word Analysis

![Rare word analysis](screenshots/oov_analysis.png)

## Results and Benchmarking Notes

Speed is measured with `time.perf_counter()` around the tokenizer’s primary tokenization operation only. Results vary with text size, hardware, model cache state, and the first-run warm-up cost; compare tokenizers within the same run rather than treating a single number as a universal benchmark.

## Deployment

This repository is ready for Streamlit Community Cloud:

1. Push the project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app** and select the repository, branch, and `app.py`.
3. Deploy. The platform installs `requirements.txt` and serves the generated public URL.

## Future Work

- Repeat benchmarks and report medians/percentiles for more stable performance data.
- Add user-provided tokenizer models and downloadable benchmark histories.
- Add automated browser screenshots and regression tests.
