# AI Virtual Teaching Assistant

## Description
This assistant can summarize textbook content (PDF) and answer user questions about it using NLP models from HuggingFace Transformers.

## Features
- Extracts and summarizes PDF textbooks.
- Answers user questions using QA pipeline.
- CLI-based interaction.

## Installation

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt
```

## Usage

```bash
python assistant.py
```

Provide the path to your PDF textbook and start asking questions.

## Models Used
- Summarizer: `facebook/bart-large-cnn`
- Question Answering: `distilbert-base-uncased-distilled-squad`
