# SLM-RAG: Multi-Modal Speech Models with Retrieval-Augmented Generation

A comprehensive notebook for building and evaluating Small Language Models (SLMs) integrated with Retrieval-Augmented Generation (RAG) pipelines for multi-modal speech applications.

---

## 📖 Overview

**SLM-RAG** is an experimental notebook that demonstrates how to combine Small Language Models (SLMs) with Retrieval-Augmented Generation (RAG) techniques, specifically targeting speech and multi-modal inputs. The project explores loading compact transformer-based models, preparing speech/text datasets, and wiring up a retrieval pipeline to ground model outputs in external knowledge.

This notebook is designed to run on **Google Colab** with a **T4 GPU** and leverages the Hugging Face ecosystem (`transformers`, `datasets`, `safetensors`, `tokenizers`) for model and data handling.

---

## ✨ Features

- **Small Language Model Loading** — Uses a compact Hugging Face model (~440 MB `model.safetensors`) suitable for resource-constrained environments (e.g., Colab T4).
- **RAG Pipeline Foundation** — Structured to support retrieval-augmented generation over a document corpus.
- **Multi-Modal Speech Focus** — Designed with speech/audio-text datasets and multi-modal encoders in mind.
- **Dataset Integration** — Automatically downloads and prepares datasets (train/test/unsupervised splits) via the Hugging Face `datasets` library.
- **Tokenization Utilities** — Includes tokenizer configuration (`tokenizer_config.json`, `vocab.txt`, `tokenizer.json`) for text preprocessing.
- **Progress-Tracked Downloads** — Rich widget-based progress bars for model and dataset downloads.

---

## 🗂️ Repository Structure

```
SLM_RAG__MultiModals_SpeechModels.ipynb
│
├── Model Loading          # Loads SLM weights & tokenizer from Hugging Face Hub
├── Dataset Preparation    # Downloads train/test/unsupervised splits
├── Tokenization           # Configures tokenizer for text/speech transcripts
├── RAG Setup              # (Retrieval) embedding/index scaffolding
└── Inference / Evaluation # Generation and multi-modal testing hooks
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.8+**
- **Google Colab** (recommended) or a local environment with a CUDA-capable GPU
- **T4 GPU** or better (for comfortable inference on the SLM)

### Installation

Install the required dependencies:

```bash
pip install transformers datasets tokenizers safetensors accelerate
```

Optionally, install audio/multi-modal extras:

```bash
pip install torchaudio librosa soundfile
```

### Running the Notebook

1. **Open in Google Colab**
   - Upload `SLM_RAG__MultiModals_SpeechModels.ipynb` to [Google Colab](https://colab.research.google.com/).
2. **Enable GPU**
   - Go to `Runtime → Change runtime type → Hardware accelerator → T4 GPU`.
3. **Run cells sequentially**
   - Execute each cell in order to download the model, prepare datasets, and run inference.

---

## 🧠 Model & Data Details

| Component | Description |
|-----------|-------------|
| **Model Weights** | `model.safetensors` (~440 MB) — a compact transformer SLM |
| **Tokenizer** | BERT-style WordPiece tokenizer (`vocab.txt` ~232k tokens, `tokenizer.json`) |
| **Datasets** | Train split (~25,000 examples), test split, and unsupervised split (~42 MB) |
| **Framework** | Hugging Face `transformers` + `datasets` |
| **Hardware Target** | NVIDIA T4 (Colab) |

---

## 🔧 Usage Example

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load the SLM and tokenizer
tokenizer = AutoTokenizer.from_pretrained("your-model-repo")
model = AutoModelForCausalLM.from_pretrained("your-model-repo")

# Encode input
inputs = tokenizer("Explain retrieval-augmented generation.", return_tensors="pt")

# Generate
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

> **Note:** Replace `"your-model-repo"` with the actual model identifier used in the notebook.

---

## 🎯 Use Cases

- **Speech-to-Answer Systems** — Combine ASR transcripts with RAG to answer domain-specific queries.
- **Low-Resource Deployment** — Run capable language tasks on modest hardware via SLMs.
- **Multi-Modal Research** — Prototype pipelines blending audio, text, and retrieved knowledge.
- **Educational Prototyping** — A clean, notebook-based introduction to SLM + RAG architectures.

---

## ⚠️ Limitations

- The notebook is a **prototype/demo** and not production-hardened.
- Retrieval index construction and embedding generation may require additional configuration depending on your corpus.
- Speech-specific preprocessing (audio loading, feature extraction) depends on optional libraries.
- Performance is bounded by the small model size — suitable for demos, not high-accuracy production tasks.

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/amazing-feature`).
3. Commit your changes (`git commit -m 'Add amazing feature'`).
4. Push to the branch (`git push origin feature/amazing-feature`).
5. Open a Pull Request.

---

## 📄 License

This project is provided for educational and research purposes. Please review the licenses of any third-party models and datasets used (Hugging Face model cards and dataset cards) before redistribution or commercial use.

---

## 🙏 Acknowledgements

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets)
- [Google Colab](https://colab.research.google.com/)
- The open-source speech and language modeling community

---

## 📬 Contact

For questions, suggestions, or collaboration, please open an issue in this repository.

---

*Built with ❤️ for the speech + language modeling community.*
