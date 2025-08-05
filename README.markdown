# Phi Structuring Project

This project fine-tunes the Microsoft Phi-2 model to extract structured JSON data from unstructured text, using OpenAI's GPT-4 for initial dataset creation.

## Project Structure
```
phi-structuring-project/
├── data/                    # Training data
├── src/                     # Source code
│   ├── generate_dataset.py  # Dataset creation script
│   ├── train_phi.py         # Fine-tuning script
│   └── inference.py         # Inference script
├── config/                  # Configuration files
│   └── config.yaml          # Project configuration
├── logs/                    # Training logs
├── models/                  # Fine-tuned model
├── requirements.txt         # Dependencies
└── README.md                # This file
```

## Setup
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd phi-structuring-project
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Update `config/config.yaml` with your OpenAI API key.

## Usage
1. **Generate Dataset**:
   ```bash
   python src/generate_dataset.py
   ```
   Generates `data/train.jsonl` with structured data from sample texts.

2. **Fine-Tune Model**:
   ```bash
   python src/train_phi.py
   ```
   Fine-tunes Phi-2 and saves it to `models/phi-2-finetuned`.

3. **Run Inference**:
   ```bash
   python src/inference.py
   ```
   Uses the fine-tuned model to extract JSON from new text inputs.

## Configuration
Edit `config/config.yaml` to modify:
- Data and model paths
- OpenAI model and API key
- Schema fields
- Training parameters (batch size, epochs)

## Requirements
- Python 3.8+
- GPU recommended for faster training

## License
MIT License