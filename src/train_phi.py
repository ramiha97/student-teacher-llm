import logging
import os
from typing import Dict
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler('logs/training.log'), logging.StreamHandler()])
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        raise


def tokenize(example: Dict, tokenizer) -> Dict:
    """Tokenize dataset examples."""
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=512)


def main():
    """Fine-tune Phi-2 model on structured dataset."""
    config = load_config('config/config.yaml')

    # Create directories
    os.makedirs(config['model_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)

    try:
        # Load model and tokenizer
        logger.info("Loading model and tokenizer...")
        model = AutoModelForCausalLM.from_pretrained(config['model_name'])
        tokenizer = AutoTokenizer.from_pretrained(config['model_name'])

        # Load and prepare dataset
        logger.info("Loading dataset...")
        dataset = load_dataset("json", data_files=os.path.join(config['data_dir'], 'train.jsonl'))
        tokenized = dataset.map(lambda x: tokenize(x, tokenizer))

        # Training arguments
        training_args = TrainingArguments(
            output_dir=config['model_dir'],
            per_device_train_batch_size=config['batch_size'],
            num_train_epochs=config['epochs'],
            logging_dir=config['log_dir'],
            save_total_limit=2,
            save_strategy="epoch",
            logging_steps=10
        )

        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"]
        )

        # Train model
        logger.info("Starting training...")
        trainer.train()

        # Save model and tokenizer
        logger.info("Saving model and tokenizer...")
        model.save_pretrained(config['model_dir'])
        tokenizer.save_pretrained(config['model_dir'])
        logger.info("Fine-tuning complete.")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()