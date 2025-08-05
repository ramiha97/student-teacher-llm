import json
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        raise


def validate_structured_data(data: dict, schema_fields: list) -> dict:
    """Validate and correct structured data against the schema."""
    validated = {}
    for field in schema_fields:
        value = data.get(field)
        if field == 'birth_year':
            # Ensure birth_year is an integer or null
            try:
                validated[field] = int(value) if value is not None else None
            except (ValueError, TypeError):
                validated[field] = None
                logger.warning(f"Invalid birth_year value: {value}")
        elif field in ['name', 'location', 'profession', 'organization']:
            # Ensure string fields are non-empty strings or null
            validated[field] = value if isinstance(value, str) and value.strip() else None
        else:
            validated[field] = value
    return validated


def extract_json(text: str, model, tokenizer, schema_fields: list) -> str:
    """Extract structured JSON from text using fine-tuned model."""
    try:
        prompt = f"""
        You are an expert data extractor. Extract the following fields from the provided text and return a JSON object.
        Return ONLY a valid JSON object, with no additional text, explanations, or code fences.
        Use null for fields that cannot be confidently extracted from the text.
        Ensure all fields are included: {schema_fields}.
        If a field is ambiguous or missing, set it to null.

        Schema:
        - name: string (person's full name, non-empty)
        - birth_year: integer (year of birth, e.g., 1990) or null
        - location: string (current city or country, non-empty) or null
        - profession: string (job or role, non-empty) or null
        - organization: string (company or organization, non-empty) or null

        Examples:
        Input: John Doe, born in 1995, works as a doctor in London at NHS.
        Output: {{"name": "John Doe", "birth_year": 1995, "location": "London", "profession": "doctor", "organization": "NHS"}}

        Input: Jane is a teacher in Paris.
        Output: {{"name": "Jane", "birth_year": null, "location": "Paris", "profession": "teacher", "organization": null}}

        Input: {text}
        Output:
        """
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(**inputs, max_length=256, do_sample=False)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        json_str = response.split("Output:")[-1].strip()

        try:
            structured = json.loads(json_str)
            # Validate and correct the structured data
            validated = validate_structured_data(structured, schema_fields)
            # Ensure all required fields are present
            for field in schema_fields:
                if field not in validated:
                    validated[field] = None
                    logger.warning(f"Field '{field}' missing in model output for text: {text}")
            return json.dumps(validated)
        except json.JSONDecodeError:
            logger.error(f"Invalid JSON output from model: {json_str}")
            return json.dumps({field: None for field in schema_fields})
    except Exception as e:
        logger.error(f"Failed to extract JSON: {e}")
        return json.dumps({field: None for field in schema_fields})


def main():
    """Run inference with fine-tuned Phi-2 model."""
    config = load_config('config/config.yaml')

    try:
        # Load model and tokenizer
        logger.info("Loading fine-tuned model and tokenizer...")
        model = AutoModelForCausalLM.from_pretrained(config['model_dir'])
        tokenizer = AutoTokenizer.from_pretrained(config['model_dir'])

        # Example usage
        text_input = "Omar is a data analyst from Jordan, born in 1992, and works at Google."
        logger.info(f"Processing input: {text_input}")
        result = extract_json(text_input, model, tokenizer, config['schema_fields'])
        logger.info(f"Extracted JSON: {result}")
        print(result)

    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise


if __name__ == "__main__":
    main()