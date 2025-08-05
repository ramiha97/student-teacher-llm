import json
import logging
import os
from typing import List, Dict
import openai
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        raise


def validate_structured_data(data: Dict, schema_fields: List[str]) -> Dict:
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


def structure_text(text: str, schema_fields: List[str], model: str, api_key: str) -> Dict:
    """Extract structured data from text using OpenAI API."""
    try:
        openai.api_key = api_key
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
        Text: "John Doe, born in 1995, works as a doctor in London at NHS."
        Output: {{"name": "John Doe", "birth_year": 1995, "location": "London", "profession": "doctor", "organization": "NHS"}}

        Text: "Jane is a teacher in Paris."
        Output: {{"name": "Jane", "birth_year": null, "location": "Paris", "profession": "teacher", "organization": null}}

        Text: {text}
        """
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert data extractor."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        raw_output = response['choices'][0]['message']['content']
        try:
            structured = json.loads(raw_output)
            # Validate and correct the structured data
            validated = validate_structured_data(structured, schema_fields)
            # Ensure all required fields are present
            for field in schema_fields:
                if field not in validated:
                    validated[field] = None
                    logger.warning(f"Field '{field}' missing in API response for text: {text}")
            return validated
        except json.JSONDecodeError:
            logger.error(f"Invalid JSON response from API: {raw_output}")
            return {field: None for field in schema_fields}
    except Exception as e:
        logger.error(f"Failed to structure text: {e}")
        return {field: None for field in schema_fields}


def main():
    """Generate structured dataset from unstructured text samples."""
    config = load_config('config/config.yaml')
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        logger.error("OPENAI_API_KEY not found in .env file")
        raise ValueError("OPENAI_API_KEY not found in .env file")

    os.makedirs(config['data_dir'], exist_ok=True)

    unstructured_samples = [
        "Ahmed was born in 1990 in Cairo and works as a software engineer at IBM.",
        "Sara, a Syrian artist born in 1985, currently lives in Berlin."
    ]

    output_path = os.path.join(config['data_dir'], 'train.jsonl')

    try:
        with open(output_path, 'w') as f:
            for text in unstructured_samples:
                structured = structure_text(
                    text,
                    config['schema_fields'],
                    config['openai_model'],
                    api_key
                )
                if any(structured.values()):  # Only write if at least one field is non-null
                    json.dump({"text": f"Input: {text}\nOutput: {json.dumps(structured)}"}, f)
                    f.write("\n")
                else:
                    logger.warning(f"No valid data extracted for text: {text}")
        logger.info(f"Dataset generated successfully at {output_path}")
    except Exception as e:
        logger.error(f"Failed to generate dataset: {e}")
        raise


if __name__ == "__main__":
    main()