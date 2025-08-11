import re
from typing import Dict, Any


def _sanitize_key(key: str) -> str:
    """
    Converts a PascalCase or Capitalized string to snake_case.

    This helper function ensures that schema keys can be automatically
    mapped to PEP8-compliant field names in the dataclasses.

    Examples:
        - "Development" -> "development"
        - "AuthToken"   -> "auth_token"
        - "version"     -> "version"

    Args:
        key: The string key from the schema.

    Returns:
        The sanitized snake_case version of the key.
    """
    # Add an underscore before any uppercase letter, but not at the start.
    s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', key)
    # Handle cases like "URL" or "API" by adding an underscore before them.
    s2 = re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1)
    return s2.lower()

def create_schema_to_field_mapping(schema: Dict[str, Any]) -> Dict[str, str]:
    """
    Automatically creates a mapping from schema keys to model field names.

    This function traverses the provided schema dictionary, finds all keys
    under "elements" and "sections", sanitizes them into snake_case,
    and returns a flat dictionary mapping the original key to the sanitized name.

    Args:
        schema: The configuration schema dictionary.

    Returns:
        A dictionary where keys are the original schema keys and
        values are the corresponding sanitized model field names.
    """
    mapping = {}

    def traverse(sub_schema: Dict[str, Any]):
        """A recursive helper to walk through the nested schema."""
        # Map keys from the 'elements' dictionary
        if "elements" in sub_schema:
            for key in sub_schema["elements"]:
                mapping[key] = _sanitize_key(key)

        # Map keys from the 'sections' dictionary and recurse
        if "sections" in sub_schema:
            for key, value in sub_schema["sections"].items():
                mapping[key] = _sanitize_key(key)
                traverse(value)

    traverse(schema)
    return mapping
