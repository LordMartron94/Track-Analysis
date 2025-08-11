import re
from typing import Dict, Any

def _sanitize_key(key: str) -> str:
    """
    Converts a PascalCase or Capitalized string to snake_case.
    This function is already robust and does not need changes.
    """
    # Add an underscore before any uppercase letter, but not at the start.
    s1 = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', key)
    # Handle cases like "URL" or "API" by adding an underscore before them.
    s2 = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', s1)
    return s2.lower()


# noinspection t
def _traverse_and_map(sub_schema: Dict[str, Any], mapping: Dict[str, str]) -> None:
    """
    Recursively traverses a schema dictionary to populate the key mapping.

    Args:
        sub_schema: The current dictionary level of the schema to process.
        mapping: The mapping dictionary to populate.
    """
    # Guard clause: a robust function shouldn't assume its input is valid.
    if not isinstance(sub_schema, dict):
        return

    # Process elements, using .get() for safety.
    for key in sub_schema.get("elements", {}):
        mapping[key] = _sanitize_key(key)

    # Check for both 'sections' and 'sub-sections' to handle nested structures.
    for section_key_type in ["sections", "sub-sections"]:
        # .get() safely returns an empty dict if the key doesn't exist.
        section_collection = sub_schema.get(section_key_type, {})

        # Ensure the collection itself is a dictionary before iterating.
        if isinstance(section_collection, dict):
            for key, value in section_collection.items():
                mapping[key] = _sanitize_key(key)
                # Recurse into the nested section value.
                _traverse_and_map(value, mapping)

def create_schema_to_field_mapping(schema: Dict[str, Any]) -> Dict[str, str]:
    """
    Automatically creates a mapping from schema keys to model field names.

    This function traverses the provided schema dictionary, finds all keys
    under "elements", "sections", and "sub-sections", sanitizes them into
    snake_case, and returns a flat dictionary mapping the original key to
    the sanitized name.

    Args:
        schema: The configuration schema dictionary.

    Returns:
        A dictionary mapping original schema keys to sanitized model field names.
    """
    mapping = {}
    _traverse_and_map(schema, mapping)
    return mapping
