from types import FunctionType


def get_import_path(fn: FunctionType) -> str:
    """
    Build an 'import_path' string (module:qualname) from a function object.

    Works for top-level functions and nested functions/classes.
    """
    if not isinstance(fn, FunctionType):
        raise TypeError(f"Expected function, got {type(fn)}")
    return f"{fn.__module__}:{fn.__qualname__}"
