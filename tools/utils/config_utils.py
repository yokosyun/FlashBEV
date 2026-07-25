from typing import Any, List

from omegaconf import OmegaConf


def to_list(value: Any) -> List:
    """Convert a config value to a list. None -> []. Single value -> [value]. List -> list."""
    if value is None:
        return []
    converted = OmegaConf.to_container(value, resolve=True)
    if converted is None:
        return []
    return converted if isinstance(converted, list) else [converted]
