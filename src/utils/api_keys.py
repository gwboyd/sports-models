"""Normalize API keys from process configuration."""


def configured_api_key(value: str | None) -> str | None:
    key = (value or "").strip()
    # Existing local configurations may still contain the old example value.
    return key if key and key != "replace_me" else None
