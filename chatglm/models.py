MODELS = [
    {"id": "glm-5.1", "name": "GLM-5.1", "thinking": True, "search": False},
    {"id": "glm-5.1-nothinking", "name": "GLM-5.1 (无思考)", "thinking": False, "search": False},
    {"id": "glm-4.7", "name": "GLM-4.7", "thinking": True, "search": False},
    {"id": "glm-4.7-nothinking", "name": "GLM-4.7 (无思考)", "thinking": False, "search": False},
    {"id": "glm-4-flash", "name": "GLM-4-Flash (免费)", "thinking": False, "search": False},
]

DEFAULT_MODEL = "glm-5.1"

MODEL_ALIASES = {
    "gpt-4.1": "glm-5.1",
    "gpt-4": "glm-4.7",
    "gpt-4o": "glm-5.1",
    "gpt-4o-mini": "glm-4.7",
    "gpt-3.5-turbo": "glm-4-flash",
    "claude-sonnet-4-6": "glm-5.1",
    "claude-opus-4-6": "glm-5.1",
    "claude-haiku-4-5": "glm-4.7",
    "gemini-2.5-pro": "glm-5.1",
    "gemini-2.5-flash": "glm-4.7",
    "o3": "glm-5.1",
    "o4-mini": "glm-4.7",
    "default": "glm-5.1",
}


def resolve_model(requested_model: str, config_aliases: dict = None) -> str:
    aliases = {**MODEL_ALIASES, **(config_aliases or {})}
    model_ids = {m["id"] for m in MODELS}
    if requested_model in model_ids:
        return requested_model
    mapped = aliases.get(requested_model)
    if mapped and mapped in model_ids:
        return mapped
    if requested_model.endswith("-nothinking"):
        base = requested_model.rsplit("-nothinking", 1)[0]
        resolved_base = resolve_model(base, config_aliases)
        nothinking = resolved_base + "-nothinking"
        if nothinking in model_ids:
            return nothinking
        return resolved_base
    return aliases.get("default", DEFAULT_MODEL)


def get_model_config(model_id: str):
    for m in MODELS:
        if m["id"] == model_id:
            return m
    for m in MODELS:
        if m["id"] == DEFAULT_MODEL:
            return m
    return None
