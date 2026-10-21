import base64
import json
import re
import requests

LM_URL = "http://localhost:1234/v1/chat/completions"
MODEL = "google/gemma-4-e4b"
PROMPT = (
    "Look at this image. Return only JSON in this exact format, with no other text: "
    '{"suggested_name": "short_descriptive_name", "category": "one_word_category"}'
)


def _parse_reply(text: str) -> dict | None:
    # Strip markdown fences if the model adds them
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    name = data.get("suggested_name")
    category = data.get("category")
    if not isinstance(name, str) or not isinstance(category, str):
        return None
    # Keep names filesystem-safe
    safe_name = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:60]
    safe_cat = re.sub(r"[^a-z0-9_]+", "_", category.lower()).strip("_")[:30]
    if not safe_name or not safe_cat:
        return None
    return {"suggested_name": safe_name, "category": safe_cat}


def classify_image(path: str) -> dict | None:
    """Return {'suggested_name', 'category'} or None if the reply is unusable."""
    with open(path, "rb") as f:
        img = base64.b64encode(f.read()).decode()
    payload = {
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
            ],
        }],
    }
    try:
        r = requests.post(LM_URL, json=payload, timeout=120)
        r.raise_for_status()
        reply = r.json()["choices"][0]["message"]["content"]
    except (requests.RequestException, KeyError, IndexError):
        return None
    return _parse_reply(reply)