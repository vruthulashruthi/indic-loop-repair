import os

LANG = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}
FLORES = {"en": "eng_Latn", "hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu"}
SYSTEM = "You are a professional translator."


def build_prompt(tok, src, tgt, text):
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Translate the following {LANG[src]} text into {LANG[tgt]}. "
                                    f"Output only the translation.\n\n{text}"},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   date_string="26 Jul 2024")   # Llama's template prints a date; fixed so runs repeat


def load_flores(root, split, code):
    path = os.path.join(root, split, f"{FLORES[code]}.{split}")
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]
