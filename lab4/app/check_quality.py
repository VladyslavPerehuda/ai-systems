import json
import sys
import time

from openai import OpenAI

model = sys.argv[1]
out_file = sys.argv[2]
base_url = "http://127.0.0.1:11434/v1"
if len(sys.argv) > 3:
    base_url = sys.argv[3]

SYSTEM_PROMPT = """Ти допомагаєш студенту готуватися до заліку. З нотаток користувача зроби картки для повторення.
Кожна картка має коротке питання і коротку відповідь українською мовою.
Бери факти тільки з нотаток, нічого не додавай від себе.
Якщо в тексті немає навчального матеріалу, поверни порожній список.
Відповідай тільки JSON у форматі: {"cards": [{"q": "питання", "a": "відповідь"}]}"""

client = OpenAI(base_url=base_url, api_key="local")

with open("notes.txt", encoding="utf-8") as f:
    notes = [line.strip() for line in f if line.strip()]

with open(out_file, "w", encoding="utf-8") as out:
    out.write(f"# Відповіді моделі {model}\n\n")
    for i, note in enumerate(notes, 1):
        start = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Зроби 5 карток з цих нотаток:\n\n{note}"},
            ],
            temperature=0,
            max_tokens=1500,
            response_format={"type": "json_object"},
        )
        seconds = time.time() - start
        text = response.choices[0].message.content
        out.write(f"## {i}. {note[:60]}...\n\n")
        try:
            cards = json.loads(text)["cards"]
            for card in cards:
                out.write(f"- {card['q']} -> {card['a']}\n")
        except (json.JSONDecodeError, KeyError, TypeError):
            out.write("Некоректний JSON:\n\n" + text + "\n")
        out.write(f"\n{seconds:.1f} с, {response.usage.completion_tokens} токенів\n\n")
        print(i, f"{seconds:.1f} с")
