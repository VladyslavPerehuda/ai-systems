# Картки для повторення

Сторінка, яка робить з нотаток картки "питання - відповідь". Модель працює локально через Ollama.

## Що треба

- Ollama: https://ollama.com/download
- Python 3 (тільки щоб віддати сторінку через http.server)
- модель:

```
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

## Запуск

1. Запустити Ollama. Працює і зі звичайними налаштуваннями, але я запускав так (PowerShell, перед цим закрити Ollama в треї, щоб порт 11434 був вільний):

```
$env:OLLAMA_NUM_PARALLEL="4"
$env:OLLAMA_FLASH_ATTENTION="1"
$env:OLLAMA_KV_CACHE_TYPE="q8_0"
ollama serve
```

2. У цій теці запустити сервер для сторінки:

```
python -m http.server 8000 --bind 127.0.0.1
```

3. Відкрити http://localhost:8000, вставити нотатки, вибрати кількість карток і натиснути "Зробити картки". На картку можна натиснути, щоб побачити відповідь.

Якщо відкрити index.html просто з диска, браузер заблокує запити до Ollama (CORS), тому потрібен http.server.

## Інші файли

- `notes.txt` - 10 нотаток для перевірки якості
- `check_quality.py` - проганяє ці нотатки через модель і записує картки в md файл:

```
pip install openai
python check_quality.py qwen3:4b-instruct-2507-q4_K_M answers.md
```

Третім аргументом можна передати адресу сервера, за замовчуванням http://127.0.0.1:11434/v1.

- `answers_before.md`, `answers_after.md` - результати до і після оптимізації
