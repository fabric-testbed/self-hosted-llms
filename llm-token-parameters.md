# Understanding Token Parameters for LLM APIs

When working with self-hosted LLMs (like Nemotron and Qwen via vLLM/OpenAI-compatible APIs), here are the key token concepts.

## Token Types

| Parameter | What It Means |
|-----------|--------------|
| **Input/Request Tokens** | Tokens in your prompt (system message + user message + conversation history). You don't set this — it's determined by what you send. |
| **Max Response Tokens** (`max_tokens` or `max_completion_tokens`) | The maximum number of tokens the model will **generate** in its reply. You control this per-request. |
| **Max Model Length** (`--max-model-len` in vLLM) | The total context window: **input tokens + output tokens** must fit within this. Set at server startup. |

## How They Relate

```
max_model_len >= input_tokens + max_tokens (response)
```

For example, if your vLLM server is running with `--max-model-len 8192`:
- If your prompt uses 6000 tokens, you can generate at most ~2192 tokens in the response
- If you set `max_tokens=4096` but your prompt is 6000 tokens, the request will fail or be truncated

## Practical Usage (OpenAI-compatible API)

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://your-nemotron-endpoint/v1",
    api_key="token-abc123"
)

response = client.chat.completions.create(
    model="nvidia/Nemotron-Mini-4B-Instruct",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing."}
    ],
    max_tokens=1024,       # max response length (tokens to generate)
    temperature=0.7,
)

# Check actual usage
print(response.usage.prompt_tokens)      # input/request tokens
print(response.usage.completion_tokens)  # tokens generated
print(response.usage.total_tokens)       # sum of both
```

## Key Tips

1. **Set `max_tokens` deliberately** — Don't leave it at the default. For short Q&A, use 256-512. For long-form generation, use 2048-4096.

2. **Check your model's max context** — Run this against your endpoint:
   ```bash
   curl https://your-endpoint/v1/models | jq '.data[0]'
   ```
   This shows the model's configured max length.

3. **Watch for silent truncation** — If the response's `finish_reason` is `"length"` instead of `"stop"`, the model hit `max_tokens` and was cut off.

4. **Budget your context window** — If you're doing multi-turn chat, conversation history eats into your input tokens, leaving less room for responses. Trim or summarize older messages.

## Common Defaults by Model

| Model | Typical Max Context |
|-------|-------------------|
| **Nemotron-Mini-4B** | 4096–8192 |
| **Qwen2.5** | 8192–131072 (varies by size) |
| **GLM-4** | 8192–131072 |

Check what `--max-model-len` is set to in your docker-compose files to know the actual limit on your Spark deployments.
