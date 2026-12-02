"""Plain-text chat template for the Qwen2.5 *base* model.

The stock Qwen2.5 template uses `<|im_start|>` / `<|im_end|>`. In the base model their
embeddings were never trained (norm 0.41, identical for both, vs ~1.0 for ordinary
tokens), so the model reads them as noise: with the stock template ~60% of greedy
generations on the safety eval set degenerated into loops like "afone afone afone".
LoRA on linear layers keeps embeddings frozen (and Qwen2.5-1.5B ties them to `lm_head`),
so SFT/DPO would not fix it either.

This template writes the roles as text and ends each assistant turn with
`<|endoftext|>`, the base model's trained EOS (also its `eos_token_id` in generation):

    System prompt (optional)

    User: <prompt>
    Assistant: <response><|endoftext|>

With `add_generation_prompt=True` the text ends at "Assistant:", so the rendered prompt is
a prefix of the rendered prompt + completion, as TRL's SFT and DPO trainers require.
"""

PLAIN_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ message['content'] }}\n\n"
    "{% elif message['role'] == 'user' %}User: {{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}Assistant: {{ message['content'] }}<|endoftext|>"
    "{% if not loop.last %}\n{% endif %}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}Assistant:{% endif %}"
)
