"""Генерация на фиксированных промптах для ручной оценки: BF16 и INT4-варианты рядом.

Декодирование жадное, поэтому выходы детерминированы и сравнимы между вариантами.
Для каждого INT4-варианта считается, на каком токене ответ впервые разошёлся с BF16.
"""
import torch

from int4_inference import quantize_model

from .common import MODEL, load_model, write_json

PROMPTS = [
    "What is the capital of Australia? Answer in one sentence.",
    "Explain in three sentences why the sky is blue.",
    "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show the calculation.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "List four planets of the Solar System and one fact about each.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Translate into French: 'The weather is nice today, let's go for a walk.'",
    "Расскажи в двух предложениях, что такое квантизация нейронной сети.",
]


def first_divergence(tokens, reference):
    for i, (a, b) in enumerate(zip(tokens, reference)):
        if a != b:
            return i
    return None if len(tokens) == len(reference) else min(len(tokens), len(reference))


def bench_generation(args, dtype):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    inputs = [tokenizer.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                            return_tensors="pt") for p in PROMPTS]
    variants = [("baseline", None)] + [(f"w4_{g or 'channel'}", g) for g in args.group_sizes]
    outputs = {}
    for name, group in variants:
        print(f"Generating {name}", flush=True)
        model = load_model(args.revision, dtype)
        if name != "baseline":
            quantize_model(model, group)
        outputs[name] = []
        for ids in inputs:
            ids = ids.to("cuda")
            generated = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, temperature=None, top_p=None,
                                       max_new_tokens=args.generate_tokens,
                                       pad_token_id=tokenizer.eos_token_id)[0, ids.shape[1]:].tolist()
            outputs[name].append(dict(tokens=generated,
                                      text=tokenizer.decode(generated, skip_special_tokens=True).strip()))
        del model
        torch.cuda.empty_cache()

    for name, answers in outputs.items():
        for answer, reference in zip(answers, outputs["baseline"]):
            answer["first_divergence_from_bf16"] = first_divergence(answer["tokens"], reference["tokens"])
    write_json(args.output / "generation.json",
               dict(model=MODEL, decoding="greedy", max_new_tokens=args.generate_tokens,
                    prompts=PROMPTS, outputs=outputs))

    lines = ["# Генерация для ручной оценки", "",
             f"Жадное декодирование, до {args.generate_tokens} новых токенов. "
             "«Расхождение» — номер первого токена, который отличается от ответа BF16.", ""]
    for i, prompt in enumerate(PROMPTS):
        lines += [f"## {i + 1}. {prompt}", ""]
        for name, answers in outputs.items():
            split = answers[i]["first_divergence_from_bf16"]
            note = "" if name == "baseline" else (
                " (совпадает с BF16)" if split is None else f" (расхождение с токена {split})")
            lines += [f"**{name}**{note}", "", "```text", answers[i]["text"], "```", ""]
    (args.output / "generation.md").write_text("\n".join(lines), encoding="utf-8")
