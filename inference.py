import torch
import unsloth
from unsloth import FastLanguageModel

import config


def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = config.OUTPUT_DIR,
        max_seq_length = config.MAX_SEQ_LENGTH,
        dtype          = None,
        load_in_4bit   = True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def ask(model, tokenizer, question: str) -> str:
    prompt       = config.PROMPT_TEMPLATE.format(question.strip(), "")
    inputs       = tokenizer([prompt], return_tensors="pt").to("cuda")
    input_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens     = config.MAX_NEW_TOKENS,
            temperature        = config.TEMPERATURE,
            top_p              = config.TOP_P,
            do_sample          = True,
            pad_token_id       = tokenizer.eos_token_id,
            repetition_penalty = config.REPETITION_PENALTY,
        )

    return tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens = True
    ).strip()


def main():
    model, tokenizer = load_model()

    while True:
        question = input("Question: ").strip()

        if question.lower() in ["q", "quit", "exit"]:
            break

        if not question:
            continue

        print(f"\n{ask(model, tokenizer, question)}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
