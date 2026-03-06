from datasets import load_dataset
import config


def load_medical_dataset(tokenizer):
    dataset = load_dataset(config.DATASET_NAME, split="train")

    dataset = dataset.filter(
        lambda x: any(
            kw in (x["input"] + x["output"]).lower()
            for kw in config.KEYWORDS
        )
    )

    dataset = dataset.shuffle(seed=42).select(
        range(min(config.MAX_SAMPLES, len(dataset)))
    )

    eos = tokenizer.eos_token

    def format_prompts(examples):
        return {
            "text": [
                config.PROMPT_TEMPLATE.format(q.strip(), a.strip()) + eos
                for q, a in zip(examples["input"], examples["output"])
            ]
        }

    return dataset.map(format_prompts, batched=True)
