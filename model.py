from unsloth import FastLanguageModel
import config


def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = config.MODEL_NAME,
        max_seq_length = config.MAX_SEQ_LENGTH,
        dtype          = None,
        load_in_4bit   = True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r                          = config.LORA_R,
        target_modules             = config.LORA_MODULES,
        lora_alpha                 = config.LORA_ALPHA,
        lora_dropout               = config.LORA_DROPOUT,
        bias                       = "none",
        use_gradient_checkpointing = "unsloth",
        random_state               = 42,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable > 0, "LoRA failed to attach."

    return model, tokenizer
