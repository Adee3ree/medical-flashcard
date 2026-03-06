import unsloth
from unsloth import is_bfloat16_supported
from trl import SFTTrainer, SFTConfig

import config
from model import load_model
from dataset import load_medical_dataset


def main():
    model, tokenizer = load_model()
    dataset          = load_medical_dataset(tokenizer)

    trainer = SFTTrainer(
        model         = model,
        tokenizer     = tokenizer,
        train_dataset = dataset,
        args = SFTConfig(
            dataset_text_field          = "text",
            max_seq_length              = config.MAX_SEQ_LENGTH,
            output_dir                  = config.OUTPUT_DIR,
            per_device_train_batch_size = config.BATCH_SIZE,
            gradient_accumulation_steps = config.GRAD_ACCUM,
            max_steps                   = config.MAX_STEPS,
            warmup_steps                = config.WARMUP_STEPS,
            learning_rate               = config.LEARNING_RATE,
            fp16                        = not is_bfloat16_supported(),
            bf16                        = is_bfloat16_supported(),
            logging_steps               = config.LOGGING_STEPS,
            save_steps                  = config.SAVE_STEPS,
            save_strategy               = "steps",
            optim                       = "adamw_8bit",
            weight_decay                = config.WEIGHT_DECAY,
            lr_scheduler_type           = "cosine",
            seed                        = 42,
            report_to                   = "none",
            dataloader_num_workers      = 0,
            packing                     = False,
        ),
    )

    trainer.train()
    model.save_pretrained(config.OUTPUT_DIR)
    tokenizer.save_pretrained(config.OUTPUT_DIR)


if __name__ == "__main__":
    main()
