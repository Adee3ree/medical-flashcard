MODEL_NAME     = "unsloth/gemma-2-2b-bnb-4bit"
MAX_SEQ_LENGTH = 512
OUTPUT_DIR     = "outputs"

LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.0
LORA_MODULES   = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

MAX_STEPS      = 500
WARMUP_STEPS   = 50
SAVE_STEPS     = 100
LOGGING_STEPS  = 10
BATCH_SIZE     = 4
GRAD_ACCUM     = 2
LEARNING_RATE  = 2e-4
WEIGHT_DECAY   = 0.01

MAX_SAMPLES    = 4000
DATASET_NAME   = "medalpaca/medical_meadow_medical_flashcards"
KEYWORDS       = [
    "heart", "cardiac", "cardiovascular", "aorta", "ventricle",
    "atrium", "coronary", "artery", "vein", "blood pressure",
    "myocardial", "pericardium", "endocardium", "systole", "diastole",
    "valve", "mitral", "tricuspid", "pulmonary", "sinoatrial",
    "bundle of his", "purkinje", "ecg", "ekg", "arrhythmia"
]

PROMPT_TEMPLATE = """Below is a medical flashcard question. Provide a clear, accurate, board-exam-level answer.

### Question:
{}

### Answer:
{}"""

MAX_NEW_TOKENS     = 300
TEMPERATURE        = 0.7
TOP_P              = 0.9
REPETITION_PENALTY = 1.1
