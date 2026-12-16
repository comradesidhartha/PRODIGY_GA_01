# PRODIGY_GA_01

import os
import torch
import gradio as gr

from torch.utils.data import Dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)

# ==========================================
# GPT-2 TEXT GENERATION PROJECT
# ==========================================

MODEL_NAME = "gpt2"
DATA_FILE = "custom_data.txt"
MODEL_DIR = "fine_tuned_gpt2"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# CREATE SAMPLE DATASET IF NOT AVAILABLE
# ==========================================

if not os.path.exists(DATA_FILE):

    sample_text = """
    Artificial Intelligence is transforming
    the world through automation and innovation.

    Machine learning enables computers to learn
    from data and improve their performance.

    Deep learning uses neural networks to solve
    complex problems.

    Natural Language Processing helps computers
    understand and generate human language.

    GPT-2 is a transformer-based language model
    developed by OpenAI.

    Text generation is the process of creating
    meaningful sentences using machine learning.

    Python is widely used for artificial intelligence,
    data science and machine learning applications.

    Artificial intelligence helps businesses
    automate tasks and improve productivity.
    """

    with open(DATA_FILE, "w", encoding="utf-8") as file:
        file.write(sample_text)

    print("Sample dataset created.")


# ==========================================
# LOAD DATASET
# ==========================================

with open(DATA_FILE, "r", encoding="utf-8") as file:
    text = file.read().strip()

if not text:
    raise ValueError("Dataset is empty. Add training text.")

print("Dataset loaded successfully.")


# ==========================================
# LOAD GPT-2 TOKENIZER AND MODEL
# ==========================================

print("Loading GPT-2 model...")

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

model.config.pad_token_id = tokenizer.pad_token_id


# ==========================================
# TOKENIZE DATASET
# ==========================================

tokens = tokenizer(
    text,
    add_special_tokens=False
)["input_ids"]


# ==========================================
# CUSTOM PYTORCH DATASET
# ==========================================

class TextDataset(Dataset):

    def __init__(self, token_ids, block_size=128):

        self.examples = [
            token_ids[i:i + block_size]
            for i in range(0, len(token_ids), block_size)
        ]

        self.examples = [
            item for item in self.examples
            if len(item) >= 8
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):

        return {
            "input_ids": torch.tensor(
                self.examples[index],
                dtype=torch.long
            )
        }


train_dataset = TextDataset(tokens)

if len(train_dataset) == 0:
    raise ValueError(
        "Dataset is too small. Add more training text."
    )


# ==========================================
# FINE-TUNE GPT-2
# ==========================================

def train_model():

    if os.path.exists(MODEL_DIR):

        print("Fine-tuned model already exists.")
        return

    print("Starting GPT-2 fine-tuning...")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        weight_decay=0.01,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator
    )

    trainer.train()

    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print("Training completed!")
    print("Model saved successfully.")


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_trained_model():

    global model, tokenizer

    if not os.path.exists(MODEL_DIR):
        train_model()

    print("Loading fine-tuned model...")

    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_DIR)

    model = GPT2LMHeadModel.from_pretrained(MODEL_DIR)

    model.config.pad_token_id = tokenizer.pad_token_id

    model.to(device)
    model.eval()

    print("Model ready!")


# ==========================================
# TEXT GENERATION FUNCTION
# ==========================================

def generate_text(prompt, max_tokens, temperature):

    if not prompt.strip():
        return "Please enter a prompt."

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            do_sample=True,
            temperature=float(temperature),
            top_k=50,
            top_p=0.95,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return generated_text


# ==========================================
# GRADIO WEB APPLICATION
# ==========================================

def launch_app():

    interface = gr.Interface(

        fn=generate_text,

        inputs=[

            gr.Textbox(
                label="Enter Your Prompt",
                placeholder="Artificial Intelligence is...",
                lines=3
            ),

            gr.Slider(
                minimum=20,
                maximum=300,
                value=100,
                step=10,
                label="Maximum New Tokens"
            ),

            gr.Slider(
                minimum=0.2,
                maximum=1.5,
                value=0.8,
                step=0.1,
                label="Creativity / Temperature"
            )

        ],

        outputs=gr.Textbox(
            label="Generated Text",
            lines=12
        ),

        title="GPT-2 Text Generation System",

        description=(
            "Fine-tuned GPT-2 model for generating "
            "contextually relevant text from prompts."
        ),

        theme="soft"

    )

    interface.launch()


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    load_trained_model()

    launch_app()
