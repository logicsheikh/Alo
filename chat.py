"""Ask Alo. Usage: python chat.py "Stop-loss কী?" (no argument runs sample questions)."""
import sys

from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

from scripts.build_data import SYSTEM

model = AutoPeftModelForCausalLM.from_pretrained("alo-lora")
tokenizer = AutoTokenizer.from_pretrained("alo-lora")
model.eval()

questions = sys.argv[1:] or ["তুমি কে?", "Binary trading কি নিরাপদ?", "What is leverage?",
                             "Capital $800, risk 1%, entry $40, stop-loss $38. Position size?"]
for question in questions:
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        add_generation_prompt=True, return_dict=True, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=160, do_sample=False, repetition_penalty=1.15)
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"### {question}\n\n{answer}\n")
