import torch
import streamlit as st
from transformers import pipeline

# Load a small local model
device=0 if torch.cuda.is_available() else -1
generator = pipeline("text-generation", model="gpt2-medium", device=device)


st.title("🧠 Simple Local GenAI App")
st.write("Type a prompt and let the model generate text!")

# Input box
prompt = st.text_input("Enter your prompt:")

if st.button("Generate"):
    if prompt.strip():
        result = generator(prompt, max_length=50, num_return_sequences=1)
        st.subheader("Generated Text:")
        st.write(result[0]["generated_text"])
    else:
        st.warning("Please enter a prompt.")
