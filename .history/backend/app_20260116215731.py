# import torch
# import streamlit as st
# from transformers import pipeline

# # Load a small local model
# device=0 if torch.cuda.is_available() else -1
# generator = pipeline("text-generation", model="Phi-2", device=device)


# st.title("🧠 Simple Local GenAI App")
# st.write("Type a prompt and let the model generate text!")

# # Input box
# prompt = st.text_input("Enter your prompt:")

# if st.button("Generate"):
#     if prompt.strip():
#         result = generator(prompt, max_length=50, num_return_sequences=1)
#         st.subheader("Generated Text:")
#         st.write(result[0]["generated_text"])
#     else:
#         st.warning("Please enter a prompt.")
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# Cache the model so it loads only once
@st.cache_resource
def load_phi2_model():
    model_name = "microsoft/phi-2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    return pipeline("text-generation", model=model, tokenizer=tokenizer)

# Load the generator
generator = load_phi2_model()

# Streamlit UI
st.title("🧠 Phi-2 Text Generator")
st.write("Enter a prompt and let Phi-2 generate intelligent text!")

# Input box
prompt = st.text_input("Enter your prompt:")

# Extra controls
max_len = st.slider("Max length", min_value=50, max_value=500, value=150, step=50)
temperature = st.slider("Temperature (creativity)", min_value=0.1, max_value=1.5, value=0.7, step=0.1)
top_p = st.slider("Top-p (nucleus sampling)", min_value=0.1, max_value=1.0, value=0.9, step=0.05)

# Generate button
if st.button("Generate"):
    if prompt.strip():
        result = generator(
            prompt,
            max_length=max_len,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=1
        )
        st.subheader("Generated Text:")
        st.write(result[0]["generated_text"])
    else:
        st.warning("Please enter a prompt.")