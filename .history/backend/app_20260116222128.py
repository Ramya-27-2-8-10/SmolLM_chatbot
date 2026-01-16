# import torch
# import streamlit as st
# from transformers import pipeline

# # Load a small local model
# device=0 if torch.cuda.is_available() else -1
# generator = pipeline("text-generation", model="gpt", device=device)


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
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

st.set_page_config(page_title="Simple Local GenAI", page_icon="🧠")

MODEL_NAME = "HuggingFaceTB/SmolLM-135M"

# Detect device
device = 0 if torch.cuda.is_available() else -1

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

generator = load_model()

st.title("🧠 Simple Local GenAI App (SmolLM)")
st.write("Lightweight local language model running without API keys.")

prompt = st.text_input("Enter your prompt:")

if st.button("Generate"):
    if prompt.strip():
        with st.spinner("Generating..."):
            result = generator(
                prompt,
                max_length=80,
                do_sample=True,
                temperature=0.7
            )
        st.subheader("Generated Text:")
        st.write(result[0]["generated_text"])
    else:
        st.warning("Please enter a prompt.")
