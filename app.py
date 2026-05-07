import os
os.environ["USE_TF"] = "0"

import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

st.set_page_config(page_title="Medical QA System", layout="wide")

st.title("Medical Question Answering System (RAG + QLoRA)")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

@st.cache_resource
def load_rag_pipeline():
    """
    Initialize the retrieval pipeline using Vietnamese SBERT embeddings.
    """

    embeddings = HuggingFaceEmbeddings(
        model_name="keepitreal/vietnamese-sbert"
    )

    try:
        vectorstore = Chroma(
            persist_directory="vector_db",
            embedding_function=embeddings
        )

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )

        st.success("RAG vector database loaded successfully.")

        return retriever

    except Exception as e:

        st.warning("Vector database not found. RAG disabled.")

        print(e)

        return None

@st.cache_resource
def load_models():
    """
    Load the base LLM and fine-tuned LoRA weights.
    """

    MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

    LORA_CHECKPOINT = "checkpoints/qwen_med_finetuned"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=True
    )

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if DEVICE == "cuda":

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

    else:

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            trust_remote_code=True
        ).to(DEVICE)

    base_model.eval()

    try:

        ft_model = PeftModel.from_pretrained(
            base_model,
            LORA_CHECKPOINT
        )

        ft_model.eval()

        return tokenizer, base_model, ft_model

    except Exception as e:

        st.warning(
            "Fine-tuned model checkpoint not found. Operating with Base Model only."
        )

        print(e)

        return tokenizer, base_model, None

def build_messages(question, context=None):

    if context:

        content = (
            f"Dựa vào thông tin sau:\n\n"
            f"{context}\n\n"
            f"Hãy trả lời câu hỏi y tế:\n"
            f"{question}"
        )

    else:

        content = (
            f"Bạn là một trợ lý y tế. "
            f"Hãy trả lời câu hỏi: {question}"
        )

    messages = [
        {
            "role": "user",
            "content": content
        }
    ]

    return messages

def generate_answer(model, tokenizer, messages):
    """
    Generate inference output from the specified model.
    """

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )

    return response.strip()

retriever = load_rag_pipeline()

tokenizer, base_model, ft_model = load_models()

col1, col2 = st.columns([1, 2])

with col1:

    st.header("Configuration")

    use_rag = st.checkbox(
        "Enable Retrieval-Augmented Generation (RAG)",
        value=True
    )

    use_ft = st.checkbox(
        "Enable Fine-Tuned Model",
        value=True
    )

    st.info(
        "System allows toggling between 4 evaluation configurations: "
        "Base LLM, Base RAG, Fine-Tuned LLM, Fine-Tuned RAG."
    )

with col2:

    st.header("Query Interface")

    user_input = st.text_input("Enter medical question:")

    if st.button("Submit"):

        if user_input.strip():

            with st.spinner("Processing query..."):

                context = ""

                if use_rag and retriever is not None:

                    try:

                        docs = retriever.invoke(user_input)

                        context = "\n\n".join([
                            doc.page_content
                            for doc in docs
                        ])

                    except Exception as e:

                        st.error(f"RAG retrieval error: {e}")

                messages = build_messages(
                    user_input,
                    context if use_rag else None
                )

                model_to_use = (
                    ft_model
                    if use_ft and ft_model is not None
                    else base_model
                )

                response = generate_answer(
                    model_to_use,
                    tokenizer,
                    messages
                )

                st.success("Response:")

                st.write(response)

                if use_rag and context:

                    with st.expander("Retrieved Medical Context"):

                        st.write(context)

        else:

            st.warning("Please enter a medical question.")