# Import lib and load env keys
import os
import pandas as pd
import streamlit as st
from typing import List, Literal
from pydantic import BaseModel, Field, ValidationError

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

# =====================
# 1. Define Schema
# =====================
class SpamClassification(BaseModel):
    label: Literal["Spam", "Not Spam", "Uncertain"]
    reasons: List[str]
    risk_score: int = Field(..., ge=0, le=100, description="0..100 risk score")
    red_flags: List[str]
    suggested_action: str


def get_chain():
    # Define parser
    parser = PydanticOutputParser(pydantic_object=SpamClassification)
    format_instructions = parser.get_format_instructions()

    # Prompt Template
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are ScamGuard, an expert spam detector. Return ONLY a JSON object."),
        ("system", "{format_instructions}"),
        ("human", "Classify this message:\n\"{message}\"")
    ])

    # LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=gemini_api_key,
        temperature=0
    )
    # Call the chain
    chain = prompt | llm | parser
    # Return
    return chain, format_instructions

# =====================
# 3. Wrapper function for a single message
# =====================
def classify_message(message):
    chain, format_instructions = get_chain()
    return chain.invoke({
        "format_instructions": format_instructions,
        "message": message
    })


# Wrapper function for a batch of messages
def classify_batch(messages):
    """
    Simple batch classification using LangChain's .batch().
    Returns a DataFrame with one row per message.
    """
    chain, format_instructions = get_chain()  # cached; cheap

    # Prepare inputs
    inputs = [
        {"format_instructions": format_instructions, "message": msg}
        for msg in messages
    ]


    #  [
    #    "hi u have won a trip",
    #      "hi how are you",
         
    # ]
    
    # Run batch
    outputs = chain.batch(inputs)

    # Build DataFrame
    results = []
    for i, (msg, out) in enumerate(zip(messages, outputs), start=1):
        try:
            results.append({
                "Message #": i,
                "Message": msg,
                "Label": out.label,
                "Risk Score": out.risk_score,
                "Reasons": "; ".join(out.reasons),
                "Red Flags": "; ".join(out.red_flags),
                "Suggested Action": out.suggested_action
            })
        except Exception as e:
            results.append({
                "Message #": i,
                "Message": msg,
                "Label": "Error",
                "Risk Score": "Error",
                "Reasons": "Error",
                "Red Flags": "Error",
                "Suggested Action": "Error"
            })
    return pd.DataFrame(results)


## Stream lit UI
### STREAMLIT APPLICATION BEGINS
st.set_page_config(page_title="Spam Detector", page_icon="📧")
st.title("📧 Spam Detector (Gemini + LangChain)")

tab1, tab2 = st.tabs(["Single Message or email", "Batch CSV Upload"])

with tab1:
    st.markdown("Paste an email or message and detect if it's **Spam / Not Spam / Uncertain**.")

    user_input = st.text_area("Message to classify:", height=150)

    if st.button("Classify"):
        if not user_input.strip():
            st.warning("Please enter a message.")
        else:
            try:
                result = classify_message(user_input)
    
                st.subheader("Classification Result")
                st.write("**Label:**", result.label)
                st.write("**Risk Score:**", result.risk_score)
                st.write("**Reasons:**", result.reasons)
                st.write("**Red Flags:**", result.red_flags)
                st.write("**Suggested Action:**", result.suggested_action)
    
                with st.expander("Raw JSON"):
                    st.json(result.model_dump())
    
            except ValidationError as e:
                st.error(f"Validation failed: {e}")

with tab2:
    st.subheader("Upload a csv file")
    #Uploading the file
    uploaded = st.file_uploader("Upload a csv from the directory", type = "csv")
    # Read csv on uploading
    if(uploaded):
        df = pd.read_csv(uploaded)
        # CHeck if the data read is empty
        if(not df.columns.tolist()):
            st.error("Upload a csv with proper information")
        else:
            # If button is clicked
            if(st.button("Run Batch Classification", key = 'batch')):
                # Get first column of Dataframe as list
                results_df = classify_batch(df.iloc[:,0].tolist())
                st.dataframe(results_df, use_container_width = True)