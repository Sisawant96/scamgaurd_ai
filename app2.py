
# Import lib and load env keys
import os
import json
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


# Schema for batch classification
class BatchSpamClassification(BaseModel):
    classifications: List[SpamClassification]


# =====================
# 2. Create Chain
# =====================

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


# =====================
# 4. Wrapper function for batch messages
# =====================

def classify_batch(messages):
    """
    Process 10 messages in one Gemini API request.
    Returns one classification per original message.
    """

    parser = PydanticOutputParser(
        pydantic_object=BatchSpamClassification
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=gemini_api_key,
        temperature=0
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are ScamGuard, an expert spam detector. "
            "Classify every message independently. "
            "Return exactly one classification for each message. "
            "Maintain the original message order. "
            "Return ONLY valid JSON."
        ),
        ("system", "{format_instructions}"),
        (
            "human",
            "Classify these messages separately:\n{messages}"
        )
    ])

    chain = prompt | llm | parser

    results = []

    chunk_size = 10

    for start in range(0, len(messages), chunk_size):

        chunk = messages[start:start + chunk_size]

        numbered_messages = [
            {
                "message_number": start + i + 1,
                "message": str(msg)
            }
            for i, msg in enumerate(chunk)
        ]

        try:

            outputs = chain.invoke({
                "format_instructions": parser.get_format_instructions(),
                "messages": json.dumps(
                    numbered_messages,
                    ensure_ascii=False
                )
            })

            classifications = outputs.classifications

            if len(classifications) != len(chunk):
                raise ValueError(
                    "Number of classifications does not match input messages."
                )

            for i, (msg, out) in enumerate(
                zip(chunk, classifications), start=start + 1
            ):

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

            for i, msg in enumerate(chunk, start=start + 1):

                results.append({
                    "Message #": i,
                    "Message": msg,
                    "Label": "Error",
                    "Risk Score": "Error",
                    "Reasons": str(e),
                    "Red Flags": "Error",
                    "Suggested Action": "Retry later"
                })

            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                st.error(
                    "Gemini API quota exceeded. "
                    "Please check your API quota and retry later."
                )
                break

    return pd.DataFrame(results)


# =====================
# 5. Streamlit Application
# =====================

st.set_page_config(
    page_title="Spam Detector",
    page_icon="📧"
)

st.title("📧 Spam Detector (Gemini + LangChain)")


tab1, tab2 = st.tabs([
    "Single Message or email",
    "Batch CSV Upload"
])


# =====================
# 6. Single Message Tab
# =====================

with tab1:

    st.markdown(
        "Paste an email or message and detect if it's "
        "**Spam / Not Spam / Uncertain**."
    )

    user_input = st.text_area(
        "Message to classify:",
        height=150
    )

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

                st.write(
                    "**Suggested Action:**",
                    result.suggested_action
                )

                with st.expander("Raw JSON"):
                    st.json(result.model_dump())

            except ValidationError as e:

                st.error(f"Validation failed: {e}")

            except Exception as e:

                st.error(f"Classification failed: {e}")


# =====================
# 7. Batch CSV Upload Tab
# =====================

with tab2:

    st.subheader("Upload a csv file")

    # Uploading the file
    uploaded = st.file_uploader(
        "Upload a csv from the directory",
        type="csv"
    )

    # Read csv on uploading
    if uploaded:

        df = pd.read_csv(uploaded)

        # Check if the data read is empty
        if not df.columns.tolist():

            st.error("Upload a csv with proper information")

        else:

            # If button is clicked
            if st.button(
                "Run Batch Classification",
                key="batch"
            ):

                # Get first column of DataFrame as list
                results_df = classify_batch(
                    df.iloc[:, 0].fillna("").tolist()
                )

                st.dataframe(
                    results_df,
                    use_container_width=True
                )
