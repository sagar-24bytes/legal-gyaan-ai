"""
Ollama Structured Output Smoke Test (X-02)

Verifies that the locally installed Ollama model (qwen2.5:7b) can generate
structured output adhering to a Pydantic schema using LangChain's ChatOllama.
"""

import socket
import subprocess
import time
from typing import List
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

MODEL_NAME = "qwen2.5:7b"


def is_ollama_running(host: str = "127.0.0.1", port: int = 11434) -> bool:
    """Checks if Ollama service is reachable on local port 11434."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def ensure_ollama_running():
    """Ensures Ollama server is running locally, starting 'ollama serve' if needed."""
    if is_ollama_running():
        print("Ollama service is currently running on http://127.0.0.1:11434.")
        return None

    print("Ollama service is not running. Starting 'ollama serve' in background...")
    proc = subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(15):
        time.sleep(1)
        if is_ollama_running():
            print("Local Ollama server started successfully on http://127.0.0.1:11434!")
            return proc

    raise RuntimeError(
        "Failed to connect to Ollama server at http://127.0.0.1:11434. "
        "Please ensure Ollama is installed and run 'ollama serve' manually."
    )


class LegalAnswer(BaseModel):
    """Structured legal answer format for Legal Gyaan AI."""
    answer: str = Field(
        ...,
        description="A concise and accurate answer based strictly on the provided legal text."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score in the answer, strictly between 0.0 and 1.0."
    )
    sources: List[str] = Field(
        default_factory=list,
        description="List of document or clause names referenced in the answer."
    )
    abstained: bool = Field(
        ...,
        description="True if the model abstains due to insufficient information, False otherwise."
    )


def run_ollama_structured_output_smoke_test():
    print("=" * 60)
    print("Ollama Structured Output Smoke Test")
    print("=" * 60)
    print()

    # Step 1: Ensure Ollama server is accessible
    ensure_ollama_running()
    print()

    # Step 2: Initialize ChatOllama with qwen2.5:7b
    print(f"Initializing ChatOllama with model: '{MODEL_NAME}' (temperature: 0.0)...")
    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0.0,
    )
    print("ChatOllama initialized successfully!")
    print()

    # Step 3: Configure structured output with LegalAnswer Pydantic schema
    print("Configuring structured output with LegalAnswer Pydantic schema...")
    structured_llm = llm.with_structured_output(LegalAnswer, method="json_schema")
    print("Structured LLM pipeline created successfully!")
    print()

    # Step 4: Define prompt
    prompt = (
        "Context: A rental agreement states that a tenant must provide 30 days' notice "
        "before terminating the agreement.\n\n"
        "Question: Explain the notice period for terminating the rental agreement.\n\n"
        "Instructions: Answer based strictly and only on the supplied context. "
        "Provide a concise answer, a confidence score between 0.0 and 1.0, "
        "the source name ('rental agreement'), and set abstained to false."
    )

    print("Sending prompt to Ollama model...")
    print(f"Prompt:\n{prompt}")
    print()

    result = structured_llm.invoke(prompt)

    print("Response received from Ollama!")
    print()
    print("--- Structured Output ---")
    print(f"Type:       {type(result).__name__}")
    print(f"Answer:     {result.answer}")
    print(f"Confidence: {result.confidence}")
    print(f"Sources:    {result.sources}")
    print(f"Abstained:  {result.abstained}")
    print("-------------------------")
    print()

    print("Validating structured output...")

    # 1. Verify output is an instance of LegalAnswer
    assert isinstance(result, LegalAnswer), (
        f"Expected result to be instance of LegalAnswer, got {type(result)}"
    )

    # 2. Verify answer is a non-empty string
    assert isinstance(result.answer, str) and len(result.answer.strip()) > 0, (
        f"Expected non-empty string for answer, got: '{result.answer}'"
    )

    # 3. Verify confidence is between 0.0 and 1.0
    assert isinstance(result.confidence, (int, float)), (
        f"Expected numeric confidence, got {type(result.confidence)}"
    )
    assert 0.0 <= result.confidence <= 1.0, (
        f"Confidence must be between 0.0 and 1.0, got: {result.confidence}"
    )

    # 4. Verify sources is a list
    assert isinstance(result.sources, list), (
        f"Expected sources to be a list, got {type(result.sources)}"
    )

    # 5. Verify abstained is a boolean and False
    assert isinstance(result.abstained, bool), (
        f"Expected abstained to be a boolean, got {type(result.abstained)}"
    )
    assert result.abstained is False, (
        f"Expected abstained to be False, got {result.abstained}"
    )

    # 6. Verify answer correctly identifies the 30-day notice period
    assert "30" in result.answer or "thirty" in result.answer.lower(), (
        f"Expected answer to mention 30-day notice period, got: '{result.answer}'"
    )

    print("All validations passed successfully!")
    print()
    print("All Ollama structured output tests passed!")


if __name__ == "__main__":
    run_ollama_structured_output_smoke_test()
