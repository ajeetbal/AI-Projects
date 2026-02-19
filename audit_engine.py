"""Simple Gemini client for auditing AI Agent concepts."""

import os
import sys

from dotenv import load_dotenv
from google import genai


def load_api_key() -> str:
    """Load the Gemini API key from environment variables."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Please add it to your .env file."
        )
    return api_key


def main() -> None:
    """Send a test prompt to Gemini 2.5 Flash and print the response."""
    client = genai.Client(api_key=load_api_key())

    prompt = "Explain the concept of an AI Agent in one sentence"
    print("Sending prompt to Gemini 2.5 Flash...", end=" ")

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt],
        )
    except Exception as exc:  # pragma: no cover - network interaction
        print("failed")
        raise SystemExit(f"Error calling Gemini API: {exc}") from exc

    print("done\n")
    print("Response:\n")

    text = getattr(response, "text", "")
    if text:
        print(text.strip())
    else:
        print("No text response received from Gemini.")


if __name__ == "__main__":
    try:
        main()
    except EnvironmentError as error:
        sys.exit(str(error))