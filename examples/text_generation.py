#!/usr/bin/env python3
"""
Example: Text Generation with GPT Models
Demonstrates how to use the inference API for text generation
"""

import requests
import json
import sys


def generate_text(
    prompt,
    api_url="http://localhost:8000",
    max_length=100,
    temperature=0.7,
    top_p=0.9
):
    """
    Generate text using the inference API

    Args:
        prompt: Input text prompt
        api_url: Base URL of the inference API
        max_length: Maximum length of generated text
        temperature: Sampling temperature
        top_p: Nucleus sampling probability

    Returns:
        Generated text
    """
    endpoint = f"{api_url}/inference"

    payload = {
        "prompt": prompt,
        "max_length": max_length,
        "temperature": temperature,
        "top_p": top_p
    }

    try:
        response = requests.post(endpoint, json=payload)
        response.raise_for_status()

        result = response.json()
        print(f"\nModel: {result['model']}")
        print(f"Inference time: {result['inference_time']:.3f}s")
        print(f"\nGenerated text:\n{result['result']}")

        return result['result']

    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        sys.exit(1)


def main():
    # Example prompts
    prompts = [
        "Once upon a time in a land far away,",
        "The future of artificial intelligence is",
        "In Python, you can create a function by",
    ]

    print("=" * 60)
    print("Text Generation Example")
    print("=" * 60)

    # Check if custom prompt provided
    if len(sys.argv) > 1:
        prompts = [" ".join(sys.argv[1:])]

    # Generate text for each prompt
    for i, prompt in enumerate(prompts, 1):
        print(f"\n\nExample {i}:")
        print(f"Prompt: {prompt}")
        print("-" * 60)
        generate_text(prompt, max_length=150)


if __name__ == "__main__":
    main()
