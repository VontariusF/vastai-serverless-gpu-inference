#!/usr/bin/env python3
"""
Simple client for the inference API
Provides a reusable class for interacting with the API
"""

import requests
from typing import Optional, Dict, Any, List


class InferenceClient:
    """Client for interacting with the Vast.ai inference API"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize the client

        Args:
            base_url: Base URL of the inference API
        """
        self.base_url = base_url.rstrip("/")

    def health_check(self) -> Dict[str, Any]:
        """
        Check if the API is healthy

        Returns:
            Health status information
        """
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

    def get_info(self) -> Dict[str, Any]:
        """
        Get information about the server

        Returns:
            Server and model information
        """
        response = requests.get(f"{self.base_url}/info")
        response.raise_for_status()
        return response.json()

    def generate(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        num_return_sequences: int = 1
    ) -> Dict[str, Any]:
        """
        Generate text from a prompt

        Args:
            prompt: Input text prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature (higher = more random)
            top_p: Nucleus sampling probability
            top_k: Top-k sampling
            num_return_sequences: Number of sequences to generate

        Returns:
            Generated text and metadata
        """
        payload = {
            "prompt": prompt,
            "max_length": max_length,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "num_return_sequences": num_return_sequences
        }

        response = requests.post(f"{self.base_url}/inference", json=payload)
        response.raise_for_status()
        return response.json()

    def batch_generate(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Generate text for multiple prompts

        Args:
            prompts: List of input prompts
            **kwargs: Additional arguments passed to generate()

        Returns:
            List of generation results
        """
        results = []
        for prompt in prompts:
            result = self.generate(prompt, **kwargs)
            results.append(result)
        return results


def main():
    """Example usage of the InferenceClient"""
    # Initialize client
    client = InferenceClient("http://localhost:8000")

    print("=" * 60)
    print("Inference Client Example")
    print("=" * 60)

    # Check health
    print("\n1. Checking API health...")
    health = client.health_check()
    print(f"   Status: {health['status']}")
    print(f"   Model: {health['model']}")
    print(f"   Device: {health['device']}")

    # Get server info
    print("\n2. Getting server information...")
    info = client.get_info()
    print(f"   Model: {info['model_name']}")
    print(f"   Device: {info['device']}")
    if info.get('gpu_name'):
        print(f"   GPU: {info['gpu_name']}")
        print(f"   GPU Memory: {info['gpu_memory']}")

    # Generate text
    print("\n3. Generating text...")
    result = client.generate(
        prompt="The future of AI is",
        max_length=100,
        temperature=0.8
    )
    print(f"   Inference time: {result['inference_time']:.3f}s")
    print(f"   Generated text:\n   {result['result']}")

    # Generate multiple sequences
    print("\n4. Generating multiple sequences...")
    result = client.generate(
        prompt="Once upon a time",
        max_length=50,
        num_return_sequences=3,
        temperature=0.9
    )
    print(f"   Generated {len(result['result'])} sequences:")
    for i, text in enumerate(result['result'], 1):
        print(f"\n   Sequence {i}:")
        print(f"   {text}")

    # Batch generation
    print("\n5. Batch generation...")
    prompts = [
        "Python is",
        "Machine learning is",
        "The best way to learn coding is"
    ]
    results = client.batch_generate(prompts, max_length=50)
    for prompt, result in zip(prompts, results):
        print(f"\n   Prompt: {prompt}")
        print(f"   Response: {result['result'][:80]}...")


if __name__ == "__main__":
    main()
