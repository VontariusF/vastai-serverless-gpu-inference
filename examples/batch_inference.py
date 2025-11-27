#!/usr/bin/env python3
"""
Example: Batch Inference
Demonstrates how to process multiple prompts efficiently
"""

import requests
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def single_inference(prompt, api_url="http://localhost:8000", **kwargs):
    """Perform a single inference request"""
    endpoint = f"{api_url}/inference"

    payload = {
        "prompt": prompt,
        **kwargs
    }

    response = requests.post(endpoint, json=payload)
    response.raise_for_status()

    return response.json()


def batch_inference_sequential(prompts, api_url="http://localhost:8000", **kwargs):
    """Process prompts sequentially"""
    print("Processing prompts sequentially...")
    start_time = time.time()

    results = []
    for i, prompt in enumerate(prompts, 1):
        print(f"Processing prompt {i}/{len(prompts)}...", end="\r")
        result = single_inference(prompt, api_url, **kwargs)
        results.append(result)

    total_time = time.time() - start_time
    print(f"\nSequential processing completed in {total_time:.2f}s")

    return results


def batch_inference_parallel(prompts, api_url="http://localhost:8000", max_workers=5, **kwargs):
    """Process prompts in parallel"""
    print(f"Processing prompts in parallel (max workers: {max_workers})...")
    start_time = time.time()

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_prompt = {
            executor.submit(single_inference, prompt, api_url, **kwargs): prompt
            for prompt in prompts
        }

        # Collect results as they complete
        for i, future in enumerate(as_completed(future_to_prompt), 1):
            print(f"Completed {i}/{len(prompts)} prompts...", end="\r")
            result = future.result()
            results.append(result)

    total_time = time.time() - start_time
    print(f"\nParallel processing completed in {total_time:.2f}s")

    return results


def save_results(results, output_file="batch_results.json"):
    """Save results to a JSON file"""
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")


def main():
    # Example prompts for batch processing
    prompts = [
        "Explain machine learning in simple terms:",
        "Write a short story about a robot:",
        "What is the capital of France?",
        "Describe the water cycle:",
        "How do you make a cup of coffee?",
        "What is photosynthesis?",
        "Explain quantum computing:",
        "Write a haiku about nature:",
        "What causes earthquakes?",
        "Describe the solar system:",
    ]

    print("=" * 60)
    print("Batch Inference Example")
    print("=" * 60)
    print(f"\nNumber of prompts: {len(prompts)}\n")

    # Process sequentially
    sequential_results = batch_inference_sequential(
        prompts,
        max_length=100,
        temperature=0.7
    )

    print("\n" + "=" * 60)

    # Process in parallel
    parallel_results = batch_inference_parallel(
        prompts,
        max_workers=3,
        max_length=100,
        temperature=0.7
    )

    # Save results
    save_results(parallel_results)

    # Display sample results
    print("\n" + "=" * 60)
    print("Sample Results:")
    print("=" * 60)
    for i, (prompt, result) in enumerate(zip(prompts[:3], parallel_results[:3]), 1):
        print(f"\nExample {i}:")
        print(f"Prompt: {prompt}")
        print(f"Response: {result['result'][:100]}...")
        print(f"Time: {result['inference_time']:.3f}s")


if __name__ == "__main__":
    main()
