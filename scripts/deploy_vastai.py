#!/usr/bin/env python3
"""
Deployment script for Vast.ai
Automates the process of finding and launching GPU instances
"""

import argparse
import subprocess
import json
import sys
import time


def run_command(cmd, capture_output=True):
    """Run a shell command and return the output"""
    try:
        if capture_output:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()
        else:
            subprocess.run(cmd, shell=True, check=True)
            return None
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {cmd}")
        print(f"Error: {e.stderr if capture_output else str(e)}")
        sys.exit(1)


def search_instances(gpu_ram=8, max_price=0.5, reliability=0.95):
    """Search for available GPU instances"""
    print(f"Searching for instances with >= {gpu_ram}GB GPU RAM...")

    search_query = (
        f"reliability > {reliability} "
        f"num_gpus=1 "
        f"gpu_ram>={gpu_ram} "
        f"dph < {max_price} "
        f"disk_space>=20"
    )

    cmd = f'vastai search offers "{search_query}"'
    output = run_command(cmd)

    print("\nAvailable instances:")
    print(output)
    return output


def create_instance(instance_id, model_name, hf_token=None, image="pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime"):
    """Create a new Vast.ai instance"""
    print(f"\nCreating instance {instance_id} with model {model_name}...")

    env_vars = f"-e MODEL_NAME={model_name} -e PORT=8000"
    if hf_token:
        env_vars += f" -e HF_TOKEN={hf_token}"

    cmd = (
        f'vastai create instance {instance_id} '
        f'--image {image} '
        f'{env_vars} '
        f'--disk 20 '
        f'--args "bash -c \'pip install -r requirements.txt && python3 inference_server.py\'"'
    )

    output = run_command(cmd)
    print(f"Instance created: {output}")
    return output


def list_instances():
    """List all running instances"""
    print("\nListing your instances...")
    cmd = "vastai show instances"
    output = run_command(cmd, capture_output=False)
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Deploy inference server to Vast.ai"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="sgzsh269/fingpt-sentiment_llama2-13b_merged",
        help="Hugging Face model name (default: sgzsh269/fingpt-sentiment_llama2-13b_merged)"
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face API token for private models"
    )
    parser.add_argument(
        "--gpu-ram",
        type=int,
        default=24,
        help="Minimum GPU RAM in GB (default: 24 for FinGPT-13B)"
    )
    parser.add_argument(
        "--max-price",
        type=float,
        default=0.5,
        help="Maximum price per hour in USD (default: 0.5)"
    )
    parser.add_argument(
        "--reliability",
        type=float,
        default=0.95,
        help="Minimum host reliability score (default: 0.95)"
    )
    parser.add_argument(
        "--instance-id",
        type=str,
        default=None,
        help="Specific instance ID to create (if known)"
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Only search for instances, don't create"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Vast.ai Deployment Script")
    print("=" * 60)

    # Check if vastai CLI is installed
    try:
        run_command("vastai --version")
    except:
        print("Error: vastai CLI not found. Install it with: pip install vastai")
        sys.exit(1)

    # Search for instances
    search_instances(args.gpu_ram, args.max_price, args.reliability)

    if args.list_only:
        print("\nSearch complete. Use --instance-id to create an instance.")
        sys.exit(0)

    # Create instance if ID provided
    if args.instance_id:
        create_instance(args.instance_id, args.model_name, args.hf_token)
        print("\nWaiting for instance to start...")
        time.sleep(5)
        list_instances()
        print("\nDeployment complete!")
        print("Use 'vastai ssh <instance_id>' to connect to your instance")
    else:
        print("\nTo create an instance, run this script again with --instance-id <ID>")
        print("Choose an instance ID from the search results above")


if __name__ == "__main__":
    main()
