# Vast.ai Serverless GPU Inference

Deploy and run AI model inference from Hugging Face on serverless GPUs using Vast.ai.

## Overview

This project provides a complete setup for running AI model inference on Vast.ai's serverless GPU infrastructure. It supports any Hugging Face model and provides a simple API interface for inference.

## Features

- Docker-based deployment for reproducibility
- Support for any Hugging Face model (text generation, image generation, etc.)
- REST API for inference requests
- Automatic GPU detection and utilization
- Easy deployment to Vast.ai
- Cost-effective serverless GPU usage

## Prerequisites

- [Vast.ai account](https://vast.ai/) with credits
- Docker installed locally (for testing)
- Python 3.9+
- Hugging Face account (for some models)

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/vastai-serverless-gpu-inference.git
cd vastai-serverless-gpu-inference
```

### 2. Local Testing (Optional)

Build and test the Docker container locally:

```bash
docker build -t vastai-inference .
docker run -p 8000:8000 -e MODEL_NAME="gpt2" vastai-inference
```

For FinGPT sentiment analysis (requires more GPU memory):

```bash
docker run --gpus all -p 8000:8000 \
  -e MODEL_NAME="sgzsh269/fingpt-sentiment_llama2-13b_merged" \
  vastai-inference
```

Test the API:

```bash
curl -X POST http://localhost:8000/inference \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello, how are you?"}'
```

### 3. Deploy to Vast.ai

#### Option A: Using Vast.ai CLI

1. Install the Vast.ai CLI:
```bash
pip install vastai
```

2. Configure your API key:
```bash
vastai set api-key YOUR_API_KEY
```

3. Search for available GPU instances:
```bash
vastai search offers 'reliability > 0.95 num_gpus=1 gpu_ram>=8 disk_space>=20'
```

4. Create an instance using the provided script:
```bash
# For small models (GPT-2, etc.)
python scripts/deploy_vastai.py --model-name "gpt2" --gpu-ram 8

# For FinGPT-13B (requires 24GB+ GPU)
python scripts/deploy_vastai.py --model-name "sgzsh269/fingpt-sentiment_llama2-13b_merged" --gpu-ram 24
```

#### Option B: Using Vast.ai Web Interface

1. Go to [Vast.ai Console](https://cloud.vast.ai/)
2. Click "Create" to create a new instance
3. Choose a GPU instance:
   - For small models (GPT-2): At least 8GB VRAM
   - For FinGPT-13B: At least 24GB VRAM (RTX 3090, RTX 4090, A5000, etc.)
4. Set the Docker image to your built image or use the Dockerfile
5. Set environment variables:
   - `MODEL_NAME`: Your Hugging Face model (e.g., "sgzsh269/fingpt-sentiment_llama2-13b_merged")
   - `HF_TOKEN`: (Optional) Your Hugging Face token for private models
6. Set the port mapping: `8000:8000`
7. Launch the instance

## Configuration

### Environment Variables

- `MODEL_NAME` (required): Hugging Face model identifier (e.g., "gpt2", "meta-llama/Llama-2-7b-chat-hf")
- `HF_TOKEN` (optional): Hugging Face API token for private models
- `MAX_LENGTH` (optional): Maximum generation length (default: 100)
- `PORT` (optional): API port (default: 8000)

### Supported Model Types

- Text Generation (GPT, LLaMA, Mistral, etc.)
- Financial Sentiment Analysis (FinGPT models)
- Text-to-Image (Stable Diffusion, etc.)
- Image-to-Text (BLIP, etc.)
- Embeddings (Sentence Transformers, etc.)

### Recommended GPU Requirements by Model

| Model | GPU VRAM | Example GPUs |
|-------|----------|--------------|
| GPT-2 | 4-8 GB | GTX 1080, RTX 2060 |
| FinGPT-13B | 24+ GB | RTX 3090, RTX 4090, A5000 |
| LLaMA-7B | 16+ GB | RTX 3080, RTX 4080 |
| LLaMA-13B | 24+ GB | RTX 3090, RTX 4090, A5000 |

## API Documentation

### POST /inference

Generate text or perform inference based on the loaded model.

**Request:**
```json
{
  "prompt": "Your input text",
  "max_length": 100,
  "temperature": 0.7,
  "top_p": 0.9
}
```

**Response:**
```json
{
  "result": "Generated output",
  "model": "gpt2",
  "inference_time": 0.234
}
```

### GET /health

Check if the service is running and the model is loaded.

**Response:**
```json
{
  "status": "healthy",
  "model": "gpt2",
  "device": "cuda"
}
```

### GET /info

Get information about the loaded model and GPU.

**Response:**
```json
{
  "model_name": "gpt2",
  "device": "cuda",
  "gpu_name": "NVIDIA RTX 3090",
  "gpu_memory": "24GB"
}
```

## Cost Optimization

- Choose the right GPU size for your model
- Use spot instances when possible
- Implement auto-shutdown after idle time
- Monitor your usage on Vast.ai dashboard

## Examples

See the [examples](./examples) directory for:
- Text generation with GPT models
- Financial sentiment analysis with FinGPT
- Batch processing scripts
- Client implementation examples

### FinGPT Sentiment Analysis Example

```python
import requests

# Example financial news for sentiment analysis
prompt = """Instruction: What is the sentiment of this news? Please choose an answer from {negative/neutral/positive}.
Input: Apple Inc. reported record quarterly earnings, exceeding analyst expectations with strong iPhone sales and services revenue growth.
Answer: """

response = requests.post(
    "http://localhost:8000/inference",
    json={
        "prompt": prompt,
        "max_length": 20,
        "temperature": 0.1
    }
)

print(response.json()["result"])
```

## Troubleshooting

### Out of Memory Errors

- Use a GPU with more VRAM
- Reduce `max_length` parameter
- Enable model quantization (modify Dockerfile)

### Model Loading Errors

- Verify the model name is correct on Hugging Face
- Check if model requires authentication (set `HF_TOKEN`)
- Ensure sufficient disk space

### Connection Issues

- Verify port 8000 is properly mapped
- Check Vast.ai instance firewall settings
- Ensure instance is running

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License - see LICENSE file for details

## Acknowledgments

- [Vast.ai](https://vast.ai/) for serverless GPU infrastructure
- [Hugging Face](https://huggingface.co/) for model hosting
- [FastAPI](https://fastapi.tiangolo.com/) for the API framework

## Support

For issues and questions:
- Open an issue on GitHub
- Check Vast.ai documentation
- Visit Hugging Face forums for model-specific questions
