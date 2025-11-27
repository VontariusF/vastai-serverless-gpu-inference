# Examples

This directory contains example scripts demonstrating how to use the Vast.ai Serverless GPU Inference API.

## Prerequisites

Before running the examples, make sure:
1. The inference server is running (locally or on Vast.ai)
2. You have the required dependencies: `pip install requests`

## Available Examples

### 1. Text Generation ([text_generation.py](text_generation.py))

Basic text generation with GPT models.

```bash
python examples/text_generation.py
```

Or with a custom prompt:
```bash
python examples/text_generation.py "Your custom prompt here"
```

### 2. Financial Sentiment Analysis ([fingpt_sentiment.py](fingpt_sentiment.py))

Analyze sentiment of financial news using FinGPT models.

**Requirements:**
- Model: `sgzsh269/fingpt-sentiment_llama2-13b_merged`
- GPU: 24GB+ VRAM recommended

```bash
python examples/fingpt_sentiment.py
```

Or analyze custom news:
```bash
python examples/fingpt_sentiment.py "Tesla stock surged 15% after announcing record deliveries"
```

**Example Output:**
```
1. Apple Reports Record Earnings
   Apple Inc. reported record quarterly earnings...
   --------------------------------------------------------------------------------
   Sentiment: POSITIVE
   Inference time: 0.234s
```

### 3. Batch Inference ([batch_inference.py](batch_inference.py))

Process multiple prompts efficiently with parallel processing.

```bash
python examples/batch_inference.py
```

Demonstrates:
- Sequential processing
- Parallel processing with ThreadPoolExecutor
- Performance comparison
- Saving results to JSON

### 4. Reusable Client ([client.py](client.py))

A reusable client class for integrating the API into your own applications.

```bash
python examples/client.py
```

Features:
- Health checks
- Server information retrieval
- Single and batch text generation
- Multiple sequence generation

## Using with Different Models

### FinGPT Sentiment Model

Start the server with FinGPT:
```bash
docker run --gpus all -p 8000:8000 \
  -e MODEL_NAME="sgzsh269/fingpt-sentiment_llama2-13b_merged" \
  vastai-inference
```

Run sentiment analysis:
```bash
python examples/fingpt_sentiment.py
```

### Standard Text Generation Models

Start the server with GPT-2:
```bash
docker run -p 8000:8000 -e MODEL_NAME="gpt2" vastai-inference
```

Run text generation:
```bash
python examples/text_generation.py
```

## API Endpoints Used

All examples use these endpoints:

- `GET /health` - Check server status
- `GET /info` - Get model and GPU information
- `POST /inference` - Generate text/perform inference

## Customizing Examples

### Change API URL

All examples accept the API URL as a parameter. To connect to a remote Vast.ai instance:

```python
from client import InferenceClient

client = InferenceClient("http://your-vastai-instance-ip:8000")
```

### Adjust Generation Parameters

Most examples support these parameters:
- `max_length`: Maximum tokens to generate
- `temperature`: Sampling temperature (0.0-2.0)
- `top_p`: Nucleus sampling threshold
- `top_k`: Top-k sampling

Example:
```python
result = client.generate(
    prompt="Your prompt",
    max_length=200,
    temperature=0.9,
    top_p=0.95
)
```

## Troubleshooting

### Connection Refused

- Ensure the server is running
- Check the API URL is correct
- Verify port 8000 is accessible

### Slow Inference

- Use a GPU instance (not CPU)
- Reduce `max_length`
- Increase `temperature` slightly

### Out of Memory

- Use a GPU with more VRAM
- Reduce `max_length`
- Use a smaller model

## Learn More

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [FinGPT Models](https://huggingface.co/FinGPT)
