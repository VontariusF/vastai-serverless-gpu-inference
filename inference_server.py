"""
Inference Server for Hugging Face Models on Vast.ai
Provides a REST API for model inference with automatic GPU detection
"""

import os
import time
import logging
from typing import Optional, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration from environment variables
MODEL_NAME = os.getenv("MODEL_NAME", "gpt2")
HF_TOKEN = os.getenv("HF_TOKEN", None)
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "100"))
PORT = int(os.getenv("PORT", "8000"))

# Initialize FastAPI app
app = FastAPI(
    title="Vast.ai Serverless GPU Inference",
    description="REST API for Hugging Face model inference",
    version="1.0.0"
)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None
inference_pipeline = None


class InferenceRequest(BaseModel):
    """Request model for inference"""
    prompt: str = Field(..., description="Input text prompt")
    max_length: Optional[int] = Field(MAX_LENGTH, description="Maximum length of generated text")
    temperature: Optional[float] = Field(0.7, description="Sampling temperature")
    top_p: Optional[float] = Field(0.9, description="Nucleus sampling probability")
    top_k: Optional[int] = Field(50, description="Top-k sampling")
    num_return_sequences: Optional[int] = Field(1, description="Number of sequences to return")


class InferenceResponse(BaseModel):
    """Response model for inference"""
    result: Any
    model: str
    inference_time: float


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model: str
    device: str


class InfoResponse(BaseModel):
    """Response model for system info"""
    model_name: str
    device: str
    gpu_name: Optional[str]
    gpu_memory: Optional[str]
    torch_version: str


def load_model():
    """Load the Hugging Face model and tokenizer"""
    global model, tokenizer, device, inference_pipeline

    logger.info(f"Loading model: {MODEL_NAME}")

    # Detect device
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"Using GPU: {gpu_name}")
    else:
        device = "cpu"
        logger.warning("No GPU detected, using CPU")

    try:
        # Load tokenizer
        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            token=HF_TOKEN,
            trust_remote_code=True
        )

        # Set pad token if not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load model
        logger.info("Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            token=HF_TOKEN,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            low_cpu_mem_usage=True
        )

        if device == "cpu":
            model = model.to(device)

        # Create inference pipeline
        inference_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=0 if device == "cuda" else -1
        )

        logger.info("Model loaded successfully!")

    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model()


@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": "Vast.ai Serverless GPU Inference API",
        "model": MODEL_NAME,
        "endpoints": {
            "inference": "/inference",
            "health": "/health",
            "info": "/info",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return HealthResponse(
        status="healthy",
        model=MODEL_NAME,
        device=device
    )


@app.get("/info", response_model=InfoResponse, tags=["General"])
async def get_info():
    """Get system and model information"""
    gpu_name = None
    gpu_memory = None

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"

    return InfoResponse(
        model_name=MODEL_NAME,
        device=device,
        gpu_name=gpu_name,
        gpu_memory=gpu_memory,
        torch_version=torch.__version__
    )


@app.post("/inference", response_model=InferenceResponse, tags=["Inference"])
async def inference(request: InferenceRequest):
    """
    Perform inference on the loaded model

    Args:
        request: InferenceRequest with prompt and generation parameters

    Returns:
        InferenceResponse with generated text and metadata
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        start_time = time.time()

        # Generate text using pipeline
        result = inference_pipeline(
            request.prompt,
            max_length=request.max_length,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            num_return_sequences=request.num_return_sequences,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )

        inference_time = time.time() - start_time

        # Extract generated text
        if request.num_return_sequences == 1:
            output = result[0]["generated_text"]
        else:
            output = [r["generated_text"] for r in result]

        logger.info(f"Inference completed in {inference_time:.3f}s")

        return InferenceResponse(
            result=output,
            model=MODEL_NAME,
            inference_time=inference_time
        )

    except Exception as e:
        logger.error(f"Inference error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate", response_model=InferenceResponse, tags=["Inference"])
async def generate(request: InferenceRequest):
    """Alias for /inference endpoint"""
    return await inference(request)


if __name__ == "__main__":
    logger.info(f"Starting inference server on port {PORT}")
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        log_level="info"
    )
