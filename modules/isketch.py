# modules/isketch.py
"""
isketch.py

Sketch-to-render helper for Apple GenAI Playground.

Primary function:
    generate_render(image: PIL.Image, prompt: str = DEFAULT_PROMPT, strength: float = 0.7, ...)
        -> returns a PIL.Image (the generated render)

Features:
- Uses diffusers' StableDiffusionImg2ImgPipeline when available (recommended for sketch -> render).
- Automatically detects CUDA; uses float16 on GPU for speed & memory efficiency.
- Falls back to CPU-mode (float32) if GPU not available (much slower).
- Resizes/normalizes input images to a recommended size (512x512) while preserving aspect ratio.
- Tries to run a safety checker (if provided by the pipeline) and returns an informational tuple or raises on disallowed content depending on your policy needs.
- Includes a simple CLI/test harness for local development.

Notes:
- Installing dependencies:
    pip install diffusers[torch] accelerate transformers safetensors
  and a matching torch version for your CUDA (e.g. torch with CUDA 11.8 or CPU-only).
- Model choice: default uses "runwayml/stable-diffusion-v1-5". Replace with your internal/approved model as required.
- For best results with sketches, tune `strength` (0.5-0.85) and `guidance_scale` (6.0-9.0).
- Ensure licensing & usage rights for model you use in production.
"""

from typing import Optional, Tuple
import os
import io
import logging

from PIL import Image, ImageOps

logger = logging.getLogger("apple-genai.isketch")
logger.setLevel(logging.INFO)

# Default model and prompt
DEFAULT_MODEL_ID = os.getenv("ISKETCH_MODEL", "runwayml/stable-diffusion-v1-5")
DEFAULT_PROMPT = os.getenv("ISKETCH_PROMPT", "Apple-style minimalist product render, photorealistic, studio lighting, clean background")

# Recommended size for SD img2img pipelines
TARGET_SIZE = (512, 512)


def _detect_device():
    """
    Detect if CUDA is available and return (device_str, torch_dtype)
    """
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("CUDA available - using GPU with float16 (if supported).")
            return "cuda", torch.float16
        else:
            logger.info("CUDA not available - falling back to CPU (float32).")
            return "cpu", torch.float32
    except Exception as e:
        logger.warning(f"torch not available or failed to import: {e}. Defaulting to CPU float32.")
        return "cpu", None


def _resize_and_center(image: Image.Image, target: Tuple[int, int] = TARGET_SIZE) -> Image.Image:
    """
    Resize the image to fit within target size preserving aspect ratio,
    then center-crop or pad to exact target size. Returns an RGB image.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    # Fit into target keeping aspect ratio
    image.thumbnail(target, Image.LANCZOS)
    # Create background and paste centered
    bg = Image.new("RGB", target, (255, 255, 255))
    x = (target[0] - image.width) // 2
    y = (target[1] - image.height) // 2
    bg.paste(image, (x, y))
    return bg


def _load_img2img_pipeline(model_id: str, device: str, torch_dtype):
    """
    Try to load StableDiffusionImg2ImgPipeline from diffusers.
    Returns pipeline or None on failure.
    """
    try:
        from diffusers import StableDiffusionImg2ImgPipeline
        import torch

        # Use safe object to silence possible local cache warnings
        # Prefer auth_token if using private models: revision/torch_dtype as needed
        kwargs = {}
        if torch_dtype and device == "cuda":
            kwargs["torch_dtype"] = torch_dtype

        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id, **kwargs)
        # Move pipeline to device
        pipe = pipe.to(device)
        # Enable xformers or attention slicing if available to save memory (optional)
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
        # Try enable xformers if available (speeds up inference on some setups)
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
        logger.info(f"Loaded Img2Img pipeline from model: {model_id} on {device}")
        return pipe
    except Exception as e:
        logger.warning(f"Could not load StableDiffusionImg2ImgPipeline: {e}")
        return None


def _safety_check(pipe, images):
    """
    If the pipeline exposes a safety_checker, run it and return a list of booleans
    indicating whether each image passed safety (True) or flagged (False).
    If no safety checker available, return None.
    """
    try:
        # many diffusers pipelines expose .safety_checker
        safety = getattr(pipe, "safety_checker", None)
        feature_extractor = getattr(pipe, "feature_extractor", None)
        if safety is None or feature_extractor is None:
            logger.info("No safety_checker available on pipeline.")
            return None
        # Convert images to expected input (PIL -> numpy)
        import numpy as np
        arrs = [np.array(img)[:, :, :3] for img in images]  # ensure RGB
        safety_inputs = feature_extractor(arrs, return_tensors="np")
        # Run safety checker
        checked_images, has_nsfw_concept = safety(images=arrs, clip_input=safety_inputs.pixel_values)
        # has_nsfw_concept is typically a list of booleans (True if NSFW)
        # Convert to "passed" = not nsfw
        passed = [not bool(x) for x in has_nsfw_concept]
        return passed
    except Exception as e:
        logger.warning(f"Safety checker failed or not compatible: {e}")
        return None


def generate_render(
    image: Optional[Image.Image],
    prompt: Optional[str] = None,
    model_id: Optional[str] = None,
    strength: float = 0.7,
    guidance_scale: float = 7.5,
    num_inference_steps: int = 25,
) -> Tuple[Image.Image, Optional[str]]:
    """
    Generate a render from an input sketch image.

    Args:
        image: PIL.Image or None -> if None, a placeholder blank image is used.
        prompt: Optional prompt override (default DEFAULT_PROMPT)
        model_id: Optional model id override (default DEFAULT_MODEL_ID)
        strength: img2img strength (0.0 - 1.0). Lower = keep more of original.
        guidance_scale: CLIP guidance scale
        num_inference_steps: denoising steps (higher -> better quality/slower)

    Returns:
        (result_image: PIL.Image, info_msg: Optional[str])
        info_msg may contain warnings (e.g. safety flags) or None.
    """
    prompt = prompt or DEFAULT_PROMPT
    model_id = model_id or DEFAULT_MODEL_ID

    # Normalize input image
    if image is None:
        image = Image.new("RGB", TARGET_SIZE, (255, 255, 255))
    img_in = _resize_and_center(image, TARGET_SIZE)

    device, torch_dtype = _detect_device()

    # Try loading img2img pipeline
    pipe = _load_img2img_pipeline(model_id, device, torch_dtype)

    if pipe is None:
        # If we can't load img2img, attempt to return a stylized placeholder (fast)
        logger.warning("Img2Img pipeline unavailable. Returning a processed placeholder.")
        try:
            # Simple enhancement: autocontrast + border to simulate a 'render'
            result = ImageOps.autocontrast(img_in, cutoff=2)
            result = ImageOps.expand(result, border=12, fill=(255, 255, 255))
            return result, "Warning: Img2Img pipeline not available; returned stylized placeholder."
        except Exception as e:
            logger.exception("Placeholder generation failed.")
            return img_in, "Error: pipeline and placeholder failed."

    # Run safety check on prompt (optional) - not implemented here, but we do post-generation safety check if available
    info_msg = None

    try:
        # If the pipeline supports a text encoder/attention in half-precision and device is cuda, use float16 for speed
        # Run the img2img generation
        logger.info("Running img2img generation (this may be slow on CPU).")
        # The pipeline typically expects PIL.Image for image parameter
        result = pipe(
            prompt=prompt,
            image=img_in,
            strength=strength,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
        )
        # result.images is typically a list of PIL images
        out_images = getattr(result, "images", None) or result
        if isinstance(out_images, list) and len(out_images) > 0:
            out_img = out_images[0]
        elif hasattr(result, "images"):
            out_img = result.images[0]
        else:
            # fallback: try to coerce
            out_img = out_images

        # Post-generation safety check (if available)
        passed_list = _safety_check(pipe, [out_img])
        if passed_list is not None and len(passed_list) > 0 and not passed_list[0]:
            info_msg = "Warning: Safety checker flagged this image as potentially NSFW. Review before use."
            logger.warning(info_msg)
        return out_img, info_msg
    except Exception as e:
        logger.exception(f"Img2Img generation failed: {e}")
        # Fallback to a simple stylized placeholder
        try:
            result = ImageOps.autocontrast(img_in, cutoff=2)
            result = ImageOps.expand(result, border=12, fill=(255, 255, 255))
            return result, f"Error during generation: {e}. Returned stylized placeholder."
        except Exception:
            return img_in, f"Generation error: {e}"


# Minimal compatibility wrapper for older code expecting generate_render_stub(image)
def generate_render_stub(image: Optional[Image.Image]) -> Image.Image:
    """
    Backwards-compatible stub used by the earlier app versions.
    Returns the generated image (ignores info message).
    """
    img, info = generate_render(image)
    # If info exists, optionally draw a small watermark / note (omitted here)
    return img


# CLI / quick test harness
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) > 1:
        # Accept a path to an input image
        in_path = sys.argv[1]
        out_path = sys.argv[2] if len(sys.argv) > 2 else "isketch_out.png"
        try:
            src = Image.open(in_path)
            out_img, info = generate_render(src)
            out_img.save(out_path)
            print(f"Saved render to {out_path}. Info: {info}")
        except Exception as e:
            print(f"Failed to generate render: {e}")
    else:
        print("Usage: python modules/isketch.py <input_image> [output_path]")
        print("Example: python modules/isketch.py sketch.png render.png")
