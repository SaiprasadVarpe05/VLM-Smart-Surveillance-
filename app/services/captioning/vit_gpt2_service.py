import cv2
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# Load ViT-GPT2 model for image captioning (lightweight, suitable for low-resource systems)
print("Loading ViT-GPT2 model for captioning...")
model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
feature_extractor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")

# Fix: GPT-2 tokenizer doesn't have a pad token by default
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()
print(f"ViT-GPT2 model loaded on {device}")

def generate_caption(frame: any) -> str:
    """Generate a caption for a frame using ViT-GPT2 model - optimized for speed and accuracy."""
    # Convert OpenCV frame (BGR) to PIL Image (RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    
    try:
        # Extract features using ViT feature extractor
        pixel_values = feature_extractor(images=pil_image, return_tensors="pt").pixel_values.to(device)
        
        with torch.no_grad():
            # Generate caption with ViT-GPT2
            output_ids = model.generate(
                pixel_values,
                max_length=30,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
        
        # Decode the generated tokens
        caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()
        
    except Exception as e:
        logger.error(f"Caption generation error: {e}")
        # Fallback generation
        try:
            pixel_values = feature_extractor(images=pil_image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                output_ids = model.generate(pixel_values, max_length=25)
            caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return caption.strip()
        except Exception as e2:
            logger.error(f"Fallback caption generation error: {e2}")
            return "a scene with activity"

# TODO: Add Qwen2.5-VL integration for improved captioning
