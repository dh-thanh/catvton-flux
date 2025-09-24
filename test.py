import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
from diffusers import logging
from transformers import AutoTokenizer
from PIL import Image

# reduce logging
logging.set_verbosity_error()

# load the model
model_id = "dattuvirkar/sketch-to-image"

pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    safety_checker=None,    # if you want
    revision="main",
    use_safetensors=True,
)

pipe = pipe.to("cuda")  # or to("cpu") if no GPU (slower!)

# Load tokenizer (if needed for prompt condition)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Load your sketch image
sketch_path = "bo-cong-so-nu-3-ao.png"
sketch = Image.open(sketch_path).convert("RGB")

# Preprocess: depending on model, resize / normalize
# For example:
sketch = sketch.resize((512, 512))  # or whatever size the model expects

# Your prompt (optional; try something describing the cloth)
prompt = "Convert this sketch into real life version, follow exact structure"
negative_prompt = "blurry, distorted, cartoonish"

# Run inference
with torch.autocast("cuda"):
    output = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=sketch,
        strength=0.5,     # how much to change from sketch (adjustable)
        guidance_scale=1, # creativity vs faithfulness
        num_inference_steps=50,
    )

result_image = output.images[0]
result_image.save("sketch_to_realistic.png")