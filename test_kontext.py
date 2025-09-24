import torch
from PIL import Image
import numpy as np

import torch
from diffusers import FluxKontextPipeline
from diffusers.utils import load_image

pipe = FluxKontextPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16)
pipe.to("cuda")

# ========== 1. Setup base + LoRA ==========

# Base model: FLUX-Kontext
base_model_id = "black-forest-labs/FLUX.1-Kontext-dev"  

# LoRA adapter
lora_id = "xuminglong/kontext-tryon7"  # assuming it's hosted in diffusers-compatible format

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model → you may need a specialized pipeline that supports context images
pipe = StableDiffusionPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    safety_checker=None,  # optional
    revision="fp16"       # if that version exists
).to(device)

# Load LoRA into UNet (and possibly text encoder if used)
try:
    pipe.unet.load_attn_procs(lora_id)
except Exception as e:
    print("Error loading LoRA:", e)
    # alternative merging or manual injection may be required

# ========== 2. Preprocess inputs ==========

# Person image (模特)
person_img = Image.open("person.jpg").convert("RGB")
# Clothing image (衣服), ideally flat design
cloth_img = Image.open("clothing.png").convert("RGB")

# optional: create mask for cloth, or use background removal if workflow does that
# (if you have a mask, load it similarly)
# e.g. mask = Image.open("cloth_mask.png").convert("L")

# Resize / crop clothing to match some expected size/aspect
# From workflow: clothing region is extracted, resized to (usually 1024) by aspect ratio
target_size = (512, 512)  # or (1024,1024) depending on model
cloth_img = cloth_img.resize(target_size, resample=Image.LANCZOS)

# ========== 3. Prompt handling ==========

positive_prompt = "Person wearing [clothing_description], photorealistic, natural lighting"
negative_prompt = "lowres, deformed, watermark, bad anatomy"

seed = 246237330629024  # from workflow's seed node
generator = torch.Generator(device=device).manual_seed(seed)

# ========== 4. Inference ==========

# If FLUX-Kontext supports image + context, might pass cloth as context
# If not supported, could use cloth_img as “init_image” or via controlnet

# Example (if context image is directly fed):
output = pipe(
    prompt=positive_prompt,
    negative_prompt=negative_prompt,
    image=person_img,         # context: the person / base image
    reference=cloth_img,       # custom argument: context cloth image (if pipeline supports "reference" or "source_image")
    guidance_scale=7.5,
    num_inference_steps=25,
    generator=generator,
    height=512,
    width=512
)

result = output.images[0]
result.save("tryon_result.png")
print("Done, saved result.")