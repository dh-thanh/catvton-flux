from PIL import Image
import torch
import numpy as np
import sys
sys.path.append('/SSD1/workspace/Tryonic-AI/projects/catvton-flux/')
from mask_utils.utils_mask import get_mask_location
from preprocess.humanparsing.run_parsing import Parsing
from preprocess.dwpose import DWposeDetector
from tqdm import tqdm
from glob import glob
model_root = "/workspace/Try-on-Product/huggingface_models/FitDiT"
parsing_model = Parsing(model_root=model_root, device='cpu')
dwprocessor = DWposeDetector(model_root=model_root, device='cpu')
def resize_image(img, target_size=768):
    width, height = img.size
    
    if width < height:
        scale = target_size / width
    else:
        scale = target_size / height
    
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    
    resized_img = img.resize((new_width, new_height), Image.LANCZOS)
    
    return resized_img
def generate_mask(vton_img, category, offset_top, offset_bottom, offset_left, offset_right):
    with torch.inference_mode():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if isinstance(vton_img, str):
            vton_img = Image.open(vton_img)
        vton_img_det = resize_image(vton_img)
        pose_image, keypoints, _, candidate = dwprocessor(np.array(vton_img_det)[:,:,::-1])
        candidate[candidate<0]=0
        candidate = candidate[0]

        candidate[:, 0]*=vton_img_det.width
        candidate[:, 1]*=vton_img_det.height

        pose_image = pose_image[:,:,::-1] #rgb
        pose_image = Image.fromarray(pose_image)
        model_parse, _ = parsing_model(vton_img_det)

        mask, mask_gray, shoe_mask = get_mask_location(category, model_parse, \
                                    candidate, model_parse.width, model_parse.height, \
                                    offset_top, offset_bottom, offset_left, offset_right)
        mask = mask.resize(vton_img.size)
        # inpaint_img = np.array(vton_img)*(1-np.array(mask)[:,:,None]/255)
        end.record()
        torch.cuda.synchronize()
        print(f"Mask generation time: {start.elapsed_time(end)} ms")
        return mask
    
if __name__ == "__main__":
    person_image = "/workspace/Try-on-Product/projects/FitDiT/model.jpg"
    category ="Upper-body"
    offset_top = 0
    offset_bottom = 0
    offset_left = 0
    offset_right = 0
    img_file_paths = glob("/SSD1/workspace/Tryonic-AI/datasets/zalando-hd-resized/train/image/*.jpg")
    for img_file_path in tqdm(img_file_paths):
        person_image = img_file_path
        mask = generate_mask(person_image, category, offset_top, offset_bottom, offset_left, offset_right)
        mask_path = img_file_path.replace("/image/","/rectangle-agnostic-mask/").replace(".jpg","_mask.png")
        mask.save(mask_path)