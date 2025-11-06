from PIL import Image
import torch
import numpy as np
import sys
import torchvision.transforms as T
sys.path.append('/SSD1/workspace/Tryonic-AI/projects/catvton-flux/')
from mask_utils.utils_mask import get_mask_location
from mask_utils.isnet import ISNetDIS
from preprocess.humanparsing.run_parsing import Parsing
from preprocess.dwpose import DWposeDetector
from tqdm import tqdm
from glob import glob
import os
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
def generate_mask(vton_img, category, offset_top, offset_bottom, offset_left, offset_right, hw_ratio=None):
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
                                    offset_top, offset_bottom, offset_left, offset_right, hw_ratio)
        mask = mask.resize(vton_img.size)
        inpaint_img = np.array(vton_img)*(1-np.array(mask)[:,:,None]/255)
        end.record()
        torch.cuda.synchronize()
        # print(f"Mask generation time: {start.elapsed_time(end)} ms")
        return mask
def gen_cloth_mask(garm_img):
    isnet = ISNetDIS().to('cuda:2')
    isnet.load_state_dict(torch.load("/SSD1/workspace/Tryonic-AI/deploys/try-on-ec/ckpts/isnet-general-use.pth", map_location='cpu'))
    isnet.eval()
    device = torch.device('cuda:2')

    # Đảm bảo ảnh là RGB
    if garm_img.mode != 'RGB':
        garm_img = garm_img.convert('RGB')

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    cloth = transform(garm_img).unsqueeze(0).to(device)  # [-1,1]    
    rmbg_input = cloth / 2  # [-0.5, 0.5]

    with torch.no_grad():
        cloth_mask_results = isnet(rmbg_input)
        cloth_mask = cloth_mask_results[0][0]
        ma = torch.max(cloth_mask)
        mi = torch.min(cloth_mask)
        cloth_mask = (cloth_mask-mi)/(ma-mi)
    
    return cloth_mask
if __name__ == "__main__":
    # person_image = "/workspace/Try-on-Product/projects/FitDiT/model.jpg"
    category ="Lower-body"
    offset_top = 0
    offset_bottom = 0
    offset_left = 0
    offset_right = 0
    img_file_paths = glob("/SSD1/workspace/Tryonic-AI/datasets/dresscode/lower_body/images/*_0.jpg")
    for img_file_path in tqdm(img_file_paths):
        # img_file_path = "/SSD1/workspace/Tryonic-AI/datasets/dresscode/upper_body/images/010560_0.jpg"
        garm_file_path = img_file_path.replace("_0.jpg","_1.jpg")
        person_image = img_file_path
        mask_path = img_file_path.replace("/images/","/rectangle-agnostic-mask-no-ignore/").replace(".jpg","_mask.png")
        if os.path.exists(mask_path):
            # continue
            print(f"Mask already exists for {mask_path}, skipping...")
        # try:
        garm_img = Image.open(garm_file_path).convert("RGB")
        # cloth_mask = gen_cloth_mask(garm_img)
        # # cloth_mask = cloth_mask.to(torch.int8)
        # ys, xs = torch.where(cloth_mask.squeeze().squeeze() > 0.5)
        # x_min, x_max = xs.min().item(), xs.max().item()
        # y_min, y_max = ys.min().item(), ys.max().item()
        # bbox = (x_min, y_min, x_max, y_max)
        # width = x_max - x_min
        # height = y_max - y_min
        # hw_ratio = height/width
        mask = generate_mask(person_image, category, offset_top, offset_bottom, offset_left, offset_right)
        # except Exception as e:
        #     print(f"Error processing {img_file_path}: {e}")
            # continue
        # mask_path = img_file_path.replace("/SSD1/workspace/Tryonic-AI/datasets/dresscode/upper_body/","mask_utils/").replace(".jpg","_mask.png")
        mask.save(mask_path)