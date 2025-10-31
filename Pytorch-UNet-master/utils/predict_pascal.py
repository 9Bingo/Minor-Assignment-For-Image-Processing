import argparse
import torch
import numpy as np
from PIL import Image
from unet import UNet
from utils.data_loading import PascalVOCDataset
import torch.nn.functional as F
import logging 
from torchvision import transforms


def predict_img(net, device, image_path, scale=0.5, out_threshold=0.5):
    net.eval()
    
    # 加载图像
    img = Image.open(image_path)
    img = torch.from_numpy(PascalVOCDataset.preprocess(None, img, scale, is_mask=False))
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)
    
    with torch.no_grad():
        output = net(img)
        
        if net.n_classes > 1:
            probs = F.softmax(output, dim=1)[0]
        else:
            probs = torch.sigmoid(output)[0]
        
        tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img.shape[2], img.shape[3])),
            transforms.ToTensor()
        ])
        
        full_mask = tf(probs.cpu()).squeeze()
    
    if net.n_classes == 1:
        return (full_mask > out_threshold).numpy()
    else:
        return F.one_hot(full_mask.argmax(dim=0), net.n_classes).permute(2, 0, 1).numpy()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict masks from input images')
    parser.add_argument('--model', '-m', default='MODEL.pth', metavar='FILE',
                        help='Specify the file in which the model is stored')
    parser.add_argument('--input', '-i', metavar='INPUT', required=True,
                        help='Filename of input image')
    parser.add_argument('--output', '-o', metavar='OUTPUT',
                        help='Filename of output image')
    parser.add_argument('--viz', '-v', action='store_true',
                        help='Visualize the image as it is processed')
    parser.add_argument('--no-save', '-n', action='store_true', help='Do not save the output mask')
    parser.add_argument('--scale', '-s', type=float, default=0.5,
                        help='Scale factor for the input images')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    net = UNet(n_channels=3, n_classes=21)
    net.to(device=device)
    state_dict = torch.load(args.model, map_location=device)
    
    if 'mask_values' in state_dict:
        mask_values = state_dict.pop('mask_values')
    
    net.load_state_dict(state_dict)
    logging.info(f'Model loaded from {args.model}')
    
    # 预测
    mask = predict_img(net, device, args.input, scale=args.scale)
    
    if not args.no_save:
        result = Image.fromarray((mask * 255).astype(np.uint8))
        result.save(args.output)
        logging.info(f'Mask saved to {args.output}')