import os
from PIL import Image
import numpy as np # linear algebra
import torch
from torch.utils.data import Dataset
import albumentations as A

class BiomassDataset(Dataset):
    '''
    custom dataloader shape change: competition image shape(2000x1000)-> (img_left, img_right, targets)

        img_left/img_right: tensor (img_channel,img_size,img_size)
        targets: tensor of shape (5,), the order ensured by config.target_cols
    '''

    def __init__(self, df, transforms, config):
        #config to get the img_dir, image_size, train_target_cols, all_target_cols
        self.df=df
        self.img_dir=config.img_dir
        self.transform = transforms
        self.target_cols=config.target_cols

    def __len__(self):
        return len(self.df)
       
    def __getitem__(self, idx):

        #1. load the image & convert the image object ->numpy array of (1000, 2000, 3)
        img_path = os.path.join(self.img_dir, self.df['image_path'][idx])
        img_0 = Image.open(img_path)
        if img_0.mode != "RGB":
            img_0 = img_0.convert("RGB")
        #convert img object -> numpy array of (1000, 2000, 3)
        image_array = np.array(img_0) #from img to numpy array

        assert image_array.shape == (1000, 2000, 3), f"image shape should be (1000, 2000, 3),but is{image_array.shape}"
        
        #2. split the image into img_left & img_right , (1000, 2000, 3)->(1000, 1000, 3) numpy array 
        img_left_tensor=image_array[:,:image_array.shape[1]//2,:]
        img_right_tensor=image_array[:,image_array.shape[1]//2:,:]
        
        #3. tranform the left&right image, numpy array (1000, 1000, 3)->(img_channel,img_size,img_size)???
        img_left_tensor=(self.transform(image=img_left_tensor))['image']
        img_right_tensor=(self.transform(image=img_right_tensor))['image']
        
        #4. get the targets, tensor of shape (5,), the order ensured by config.target_cols
        #(5,), the batch size is automatically added by dataloader, not within _getitem_ function
        train_target_list=[]
        for col_name in self.target_cols:
            train_target_list.append(self.df.at[idx, col_name])
        #
        train_target_tensor = torch.tensor(train_target_list, dtype=torch.float32)

        
        return img_left_tensor, img_right_tensor, train_target_tensor


def get_train_transforms(config):
    """
    numpy array (1000, 1000, 3)->(img_channel,img_size,img_size)
    """
    return A.Compose([
        # 1. 几何增强（Geometric）
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5), # 自动旋转 90、180 或 270 度。

        A.GaussNoise(p=0.3),  # 高斯噪声模拟图像质量变化
        
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.75
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=20,
            p=0.5
        ),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),  # 对比度限制自适应直方图均衡化
        
        

        # 2. 色彩增强（Photometric）
        A.ColorJitter(
            brightness=0.2, 
            contrast=0.2, 
            saturation=0.2, 
            hue=0.1, 
            p=0.75
        ),

        # 3. 标准化（Normalize）
        # ImageNet的标准mean/std值
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        
        # 4. 压缩图像并转换为张量。
        #（在增强后进行压缩以保证质量）
        A.Resize(config.img_size, config.img_size),
        A.ToTensorV2()
    ])

def get_valid_transforms(config):
    """
    仅对验证集进行标准化和图像压缩（不进行增强）。
    """
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        A.Resize(config.img_size, config.img_size),
        A.ToTensorV2()
    ])