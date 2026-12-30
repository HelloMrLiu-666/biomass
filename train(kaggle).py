

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm  
import cv2  
import matplotlib.pyplot as plt
import torch.optim as optim
from tqdm import tqdm
import time
import gc
import yaml
import argparse
import os
import random
import torch.distributed as dist
import shutil
from albumentations import (
    Compose, 
    Resize, 
    Normalize,
    HorizontalFlip, 
    VerticalFlip,
    RandomRotate90,  # Chỉ xoay 90, 180, 270
    ColorJitter
)

from accelerate import Accelerator  # ✅ accelerate
from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
import math

def seed_everything(seed=None):
    '''
    固定seed
    :param seed: int, 随机种子
    '''
    max_seed_value = np.iinfo(np.uint32).max
    min_seed_value = np.iinfo(np.uint32).min

    if (seed is None) or not (min_seed_value <= seed <= max_seed_value):
        seed = random.randint(np.iinfo(np.uint32).min, np.iinfo(np.uint32).max)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return seed


TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
LOSS_WEIGHTS = {
    'green_loss': 0.1,
    'dead_loss': 0.1,
    'clover_loss': 0.1,
    'gdm_loss': 0.2,
    'total_loss': 0.5,
}
# 评分目标（严格按照比赛顺序）
ALL_TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

R2_WEIGHTS = [0.1, 0.1, 0.1, 0.2, 0.5]
from sklearn.metrics import r2_score
def calculate_competition_score(all_preds_3, all_targets_5):
    
    pred_total = all_preds_3['total']
    pred_gdm = all_preds_3['gdm']
    pred_green = all_preds_3['green']
    pred_clover = all_preds_3['clover']
    pred_dead = all_preds_3['dead']
    
    y_preds = np.stack([
        pred_green,
        pred_dead,
        pred_clover,
        pred_gdm,
        pred_total
    ], axis=1) # Shape: [N, 5]
    
    y_true = all_targets_5 # Shape: [N, 5]

    r2_scores = r2_score(y_true, y_preds, multioutput='raw_values')
    
    weighted_r2_total = 0.0
    for i, weight in enumerate(R2_WEIGHTS):
        weighted_r2_total += r2_scores[i] * weight
        
    return weighted_r2_total

    
    
class BiomassDataset(Dataset):
    """
    自定义数据集
    
    Sẽ trả về:
    (img_left, img_right, train_targets (3), all_targets (5))
    """
    def __init__(self, df, transforms_fn, image_dir, train_target_cols, all_target_cols):
        self.df = df
        
        self.transforms_fn = transforms_fn
        self.image_dir = image_dir
        
        self.image_paths = df['image_path'].values
        self.train_targets = df[train_target_cols].values
        self.all_targets = df[all_target_cols].values

    def __len__(self):
        return len(self.df)

        
    def __getitem__(self, idx):
        # 1. Lấy thông tin
        img_path_suffix = self.image_paths[idx]
        train_target_vals = self.train_targets[idx]
        all_target_vals = self.all_targets[idx]
        
        # 2. 读取原图 (2000x1000)。
        # filename = os.path.basename(img_path_suffix)
        full_path = os.path.join(self.image_dir, img_path_suffix)
        image = cv2.imread(full_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图片: {full_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 3. （将图片）裁剪成 2 张图片（左和右）。
        height, width, _ = image.shape
        mid_point = width // 2
        img_left = image[:, :mid_point]
        img_right = image[:, mid_point:]
        
        # 4. （对两张图片）分别/独立地进行数据增强。
        transforms = self.transforms_fn()
        img_left_tensor = transforms(image=img_left)['image']
        
        # （为右图）创建新的处理流程（以实现独立增强）。
        transforms_2 = self.transforms_fn()
        img_right_tensor = transforms_2(image=img_right)['image']
        
        # 5. 获取目标（Targets）。
        train_target_tensor = torch.tensor(train_target_vals, dtype=torch.float32)
        all_targets_tensor = torch.tensor(all_target_vals, dtype=torch.float32)
        
        return img_left_tensor, img_right_tensor, train_target_tensor, all_targets_tensor



class WeightedBiomassLoss(nn.Module):
    """
    计算3个独立的MSELoss并将它们相加，
    权重来自配置参数(CFG)。
    """
    def __init__(self, loss_weights_dict):
        super(WeightedBiomassLoss, self).__init__()
        
        self.criterion = nn.SmoothL1Loss()
        # self.criterion = nn.HuberLoss(delta=1.0)
        
        
        # 权重
        self.weights = loss_weights_dict
        # self.constraint_weight = 0.1
        # self.label_smoothing = 0.1

        self.constraint_weight = 0.15  # 增加物理约束权重
        self.correlation_weight = 0.1   # 新增：相关性损失权重


    def forward(self, predictions, targets):
        """
        # predictions: 来自模型的元组 (out_total, out_gdm, out_green)
        # targets: 来自数据加载器的张量 [batch_size, 3]
        """
        
        # 1. 拆分预测结果
        pred_green, pred_dead, pred_clover, pred_gdm, pred_total = predictions

        true_green = targets[:, 0].unsqueeze(-1) # Shape [batch, 1]
        true_dead   = targets[:, 1].unsqueeze(-1) # Shape [batch, 1]
        true_clover = targets[:, 2].unsqueeze(-1) # Shape [batch, 1]
        true_gdm = targets[:, 3].unsqueeze(-1) # Shape [batch, 1]
        true_total = targets[:, 4].unsqueeze(-1) # Shape [batch, 1]
        
        
        # 3. 计算3个独立的损失函数
        loss_green = self.criterion(pred_green, true_green)
        loss_dead = self.criterion(pred_dead, true_dead)
        loss_clover = self.criterion(pred_clover, true_clover)
        loss_gdm   = self.criterion(pred_gdm, true_gdm)
        loss_total = self.criterion(pred_total, true_total)

        # 4. 应用权重并求和
        total_loss = (
            self.weights['total_loss'] * loss_total +
            self.weights['gdm_loss'] * loss_gdm +
            self.weights['green_loss'] * loss_green + 
            self.weights['dead_loss'] * loss_dead +
            self.weights['clover_loss'] * loss_clover
        )
        
        return total_loss



class FeatureInteractionModule(nn.Module):
    """特征交互模块，增强左右图像特征的关系建模"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=4, 
            batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
    def forward(self, left_feat, right_feat):
        # 拼接左右特征 [B, 2, D]
        combined = torch.stack([left_feat, right_feat], dim=1)
        
        # 自注意力交互
        attended, _ = self.attention(combined, combined, combined)
        attended = self.norm(attended + combined)
        
        # FFN
        output = self.norm(attended + self.ffn(attended))
        
        # 分离左右特征
        left_out = output[:, 0, :]
        right_out = output[:, 1, :]
        
        return left_out, right_out


class BiomassModel(nn.Module):
    """
    双流模型，三个专用输出头。
    
    1. 一个共享的主干网络（例如：ConvNeXt）。
    2. 该主干网络分别应用于左图和右图。
    3. 两个特征向量被拼接（Concatenate）在一起。
    4. 合并后的向量被送入三个独立的 MLP "头"。


    """
    def __init__(self, model_name, pretrained, n_targets=3):
        super(BiomassModel, self).__init__()
        
        # 1. 加载共享主干网络
        # num_classes=0: 移除原始分类层
        # global_pool='avg': 添加全局平均池化层
        #  以提取一维特征向量

        model_dir_dict = {
            "vit_large_patch16_dinov3.lvd1689m": '/kaggle/input/opensource-models/models--timm--vit_large_patch16_dinov3.lvd1689m',
            "vit_base_patch16_dinov3.lvd1689m": '/kaggle/input/opensource-models/models--timm--vit_base_patch16_dinov3.lvd1689m',
            "vit_huge_plus_patch16_dinov3.lvd1689m": '/kaggle/input/opensource-models/models--timm--vit_huge_plus_patch16_dinov3.lvd1689m',
        }
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            cache_dir=model_dir_dict[model_name],
            num_classes=0,
            global_pool='avg'
        )
        
        # 2. 从主干网络获取特征维度
        # 例如：convnext_tiny 是 768，resnet50 是 2048
        self.n_features = self.backbone.num_features
        
        # 3. 计算融合后的维度
        # (features_left + features_right)
        self.n_combined_features = self.n_features * 2
        
        dropout = 0.3
        # ---Dry_Green_g ---
        self.head_green = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1)
        )
        
        # Dry_Dead_g
        self.head_dead = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1) 
        )

        # Dry_Clover_g
        self.head_clover = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1) 
        )

        # --- GDM_g ---
        self.head_gdm = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1)
        )
        # --- Dry_Total_g 头 ---
        self.head_total = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1) 
        )

        self.feature_interaction = FeatureInteractionModule(self.n_features)
        

    def forward(self, img_left, img_right):
        # 1. 左图
        features_left = self.backbone(img_left) # Shape: [batch, n_features]
        
        # 2. 右图
        features_right = self.backbone(img_right) # Shape: [batch, n_features]

        # 2. 特征交互
        features_left, features_right = self.feature_interaction(
            features_left, features_right
        )

        # 3. 特征融合
        # 
        combined = torch.cat([features_left, features_right], dim=1) # Shape: [batch, n_combined_features]
        
        # 4. 输出
        out_green = self.head_green(combined)
        out_dead = self.head_dead(combined)
        out_clover = self.head_clover(combined)
        out_gdm = self.head_gdm(combined)
        out_total = self.head_total(combined)


        return out_green, out_dead, out_clover, out_gdm, out_total

        
def get_train_transforms(args):
    """
    为训练进行数据增强。
    将独立应用于左图和右图。
    """
    return Compose([
        # 1. 几何增强（Geometric）
        HorizontalFlip(p=0.5),
        VerticalFlip(p=0.5),
        RandomRotate90(p=0.5), # 自动旋转 90、180 或 270 度。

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
        ColorJitter(
            brightness=0.2, 
            contrast=0.2, 
            saturation=0.2, 
            hue=0.1, 
            p=0.75
        ),

        # 3. 标准化（Normalize）
        # ImageNet的标准mean/std值
        Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        
        # 4. 压缩图像并转换为张量。
        #（在增强后进行压缩以保证质量）
        Resize(args.img_size, args.img_size),
        ToTensorV2()
    ])

def get_valid_transforms(args):
    """
    仅对验证集进行标准化和图像压缩（不进行增强）。
    """
    return Compose([
        Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        Resize(args.img_size, args.img_size),
        ToTensorV2()
    ])
    

def train_one_epoch(model, loader, criterion, optimizer, accelerator: Accelerator):
    model.train()
    device = accelerator.device
    epoch_loss = 0.0

    pbar = tqdm(
        range(math.ceil(len(loader) / args.gradient_accumulation_steps)), 
        desc="Training", 
        leave=False, 
        disable=not accelerator.is_main_process
        )


    for (img_left, img_right, train_targets, _all_targets_ignored) in loader:
        with accelerator.accumulate(model):
            img_left = img_left.to(device)
            img_right = img_right.to(device)
            targets = train_targets.to(device) 
            with accelerator.autocast():
                predictions = model(img_left, img_right)
                loss = criterion(predictions, targets)
            # predictions = model(img_left, img_right)
            # loss = criterion(predictions, targets)
            
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            # optimizer.zero_grad(set_to_none=args.set_grads_to_none)
            optimizer.zero_grad()
            
            if accelerator.sync_gradients:
                pbar.update(1)
        epoch_loss += loss.item()
        pbar.set_postfix(loss=f'{loss.item():.4f}') 
       
    return epoch_loss / len(loader)


def validate_one_epoch(model, loader, criterion, accelerator):
    model.eval()
    device = accelerator.device
    epoch_loss = 0.0

    all_preds_3 = {'total': [], 'gdm': [], 'green': [], 'dead': [], "clover": []}
    all_targets_list = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Validating", leave=False, disable=not accelerator.is_main_process)
        for (img_left, img_right, train_targets, all_targets) in pbar:
            
            img_left = img_left.to(device)
            img_right = img_right.to(device)
            train_targets = train_targets.to(device) 
            
            # 1. Forward pass
            # out_green, out_dead, out_clover, out_gdm, out_total
            pred_green, pred_dead, pred_clover, pred_gdm, pred_total = model(img_left, img_right)
            
            predictions_tuple = (pred_green, pred_dead, pred_clover, pred_gdm, pred_total)
            loss = criterion(predictions_tuple, train_targets)
            epoch_loss += loss.item()
            
            all_preds_3['total'].append(accelerator.gather_for_metrics(pred_total).cpu().numpy())
            all_preds_3['gdm'].append(accelerator.gather_for_metrics(pred_gdm).cpu().numpy())
            all_preds_3['green'].append(accelerator.gather_for_metrics(pred_green).cpu().numpy())
            all_preds_3['dead'].append(accelerator.gather_for_metrics(pred_dead).cpu().numpy())
            all_preds_3['clover'].append(accelerator.gather_for_metrics(pred_clover).cpu().numpy())
            
            all_targets_list.append(accelerator.gather_for_metrics(all_targets).cpu().numpy())

    preds_dict_np = {
        'total': np.concatenate(all_preds_3['total']).flatten(),
        'gdm':   np.concatenate(all_preds_3['gdm']).flatten(),
        'green': np.concatenate(all_preds_3['green']).flatten(),
        'dead': np.concatenate(all_preds_3['dead']).flatten(),
        'clover': np.concatenate(all_preds_3['clover']).flatten(),
        
    }
    targets_np_5 = np.concatenate(all_targets_list) # Shape [N, 5]
    
    competition_score = calculate_competition_score(preds_dict_np, targets_np_5)

    avg_epoch_loss = epoch_loss / len(loader)
    
    return avg_epoch_loss, competition_score

    
def train(args):
    # set the wandb project where this run will be logged
    # os.environ["WANDB_PROJECT"]=args.output_dir
    from time import gmtime, strftime
    start_time = time.time()
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )

    device = accelerator.device

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        shutil.copy2("train_base.py", args.output_dir)
        shutil.copy2(args.config, args.output_dir)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision
    
    accelerator.print('all weight_dtype:', weight_dtype)
    
    # 加载数据
    data_df = pd.read_csv(args.data_path)
    all_data_df = pd.read_csv(args.all_data_path)
    

    train_dataset = BiomassDataset(
        df=data_df, transforms_fn=lambda: get_train_transforms(args), image_dir=args.image_dir,
        train_target_cols=TARGET_COLS, all_target_cols=ALL_TARGET_COLS
    )
    all_train_dataset = BiomassDataset(
        df=all_data_df, transforms_fn=lambda: get_train_transforms(args), image_dir=args.image_dir,
        train_target_cols=TARGET_COLS, all_target_cols=ALL_TARGET_COLS
    )
    accelerator.print('train:', data_df.shape)
    accelerator.print('all train:', all_data_df.shape)


    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    all_train_loader = DataLoader(
        all_train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    # 加载模型
    accelerator.print(f"加载模型 '{args.model_name}'...")
    model = BiomassModel(args.model_name, args.pretrained)

    criterion = WeightedBiomassLoss(LOSS_WEIGHTS).to(device)
    

    import copy
    for param in model.backbone.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.learning_rate
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=2 # Giảm patience
    )

    model, optimizer, train_loader, all_train_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, all_train_loader, scheduler
    )

    def unwrap_model(model):
        return accelerator.unwrap_model(model)

    
    best_score = -float('inf') 
    pseudo_epoch = 10
    for epoch in range(0, args.freeze_epochs):
        accelerator.print(f"\nEpoch {epoch + 1}/{args.num_train_epochs + pseudo_epoch} (Stage 1)")
        if args.train_mode == 'mix':
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, accelerator)
        else:  
            train_loss = train_one_epoch(model, all_train_loader, criterion, optimizer, accelerator)
            # train_loss = train_one_epoch(model, train_loader, criterion, optimizer, accelerator)
        
        scheduler.step(train_loss)
        
        accelerator.print(f"Epoch {epoch} - Train Loss: {train_loss:.4f} ")
    

    # ===== Stage 2: Fine-tune Entire Model =====
    accelerator.print(f"\n--- Stage 2: Full Fine-tuning (Epoch {args.freeze_epochs+1}-{args.num_train_epochs}) ---")

    unwrapped = accelerator.unwrap_model(model)
    for p in unwrapped.backbone.parameters():
        p.requires_grad = True
    
    # optimizer = optim.Adam(
    #     model.parameters(),
    #     lr=args.finetune_lr
    # )

    optimizer = optim.AdamW(
        [
            {'params': unwrapped.backbone.parameters(), 'lr': args.finetune_lr},
            {'params': [p for n, p in unwrapped.named_parameters() 
                        if 'backbone' not in n], 'lr': 1.e-4}
            
        ],
        # model.parameters(),
        lr=args.finetune_lr
    )

    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.2, patience=3
    )
    model, optimizer, train_loader, all_train_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, all_train_loader, scheduler
    )

    for epoch in range(args.freeze_epochs, args.freeze_epochs + pseudo_epoch):
        accelerator.print(f"\n--- Epoch {epoch + 1}/{args.num_train_epochs + pseudo_epoch}  (Stage 3 pseduo)")
     
        train_loss = train_one_epoch(model, all_train_loader, criterion, optimizer, accelerator)
        
        scheduler.step(train_loss)
        
        accelerator.print(f"Epoch {epoch} - Train Loss: {train_loss:.4f}")
        
       
    
    for epoch in range(args.freeze_epochs + pseudo_epoch, args.num_train_epochs + pseudo_epoch):
        accelerator.print(f"\n--- Epoch {epoch + 1}/{args.num_train_epochs + pseudo_epoch}  (Stage 3 pseduo)")
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, accelerator)

        # model_copy = copy.deepcopy(model)
        # model_copy = model_copy.half()

        
        # if args.train_mode == 'mix':
        #     if epoch <= 20:
        #         train_loss = train_one_epoch(model, train_loader, criterion, optimizer, accelerator)
        #     else:
        #         train_loss = train_one_epoch(model, all_train_loader, criterion, optimizer, accelerator)
        # else:
        #     train_loss = train_one_epoch(model, all_train_loader, criterion, optimizer, accelerator)
        
        scheduler.step(train_loss)
        
        accelerator.print(f"Epoch {epoch} - Train Loss: {train_loss:.4f}")
        
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            to_save = accelerator.unwrap_model(model).state_dict()
            # unwrapped_copy = unwrap_model(model_copy)
            if epoch > 42:
                torch.save(to_save, f'{args.output_dir}/model_epoch{epoch}.pth')
                
            # save_path = os.path.join(args.output_dir, "model_last.pth")
            # accelerator.save(to_save, save_path)
            
    
    
    end_time = time.time()
    accelerator.print(f"\n🎉 完成第{args.fold_to_run}折，消耗{(end_time - start_time)/60:.2f} 分钟.")
    accelerator.print(f"最好结果cv: {best_score:.4f}")
    
    # Dọn dẹp
    del model, train_loader, train_dataset
    gc.collect()
    torch.cuda.empty_cache()
    

        
def load_config(config_file):
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='CSIRO - Image2Biomass Prediction')
    parser.add_argument('--config', default='train_base.yaml', type=str, help='Path to the config file', required=False)
    args = parser.parse_args()

    config = load_config(args.config)

    for key, value in config.items():
        parser.add_argument(f'--{key}', default=value, type=type(value))
    args = parser.parse_args()

    seed_everything(args.seed)
    
    train(args)
