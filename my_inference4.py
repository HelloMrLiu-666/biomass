from accelerate import Accelerator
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
from tqdm import tqdm
import gc

import torch
import math
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

import argparse

parser = argparse.ArgumentParser(description='gamma inference')
parser.add_argument('--model_dir', type=str, default = '/kaggle/input/qwen2.5/transformers/32b-instruct-awq/1')
parser.add_argument('--model_name', type=str, default = 'vit_huge_plus_patch16_dinov3.lvd1689m')
parser.add_argument('--output_file', type=str, default = 'submission.json')
parser.add_argument('--image_size', type=int, default = 448)


args = parser.parse_args()
print(args)


class CFG:
    BASE_PATH = '/kaggle/input/csiro-biomass'
    TEST_CSV = os.path.join(BASE_PATH, 'test.csv')
    TEST_IMAGE_DIR = os.path.join(BASE_PATH, 'test')
    SUBMISSION_FILE = 'submission.csv'
    

    MODEL_DIR = '/kaggle/input/csiro-model-ckpt/1209_vit_huge_fold3_all_v1_70_9466/1209_vit_huge_fold3_all_v1_70_9466/model_fold-1_epoch30_0.9466.pth' # Giả sử 5 file .pth nằm cùng thư mục
    MODEL_NAME = 'vit_huge_plus_patch16_dinov3.lvd1689m'
    IMG_SIZE = 448

    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 1 
    NUM_WORKERS = 1
    N_FOLDS = 5
    
    # --- Mục tiêu & Loss (PHẢI TRÙNG KHỚP) ---
    # 3 mục tiêu model đã dự đoán
    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    
    # 5 mục tiêu để nộp bài
    ALL_TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']


CFG.SUBMISSION_FILE = args.output_file
CFG.MODEL_DIR = args.model_dir
CFG.MODEL_NAME = args.model_name
CFG.IMG_SIZE = args.image_size


BORDERS_DICT = {
    'Dry_Clover_g': [1.6e-05, 3.9, 10.5353, 20.6523, 37.5911, 71.7865],
    'Dry_Dead_g': [1.6e-05, 6.1407, 13.1192, 23.277, 38.8581, 83.8407],
    'Dry_Green_g': [1.6e-05, 13.4232, 27.0782, 45.5236, 79.834, 157.9836],
    'Dry_Total_g': [1.6e-05, 23.4907, 41.1, 61.1, 96.8288, 185.7],
    'GDM_g': [1.6e-05, 16.5143, 30.507, 49.5585, 81.0, 157.9836],
}



# ===============================================================
# 2. 🏞️ AUGMENTATIONS (CHỈ DÙNG VALIDATION)
# ===============================================================
from albumentations import (
    Compose, 
    Resize, 
    Normalize,
    HorizontalFlip, 
    VerticalFlip
)

def get_tta_transforms():
    """
    Trả về một LIST các pipeline transform cho TTA.
    Mỗi pipeline là một "view" khác nhau của ảnh.
    """
    
    # -----------------
    # View 1: Ảnh gốc (Chỉ Resize + Normalize)
    # -----------------
    original_view = Compose([
        
        Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        ToTensorV2()
    ])
    
    # -----------------
    # View 2: Lật ngang (HFlip)
    # -----------------
    hflip_view = Compose([
        HorizontalFlip(p=1.0), # Luôn luôn lật
        Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        ToTensorV2()
    ])
    
    # -----------------
    # View 3: Lật dọc (VFlip)
    # -----------------
    vflip_view = Compose([
        VerticalFlip(p=1.0), # Luôn luôn lật
        Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        ToTensorV2()
    ])
    
    return [original_view, hflip_view]




class TestBiomassDataset(Dataset):
    """
    """
    def __init__(self, df, transform_pipeline, image_dir):
        self.df = df
        self.transforms = transform_pipeline 
        self.image_dir = image_dir
        self.image_paths = df['image_path'].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 1. Lấy thông tin
        img_path_suffix = self.image_paths[idx]
        
        # 2. Đọc ảnh gốc (2000x1000)
        filename = os.path.basename(img_path_suffix)
        full_path = os.path.join(self.image_dir, filename)
        
        image = cv2.imread(full_path)
        if image is None:
            print(f"没有图片: {full_path}. 找到")
            image = np.zeros((1000, 2000, 3), dtype=np.uint8)
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        height, width, _ = image.shape
        mid_point = width // 2
        img_left = image[:, :mid_point]
        img_right = image[:, mid_point:]
        
        img_left_tensor = self.transforms(image=img_left)['image']
        img_right_tensor = self.transforms(image=img_right)['image']
        
        return idx, img_left_tensor, img_right_tensor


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

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg',

        )

  
        
        # 2. 从主干网络获取特征维度
        # 例如：convnext_tiny 是 768，resnet50 是 2048
        self.n_features = self.backbone.num_features
        
        # 3. 计算融合后的维度
        # (features_left + features_right)
        self.n_combined_features = self.n_features * 2
        
        # 4. 定义三个独立的MLP "头"
        # 每个"头"是一个专用的小型神经网络

        dropout = 0.3
        # ---Dry_Green_g ---
        self.head_green = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features//2, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1)
        )
        self.cls_green = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, len(BORDERS_DICT['Dry_Green_g'])+1)
        )
        
        # Dry_Dead_g
        self.head_dead = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features//2, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1)
        )

        self.cls_dead = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, len(BORDERS_DICT['Dry_Dead_g'])+1)
        )
        # Dry_Clover_g
        self.head_clover = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features//2, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1)
        )
        self.cls_clover = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, len(BORDERS_DICT['Dry_Clover_g'])+1)
        )

        
        
        # --- GDM_g ---
        self.head_gdm = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features//2, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1)
        )
        self.cls_gdm = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, len(BORDERS_DICT['GDM_g'])+1)
        )

        # --- Dry_Total_g 头 ---
        self.head_total = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features//2, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, 1)
        )
        self.total_cls = nn.Sequential(
            nn.Linear(self.n_combined_features, self.n_combined_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_combined_features // 2, len(BORDERS_DICT['Dry_Total_g'])+1)
        )

        # 2. 特征交互模块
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
        # combined = self.shared_encoder(combined)
        
        # 4. 输出
        out_green = self.head_green(combined)
        out_dead = self.head_dead(combined)
        out_clover = self.head_clover(combined)
        out_gdm = self.head_gdm(combined)
        out_total = self.head_total(combined)

        out_clover = out_clover * 0.8
        if out_dead > 20:
            out_dead *= 1.1
        elif out_dead < 10:
            out_dead *= 0.9
            
        out_gdm = 0.5*out_gdm+ 0.5*(out_green+out_clover)
        
        pred_total1 = out_green + out_clover + out_dead
        pred_total2 = out_gdm + out_dead
        out_total = 0.5*out_total + 0.5*pred_total1 + 0.0*pred_total2
        

                
        out_green_cls = self.cls_green(combined)
        out_dead_cls = self.cls_dead(combined)
        out_clover_cls = self.cls_clover(combined)
        out_gdm_cls = self.cls_gdm(combined)
        out_total_cls = self.total_cls(combined)
        return (out_green, out_dead, out_clover, out_gdm, out_total), (out_green_cls, out_dead_cls, out_clover_cls, out_gdm_cls, out_total_cls)


@torch.no_grad()
def predict_one_view_accelerate(models_list, test_loader, accelerator):
    device = accelerator.device

    # 只在主进程收集最终拼接结果
    idx_buf = []
    total_buf, gdm_buf, green_buf, clover_buf, dead_buf = [], [], [], [], []
    prob_total_buf, prob_gdm_buf, prob_green_buf, prob_clover_buf, prob_dead_buf = [], [], [], [], []
    

    pbar = tqdm(test_loader, desc="  Predicting View", leave=False, disable=not accelerator.is_main_process)

    for batch in pbar:
        idx, img_left, img_right = batch
        idx = idx.to(device, non_blocking=True)
        img_left = img_left.to(device, non_blocking=True)
        img_right = img_right.to(device, non_blocking=True)

        # ensemble
        pred_total_list, pred_gdm_list, pred_green_list, pred_clover_list, pred_dead_list = [], [], [], [], []
        prob_total_list, prob_gdm_list, prob_green_list, prob_clover_list, prob_dead_list = [], [], [], [], []

        
        with accelerator.autocast():
            for model in models_list:
                (pred_green, pred_dead, pred_clover, pred_gdm, pred_total), (pred_green_cls, pred_dead_cls, pred_clover_cls, pred_gdm_cls, pred_total_cls) = model(img_left, img_right)
                
                # pred_green, pred_dead, pred_clover, pred_gdm, pred_total = model(img_left, img_right)
                pred_total_list.append(pred_total)
                pred_gdm_list.append(pred_gdm)
                pred_green_list.append(pred_green)
                pred_clover_list.append(pred_clover)
                pred_dead_list.append(pred_dead)

               

            avg_pred_total = torch.mean(torch.stack(pred_total_list), dim=0)
            avg_pred_gdm = torch.mean(torch.stack(pred_gdm_list), dim=0)
            avg_pred_green = torch.mean(torch.stack(pred_green_list), dim=0)
            avg_pred_clover = torch.mean(torch.stack(pred_clover_list), dim=0)
            avg_pred_dead = torch.mean(torch.stack(pred_dead_list), dim=0)


        # ✅ 关键修改：跨进程 gather，并自动去掉末尾重复数据（用于 metrics/推理汇总）
        g_idx = accelerator.gather_for_metrics(idx)
        g_total = accelerator.gather_for_metrics(avg_pred_total)
        g_gdm = accelerator.gather_for_metrics(avg_pred_gdm)
        g_green = accelerator.gather_for_metrics(avg_pred_green)
        g_clover = accelerator.gather_for_metrics(avg_pred_clover)
        g_dead = accelerator.gather_for_metrics(avg_pred_dead)
        

        if accelerator.is_main_process:
            idx_buf.append(g_idx.detach().cpu())
            total_buf.append(g_total.detach().cpu())
            gdm_buf.append(g_gdm.detach().cpu())
            green_buf.append(g_green.detach().cpu())
            clover_buf.append(g_clover.detach().cpu())
            dead_buf.append(g_dead.detach().cpu())

    if not accelerator.is_main_process:
        return None

    idx_all = torch.cat(idx_buf, dim=0).numpy()
    order = np.argsort(idx_all)

    total_all = torch.cat(total_buf, dim=0).numpy().reshape(-1)[order]
    gdm_all = torch.cat(gdm_buf, dim=0).numpy().reshape(-1)[order]
    green_all = torch.cat(green_buf, dim=0).numpy().reshape(-1)[order]
    clover_all = torch.cat(clover_buf, dim=0).numpy().reshape(-1)[order]
    dead_all = torch.cat(dead_buf, dim=0).numpy().reshape(-1)[order]

    return {
        'total': total_all,
        'gdm': gdm_all,
        'green': green_all,
        'clover': clover_all,
        'dead': dead_all,
        
    }


def run_inference_with_tta():
    """
    """
    # ✅ 关键修改：引入 accelerate
    accelerator = Accelerator()
    device = accelerator.device

    accelerator.print(f"\n{'='*50}")
    accelerator.print("🚀 TTA (Accelerate multi-GPU) 🚀")
    accelerator.print(f"{'='*50}")

    accelerator.print(f"test file {CFG.TEST_CSV}...")

    
    try:
        test_df_long = pd.read_csv(CFG.TEST_CSV)
        test_df_unique = test_df_long.drop_duplicates(subset=['image_path']).reset_index(drop=True)
        print(f"image  {len(test_df_unique)} .")
    except FileNotFoundError:
        print(f"没有发现 {CFG.TEST_CSV}")
        return None, None, None

    accelerator.print("\n加载模型...")
    models_list = []


    model = BiomassModel(CFG.MODEL_NAME, pretrained=False)
    model.load_state_dict(torch.load(CFG.MODEL_DIR, map_location='cpu'))

    model.eval()
    model.to(device)
    models_list.append(model)


    accelerator.print(f"✓ 一共 {len(models_list)} 个模型.")

    tta_transforms = get_tta_transforms()
    accelerator.print(f"\使用tta {len(tta_transforms)} TTA 个数...")
    
    all_tta_view_preds = [] # List để lưu kết quả của mỗi view TTA

    for i, tta_transform in enumerate(tta_transforms):
        accelerator.print(f"---  TTA View {i+1}/{len(tta_transforms)} ---")
        
        # Tạo Dataset/Loader MỚI cho view TTA này
        test_dataset = TestBiomassDataset(
            df=test_df_unique,
            transform_pipeline=tta_transform, # Truyền pipeline TTA
            image_dir=CFG.TEST_IMAGE_DIR
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=CFG.BATCH_SIZE,
            shuffle=False,
            num_workers=CFG.NUM_WORKERS,
            pin_memory=True
        )
        test_loader = accelerator.prepare(test_loader)
        # Chạy ensemble 5-fold cho view này
        view_preds_np = predict_one_view_accelerate(models_list, test_loader, accelerator)
        if accelerator.is_main_process:
            all_tta_view_preds.append(view_preds_np)
            accelerator.print(f"✓完成 TTA View {i+1}")
    if not accelerator.is_main_process:
        return None, None, None
    # --- 4. Ensemble (Lấy trung bình) kết quả TTA ---
    accelerator.print("\n处理 TTA views...")
    final_ensembled_preds = {
        'total': np.mean([d['total'] for d in all_tta_view_preds], axis=0),
        'gdm':   np.mean([d['gdm'] for d in all_tta_view_preds], axis=0),
        'green': np.mean([d['green'] for d in all_tta_view_preds], axis=0),
        'clover': np.mean([d['clover'] for d in all_tta_view_preds], axis=0),
        'dead': np.mean([d['dead'] for d in all_tta_view_preds], axis=0)
        
    }
    
    accelerator.print("✓ 完成推理.")
    
    del models_list, test_loader, test_dataset
    gc.collect()
    torch.cuda.empty_cache()
    
    return final_ensembled_preds, test_df_long, test_df_unique
# ===============================================================
# 6. ✍️ HÀM TẠO FILE SUBMISSION
# ===============================================================


def post_process_biomass(df_preds):
    """
    Enforces physical mass balance constraints on biomass predictions.
    
    Constraints enforced:
    1. Dry_Green_g + Dry_Clover_g = GDM_g
    2. GDM_g + Dry_Dead_g = Dry_Total_g
    
    Method:
    Uses Orthogonal Projection. It finds the set of values that satisfy
    the constraints while minimizing the Euclidean distance to the 
    original model predictions.
    
    Args:
        df_preds (pd.DataFrame): DataFrame containing the 5 prediction columns.
        
    Returns:
        pd.DataFrame: A new DataFrame with consistent, non-negative values.
    """
    # 1. Define the specific order required for the math
    # We treat the vector x as: [Green, Clover, Dead, GDM, Total]
    ordered_cols = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
    
    # Check if columns exist
    if not all(col in df_preds.columns for col in ordered_cols):
        missing = [c for c in ordered_cols if c not in df_preds.columns]
        raise ValueError(f"Input DataFrame is missing columns: {missing}")

    # 2. Extract values in the specific order -> Shape (N_samples, 5)
    Y = df_preds[ordered_cols].values.T  # Transpose to (5, N) for matrix math

    # 3. Define the Constraint Matrix C
    # We want Cx = 0
    # Eq 1: 1*Green + 0*Dead + 1*Clover - 1*GDM + 0*Total = 0
    # Eq 2: 0*Green + 1*Dead + 0*Clover + 1*GDM - 1*Total = 0
    C = np.array([
        [1, 0, 1, -1,  0],
        [0, 1, 0,  1, -1]
    ])

    # This projects any vector onto the null space of C (the valid subspace)
    C_T = C.T
    inv_CCt = np.linalg.inv(C @ C_T)
    P = np.eye(5) - C_T @ inv_CCt @ C

    # 5. Apply Projection
    # Y_new = P * Y
    Y_reconciled = P @ Y

    # 6. Transpose back to (N, 5)
    Y_reconciled = Y_reconciled.T

    Y_reconciled = Y_reconciled.clip(min=0)

    # 8. Create Output DataFrame
    df_out = df_preds.copy()
    df_out[ordered_cols] = Y_reconciled

    return df_out


def create_submission(preds_np, test_df_long, test_df_unique):
    """
    """
    if preds_np is None:
        print("Bỏ qua tạo submission do lỗi ở trên.")
        return

    print("\nĐang hậu xử lý và tạo file submission...")

    # 1. Lấy 3 dự đoán đã ensemble
    pred_total_final = preds_np['total']
    pred_gdm_final = preds_np['gdm']
    pred_green_final = preds_np['green']

    pred_clover_final = preds_np['clover']
    pred_dead_final = preds_np['dead']

    # 1. 确保非负
    pred_green_final = np.clip(pred_green_final, a_min=0, a_max=None)
    pred_clover_final = np.clip(pred_clover_final, a_min=0, a_max=None)
    pred_dead_final = np.clip(pred_dead_final, a_min=0, a_max=None)
    

    preds_wide_df = pd.DataFrame({
        'image_path': test_df_unique['image_path'],
        'Dry_Green_g': pred_green_final,
        'Dry_Dead_g': pred_dead_final,
        'Dry_Clover_g': pred_clover_final,
        'GDM_g': pred_gdm_final,
        'Dry_Total_g': pred_total_final
    })

    preds_wide_df = post_process_biomass(preds_wide_df)

    preds_long_df = preds_wide_df.melt(
        id_vars=['image_path'],
        value_vars=CFG.ALL_TARGET_COLS, # 
        var_name='target_name',        # 
        value_name='target'            # 
    )

    submission_df = pd.merge(
        test_df_long[['sample_id', 'image_path', 'target_name']],
        preds_long_df,
        on=['image_path', 'target_name'],
        how='left'
    )

    submission_df = submission_df[['sample_id', 'target']]
    
    # Lưu file
    submission_df.to_csv(CFG.SUBMISSION_FILE, index=False)

    print(f"\n🎉 HOÀN TẤT! Đã lưu file submission tại: {CFG.SUBMISSION_FILE}")
    print(preds_wide_df.head())
    print(preds_wide_df.tail())
    
if __name__ == "__main__":
    all_preds_np, df_long, df_unique = run_inference_with_tta()
    # ✅ 关键修改：只在主进程写文件（避免多进程冲突）
    accelerator = Accelerator()
    if accelerator.is_main_process:
        create_submission(all_preds_np, df_long, df_unique)
