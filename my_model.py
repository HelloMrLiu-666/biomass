
from my_configuration import my_Config
import timm
import torch.nn as nn
import torch

class FeatureInteractionModule(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        #nn.MultiheadAttention, heads=4
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=4, 
            batch_first=True)

        self.norm = nn.LayerNorm(hidden_dim)

        #nn.Sequential, expand the dim twice and recover
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim,hidden_dim*2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(2*hidden_dim,hidden_dim)
        )
        
    def forward(self, left_feat, right_feat):  # (B, 2, n_features)->(B,  n_features)

        # combine features,     left(B, n_features) right(B, n_features)-> (B, 2, n_features)
        combined = torch.stack((left_feat, right_feat), dim=1)

        residual_att=combined
        
        # cross attention, no shape change
        attended, _ = self.attention(combined, combined, combined)

        #residual connection around att, no shape change
        attended += residual_att

        #layer norm, no shape change
        attended = self.norm(attended)
        
        residual_ffn = attended

        # FFN, no shape change
        attended = self.ffn(attended)

        #residual connection around FFN, no shape change
        attended += residual_ffn

        #layer norm, no shape change
        output = self.norm(attended)
        
        # split into left & right features, (B, 2, n_features)->(B,  n_features)
        left_out =output[:,0,:]
        right_out =output[:,1,:]
        
        return left_out, right_out

class BiomassModel(nn.Module):
 
    def __init__(self,config:my_Config):
        super().__init__()
        #create the meta dino model, global_pool='avg'
        #(B, img_channel,img_size,img_size)->  (B, n_features)
        self.backbone = timm.create_model(
                config.model_path,
                pretrained=True,
                num_classes=0,  # remove classifier nn.Linear
            )
        
        # 2. get the feature parameter from dino model
        self.n_features = self.backbone.num_features
        
        #left(B, n_features) right(B, n_features) no shape change
        self.feature_interaction = FeatureInteractionModule(self.n_features)

        dropout = 0.3
        # ---head for Dry_Green_g ---
        self.head_green = nn.Sequential(
            nn.Linear(2*self.n_features,self.n_features), #(B,2*n_features)->(B, n_features)
            nn.ReLU(), 
            nn.Dropout(dropout),
            nn.Linear(self.n_features,1) #(B, n_features)->(B, 1)
        )
        
        # Dry_Dead_g
        self.head_dead = nn.Sequential(
            nn.Linear(2*self.n_features,self.n_features),
            nn.ReLU(), 
            nn.Dropout(dropout),
            nn.Linear(self.n_features,1) 
        )

        # Dry_Clover_g
        self.head_clover = nn.Sequential(
            nn.Linear(2*self.n_features,self.n_features), 
            nn.ReLU(), 
            nn.Dropout(dropout),
            nn.Linear(self.n_features,1) 
        )

        # --- GDM_g ---
        self.head_gdm = nn.Sequential(
            nn.Linear(2*self.n_features,self.n_features), 
            nn.ReLU(), 
            nn.Dropout(dropout),
            nn.Linear(self.n_features,1) 
        )

        # --- Dry_Total_g---
        self.head_total = nn.Sequential(
            nn.Linear(2*self.n_features,self.n_features), 
            nn.ReLU(), 
            nn.Dropout(dropout),
            nn.Linear(self.n_features,1)
        )

    def forward(self, img_left, img_right):#(B, img_channel,img_size,img_size)-> (B,5)

        # 1. feature extraction for left image
        left_features = self.backbone.forward_features(img_left) 
        features_left = self.backbone.forward_head(left_features, pre_logits=True)  # (B, img_channel,img_size,img_size)->  (B, n_features)

        
        # 2. feature extraction for right image
        right_features = self.backbone.forward_features(img_right) 
        features_right = self.backbone.forward_head(right_features, pre_logits=True)


        # 2. feature interaction, left(B, n_features) right(B, n_features) no shape change
        features_left, features_right = self.feature_interaction(features_left,features_right)

        # 3. cat left & right feature, (B, n_features)-> (B, 2*n_features)
        combined = torch.cat((features_left, features_right), dim=1)
        
        # 4. calculate each head
        out_green = self.head_green(combined)  #(B, 2*n_features)-> (B, 1)
        out_dead = self.head_dead(combined)  
        out_clover = self.head_clover(combined) 
        out_gdm = self.head_gdm(combined) 
        out_total = self.head_total(combined) 
        #(B, 1)-> (B, 5)
        output=torch.cat((out_green, out_dead, out_clover, out_gdm, out_total), dim=1)

        return output