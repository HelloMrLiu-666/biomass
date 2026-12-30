from dataclasses import dataclass,field


@dataclass
class my_Config:
    img_channel: int=3 #corresponding to dinov2 giant
    img_size: int=518 #corresponding to dinov2 giant

    save_every: int=5

    #following list order must match the output of the model!!!!!
    target_cols: list[str] = field(default_factory=lambda: [
        'Dry_Green_g',
        'Dry_Dead_g',
        'Dry_Clover_g',
        'GDM_g',
        'Dry_Total_g'
    ])

    loss_weights: dict[str, float] = field(default_factory=lambda: {
        'green_loss': 0.1,
        'dead_loss': 0.1,
        'clover_loss': 0.1,
        'gdm_loss': 0.2,
        'total_loss': 0.5,
    })


    learning_rate: float= 1.e-4
    freeze_epochs: int=15
    batch_size: int=4
    gradient_acc: int=2
    num_workers: int=4


    # #this is for local training
    # source_train_csv_path="E:/Jupyter Notebooks for AI\Real Projects/Image2Biomass(my implementation)/dataset/train.csv"
    # target_train_csv_path="E:/Jupyter Notebooks for AI/Real Projects/Image2Biomass(my implementation)/dataset/my_train.csv"
    # img_dir="E:/Jupyter Notebooks for AI/Real Projects/Image2Biomass(my implementation)/dataset"
    # model_path: str='vit_giant_patch14_dinov2.lvd142m'
    # snapshot_path: str='E:\Jupyter Notebooks for AI\Real Projects\Image2Biomass(my implementation)\checkpoints'



    #this is for kaggle training
    source_train_csv_path="/kaggle/input/competitions/csiro-biomass/train.csv"
    target_train_csv_path="/kaggle/working/my_train.csv"
    img_dir="/kaggle/input/competitions/csiro-biomass"
    model_path: str="hf-hub:timm/vit_giant_patch14_dinov2.lvd142m"
    snapshot_path: str="/kaggle/working"






