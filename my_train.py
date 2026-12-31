import os

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
import torch.distributed as dist


from my_configuration import my_Config
from my_model import BiomassModel
from my_data import BiomassDataset,get_train_transforms,get_valid_transforms
import pandas as pd
from my_utils import weighted_biomass_loss, calculate_competition_score
from tqdm import tqdm

import random

def ddp_setup():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    init_process_group(
        backend="gloo",
        )

class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_data: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_func,
        config,
        scheduler,
    ) -> None:
        # self.local_rank = int(os.environ["LOCAL_RANK"])
        # self.global_rank = int(os.environ["RANK"])
        # 1. Select the GPU device
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"GPU: {torch.cuda.get_device_name(0)} is available.")
        else:
            self.device = torch.device("cpu")
            print("No GPU available. Training will run on CPU.")
        
        self.local_rank = 0 #local test
        self.global_rank = 0 #local test
        # self.model = model.to(self.local_rank)
        self.model = model.to(self.device)
        self.train_data = train_data
        self.optimizer = optimizer
        self.save_every = config.save_every
        self.epochs_run = 0
        self.snapshot_path = config.snapshot_path
        self.loss_func=loss_func
        self.config=config
        self.scheduler=scheduler
        if os.path.exists(self.snapshot_path):
            print("Loading snapshot")
            self._load_snapshot(self.snapshot_path)

        # self.model = DDP(self.model, device_ids=[self.local_rank])

    def _load_snapshot(self, snapshot_path):
        loc = f"cuda:{self.local_rank}"
        snapshot = torch.load(snapshot_path, map_location=loc)#always load the latest single checkpoint
        self.model.load_state_dict(snapshot["MODEL_STATE"])
        self.epochs_run = snapshot["EPOCHS_RUN"]
        print(f"Resuming training from snapshot at Epoch {self.epochs_run}")

    def _save_snapshot(self, epoch):
        snapshot = {
            # "MODEL_STATE": self.model.module.state_dict(),
            "MODEL_STATE": self.model.state_dict(),
            "EPOCHS_RUN": epoch,
        }
        torch.save(snapshot, self.snapshot_path)  #always save the latest single checkpoint
        print(f"Epoch {epoch} | Training snapshot saved at {self.snapshot_path}")



    # def validate_one_epoch(model, loader, loss_func, config):
    #     model.eval()

    #     epoch_loss = 0.0

    #     #because the competition score calculated among whole validation dataset, not like the loss which is calculated among batches
    #     #so need dataset_global list to accumulate the preds &targets across batches
    #     all_preds = []
    #     all_targets = []
        
    #     with torch.no_grad():

    #         for (img_left, img_right, targets) in loader:
                
    #             # 1. Forward pass, same code as in the training, 
    #             predictions = model(img_left, img_right)
                
    #             #call the loss function, (B,5)&(B,5)->scalar
    #             batch_loss= loss_func(predictions, targets, config)

    #             epoch_loss += batch_loss.item()
                
    #             #append batch prediction to all_preds & all_targets
    #             #shape change: (B,5)-> list of (B,5)
    #             all_preds.append(predictions)
    #             all_targets.append(targets)

    #     #prepare the the all_preds shape, list of (B,5)->(N*B,5)
    #     all_preds=torch.cat(all_preds, dim=0)

    #     #prepare the the all_targets shape, list of (B,5)->(N*B,5)
    #     all_targets=torch.cat(all_targets, dim=0)

    #     #calculate the score, and convert it from 0D tensor to python scalar
    #     competition_score = calculate_competition_score(predictions, targets, config).item()

    #     #average the epoch loss
    #     avg_epoch_loss = epoch_loss/len(loader)
        
    #     return avg_epoch_loss, competition_score

    def train_one_epoch(self, epoch):
        #set the model to train mode
        self.model.train(True)
        epoch_loss = 0.0

        b_sz=(self.config.batch_size)*(self.config.gradient_acc)
        print(f"[GPU{self.local_rank}] Epoch {epoch} | Batchsize: {b_sz} | Steps: {len(self.train_data)}")
        # self.train_data.sampler.set_epoch(epoch)

        #batch training, the Dataloader organize the dataset in batch
        for i, (img_left, img_right, targets) in enumerate(self.train_data):
            '''custom dataloader shape change: competition image shape(2000x1000)-> (img_left, img_right, targets)
                    #img_left/img_right: tensor (img_channel,img_size,img_size)
                    #targets: tensor of shape (B,5), the order ensured by config.target_cols
            '''
            # img_left = img_left.to(self.local_rank)
            # img_right = img_right.to(self.local_rank)
            # targets = targets.to(self.local_rank)

            img_left = img_left.to(self.device)
            img_right = img_right.to(self.device)
            targets = targets.to(self.device)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16): #mixed precision with BF16
                #Forward pass, (B,5)
                predictions= self.model(img_left, img_right)

                #call the loss function, (B,5)&(B,5)->scalar
                #the order of each bios class within predictions&target must match, and is ensured by config.target_cols
                batch_loss= self.loss_func(predictions, targets, self.config)
                batch_loss = batch_loss / self.config.gradient_acc  # Normalize the loss, for gradient accumulation

            # gradient accumulation at each mirco step
            if (i + 1) % self.config.gradient_acc == 0:  #only the final mirco step synchronize the gradient
                batch_loss.backward() # synchronization
            else:
                # with self.model.no_sync():
                #     batch_loss.backward() # no synchronize
                batch_loss.backward()

            #gradient clip norm
            params = [p for p in self.model.parameters() if p.requires_grad]
            norm=torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)

            # update weights
            if (i + 1) % self.config.gradient_acc == 0: #for gradient accumulation
                self.optimizer.step() # update weights
                self.optimizer.zero_grad() 


            #accumulate batch loss to epoch_loss, 
            # since backpropagation called on batch_loss(a tensor) not on epoch_loss, so epoch_loss no need to be tensor,
            #but all_reduce need tensor, so keep the epoch_loss as tensor
            epoch_loss += batch_loss#.item()
               
        #return the epoch average loss
        epoch_loss= epoch_loss/len(self.train_data)

        return epoch_loss


    def train(self):
        #frozen the parameters of backbone of DINO model
        # for param in self.model.module.backbone.parameters():
        #     param.requires_grad = False
        for param in self.model.backbone.parameters():
            param.requires_grad = False

        pseudo_epoch = 10
        torch.set_float32_matmul_precision('high') # making use of TF32 to speed up the training

        # ===== Stage 1: training the customized heads =====
        #only the main process have the tqdm bar & save checkpoints &validation
        tqdm_iterator=tqdm(range(self.epochs_run, self.config.freeze_epochs),
                            disable=(self.global_rank != 0))
        for epoch in tqdm_iterator:
            train_loss = self.train_one_epoch(epoch)
            self.scheduler.step(train_loss) #update the learning rate for each epoch
                       
            if self.global_rank == 0 and epoch % self.save_every == 0:
                self._save_snapshot(epoch)
                # validat e_one_epoch

            # torch.distributed.all_reduce(train_loss, op=dist.ReduceOp.AVG) #all_reduce before logging
            if self.global_rank == 0:
                tqdm_iterator.set_postfix({"train_loss": f"{train_loss.item():6.3f}",
                                           "Epoch":f'Epoch:{epoch + 1}/{self.config.freeze_epochs}'})

            '''
        # ===== Stage 2: Fine-tune Entire Model =====
        #unfroze the backbone parameters

        #initialize the adamw optimizer, for backbone parameters the initial lr to be the finetune_lr, other parameters use lr=1.e-4
        optimizer = 

        #initialize the scheduler, ReduceLROnPlateau with patience of 3, factor=0.2
        scheduler = 

        for epoch in range(args.freeze_epochs, args.freeze_epochs + pseudo_epoch):
            #train train_one_epoch
            train_loss = train_one_epoch
            #update the learning rate   
            scheduler

        for epoch in range(args.freeze_epochs + pseudo_epoch, args.num_train_epochs + pseudo_epoch):
            #train train_one_epoch
            train_loss = train_one_epoch
            #update the learning rate   
            scheduler
            
            #save checkpoint, whose name contains the epoch 
            
        
        #record the time cosumed by whole training

        
        #clear the gpu after the training
    '''


def load_train_objs(config):
    # load the model
    model = BiomassModel(config)
    
    # initialize the custom loss function
    loss_func = weighted_biomass_loss
    
    #initialize the adamw optimizer 
    optimizer = torch.optim.AdamW(
        filter(lambda p : p.requires_grad, model.parameters()), 
        lr=config.learning_rate)

    #initialize the scheduler, ReduceLROnPlateau with patience of 2, factor=0.1
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.1, 
        patience=2, 
    )

    return model, optimizer,scheduler,loss_func


def prepare_dataloader(config, csv_path, transform):
    # load the data examples from the csv file, each example item in the csv file contains the image path the labels/ground truth
    data_df = pd.read_csv(csv_path) #get dictionary of list

    #use the csv informaiton to initialize the custom Dataset(BiomassDataset)
    dataset = BiomassDataset(data_df, transform, config)

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        pin_memory=True,
        shuffle=False,
        num_workers=config.num_workers,
        # sampler=DistributedSampler(dataset,shuffle=True)
    )


def main():

    config=my_Config()
    # ddp_setup()
    model, optimizer,scheduler,loss_func = load_train_objs(config)

    #prepare the dataloader
    transform=get_train_transforms(config)
    train_data =prepare_dataloader(config, config.target_train_csv_path, transform)

    trainer = Trainer(model,train_data,optimizer,loss_func,config,scheduler)
    trainer.train()
    # destroy_process_group()




def hahaha():
    print("hahaha")


if __name__ == "__main__":
    main()
