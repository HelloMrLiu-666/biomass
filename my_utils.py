import pandas as pd
import torch
import torch.nn as nn
from my_configuration import my_Config


def weighted_biomass_loss(predictions, targets, config):
    #use SmoothL1Loss & LOSS_WEIGHTS to calculate the loss 
    """
    arguments:
        predictions: tensors of (B, 5)
        targets: tensors of (B, 5)
        config: to get the LOSS_WEIGHTS
    returns:
        loss: scalar
    """
    # Output default to be scalar. If reduction is 'none', then output have same shape as the input.
    loss = nn.SmoothL1Loss(reduction ='none') 
    output = loss(predictions, targets) #(B, 5)&(B, 5) ->(B, 5)

    loss_weights_list=list(config.loss_weights.values()) #convert dictionary into python list
    loss_weights_list=torch.tensor(loss_weights_list).unsqueeze(0) #from python list to tensor of shape (5,), ->(1,5)

    loss=output*loss_weights_list #(B, 5)&(1,5)-> (B, 5)

    loss=torch.mean(loss) #(0D) tensor, not a python scalar because need tensor to support backpropagation
    
    return loss



from sklearn.metrics import r2_score
def calculate_competition_score(predictions, targets, config):
    #use r2_score & LOSS_WEIGHTS to calculate the loss 
    """
    arguments:
        predictions: tensors of (N*B, 5)
        targets: tensors of (N*B, 5)
        config: to get the LOSS_WEIGHTS
    returns:
        score: (0D) tensor
    """
    #no shape change (N*B, 5)-> (5,) each class of the 5 classes have corresponding r2_score
    score=r2_score(targets, predictions, multioutput='raw_values')
    score= torch.tensor(score, dtype=torch.float32) #convert numpy array to tensor, 
    loss_weights_list=list(config.loss_weights.values()) #convert dictionary into python list
    loss_weights_list=torch.tensor(loss_weights_list) #from python list to tensor of shape (5,)

    score=score*loss_weights_list #(5,)&(5,)-> (5,)

    score=torch.mean(score) #(0D) tensor
       
    return score

def process_csv_file(source_path, target_path):
    df = pd.read_csv(source_path)
    image_path = df['image_path'] #python list
    target= df['target'] #python list

    #prepare the data to write the csv file, list slicing
    # dictionary of lists, please note that the order better to be align with config file, not align is still ok since 
    d = {'image_path': image_path[::5].tolist(),
        'Dry_Green_g': target[2::5].tolist(),
        'Dry_Dead_g': target[1::5].tolist(),
        'Dry_Clover_g': target[0::5].tolist(),
        'GDM_g': target[4::5].tolist(),
        'Dry_Total_g': target[3::5].tolist(),
    }

    # creating dataframe from the above dictionary of lists
    dataFrame = pd.DataFrame(d)

    # write dataFrame to SalesRecords CSV file
    dataFrame.to_csv(target_path)


def hahaha():
    print("hahaha")



# if __name__ == "__main__":
    '''
    #the test code for weighted_biomass_loss
    config=my_Config()
    predictions = torch.randn(3, 5)
    target = torch.randn(3, 5)
    output = weighted_biomass_loss(predictions, target, config)
        
    #the test code for weighted_biomass_loss
    config=my_Config()
    predictions = torch.randn(3, 5)
    target = torch.randn(3, 5)
    output = calculate_competition_score(predictions, target, config)

    '''

    

				
