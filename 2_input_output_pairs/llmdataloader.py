import torch 
from torch.utils.data  import Dataset, DataLoader
import tiktoken
tokenizer=tiktoken.get_encoding("gpt2")

class llmDataset(Dataset):
    def __init__(self,text_data,context_size,stride,tokenizer=tokenizer):
        self.input_ids=[]
        self.target_ids=[]
        self.context_size=context_size
        self.stride=stride
        self.token_ids=tokenizer.encode(text_data,allowed_special={"<|endoftext|>"})

        for i in range(0,len(self.token_ids)-context_size,stride):
            input_seq=self.token_ids[i:i+context_size]
            target_token=self.token_ids[i+ 1:context_size+1]
            self.input_ids.append(torch.tensor(input_seq))
            self.target_ids.append(torch.tensor(target_token))
    
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self,idx):
        return self.input_ids[idx],self.target_ids[idx]
    


def llmdataloader(text_data,context_size,stride=None,batch_size=None):
    if stride is None:
        stride = context_size
    tokenizer=tiktoken.get_encoding("gpt2")
    dataset=llmDataset(text_data,context_size,stride,tokenizer=tokenizer)
    dataloader=DataLoader(dataset,batch_size=batch_size,shuffle=True)
    return dataloader   