import json
from torch.utils.data import Dataset

class AudioDataset(Dataset):            
    def __init__(self, json_path: str):
        with open(json_path, encoding="utf-8") as f:                                                                            
            self.data = json.load(f)
                                                                                                                                
    def __len__(self):                                                                                                        
        return len(self.data)
                                                                                                                                
    def __getitem__(self, idx):
        return self.data[idx] 