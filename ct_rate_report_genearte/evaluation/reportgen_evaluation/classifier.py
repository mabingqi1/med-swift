import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, AutoModel
import os


os.environ["TRANSFORMERS_OFFLINE"] = "1"


class RadBertClassifier(nn.Module):
    def __init__(self, model_dir, n_classes=10):
      super().__init__()
    
      self.config = AutoConfig.from_pretrained(model_dir)
      self.model = AutoModel.from_pretrained(model_dir, config=self.config)
    
      self.classifier=nn.Linear(self.model.config.hidden_size,n_classes) 
        
    def forward(self,input_ids, attn_mask):
        output = self.model(input_ids=input_ids,attention_mask=attn_mask)
        output = self.classifier(output.pooler_output)
              
        return output
    
