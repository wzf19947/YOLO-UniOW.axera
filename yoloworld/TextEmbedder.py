import torch
from typing import List
from torch import Tensor
import itertools
from transformers import (AutoTokenizer, CLIPTextConfig)
from transformers import CLIPTextModelWithProjection as CLIPTP
from peft import LoraConfig

class TextEmbedder(torch.nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cpu"):
        super().__init__()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(model_name,
                                                     attention_dropout=0)
        self.model = CLIPTP.from_pretrained(model_name, config=clip_config)
        lora_config = LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["k_proj", "v_proj", "q_proj", "out_proj"],
            lora_dropout=0.25,
            bias="none",
        )
        self.model.add_adapter(lora_config, "text_encoder_lora")
    
    def forward_tokenizer(self, texts):
        text = list(itertools.chain(*texts))
        text = self.tokenizer(text=text, return_tensors='pt', padding=True)
        self.text = text.to(device=self.device)
        return self.text
    
    def forward(self, text: List[List[str]]) -> Tensor:
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), (
            'number of sequences not equal in batch')
        text = list(itertools.chain(*text))
        text = self.tokenizer(text=text, return_tensors='pt', padding=True)
        text = text.to(device=self.model.device)
        txt_outputs = self.model(**text)
        txt_feats = txt_outputs.text_embeds
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        txt_feats = txt_feats.reshape(-1, num_per_batch[0],
                                      txt_feats.shape[-1])
        return txt_feats

if __name__ == "__main__":

    text_embedder = TextEmbedder()
    text = ['dog', 'horse', 'sheep', 'cow']
    txt_feats = text_embedder.forward([text])
    #Todo:differ from reparameterize in the repo
    print('txt_feats:', txt_feats, txt_feats.shape)
