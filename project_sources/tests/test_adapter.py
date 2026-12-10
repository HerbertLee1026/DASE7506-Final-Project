import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from opd.loss import aligned, objective, pack


class TinyQwenStep(unittest.TestCase):
    def test_only_student_adapter_changes(self):
        torch.manual_seed(17)
        cfg=Qwen2Config(vocab_size=23,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=32)
        teacher=Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
        student=get_peft_model(Qwen2ForCausalLM(cfg),LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj","v_proj"])).eval()
        old={n:p.detach().clone() for n,p in student.named_parameters()}
        old_teacher={n:p.detach().clone() for n,p in teacher.named_parameters()}
        opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=.01)
        ids,attn,valid=pack([[2,3],[6]],[[4,5,1],[3,1]],0,"cpu")
        with torch.no_grad():
            target=aligned(teacher(ids,attention_mask=attn).logits,valid)
        got=aligned(student(ids,attention_mask=attn).logits,valid)
        loss=objective(got,target,ids[:,1:][valid[:,1:]],"reverse_kl")[0]
        loss.backward()
        opt.step()
        changed={n for n,p in student.named_parameters() if not torch.equal(p,old[n])}
        self.assertTrue(changed and all("lora_" in n for n in changed))
        self.assertTrue(all(torch.equal(p,old_teacher[n]) and p.grad is None for n,p in teacher.named_parameters()))
