import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .data import through_eos


def tokenizer(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def model(path, device, config, lora=False):
    net = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        attn_implementation=config["attention"],
    )
    net.requires_grad_(False)
    if lora:
        adapter = LoraConfig(task_type="CAUSAL_LM", r=config["lora_rank"],
                             lora_alpha=config["lora_alpha"], target_modules=config["lora_targets"],
                             lora_dropout=config["lora_dropout"], bias="none")
        net = get_peft_model(net, adapter)
    return net.to(device).eval()


@torch.no_grad()
def generate(net, prompts, pad, eos, max_new, sample):
    width = max(map(len, prompts))
    ids = [[pad] * (width - len(p)) + p for p in prompts]
    masks = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
    ids = torch.tensor(ids, device=net.device)
    mask = torch.tensor(masks, device=net.device)
    # Explicit neutral logits processors make sampling exactly the current softmax policy.
    gen = GenerationConfig(max_new_tokens=max_new, do_sample=sample, temperature=1.,
                           top_p=1., top_k=0 if sample else 50, repetition_penalty=1.,
                           eos_token_id=eos, pad_token_id=pad, use_cache=True)
    result = net.generate(input_ids=ids, attention_mask=mask, generation_config=gen)
    return [through_eos(row, eos) for row in result[:, width:].tolist()]
