"""Generate example answers sequentially with original SFT and DPO adapters."""
import argparse
import gc
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer

ROOT=Path(__file__).resolve().parent

@torch.inference_mode()
def generate(model_id,adapter,tokenizer,prompt,max_new_tokens):
    base=AutoModelForCausalLM.from_pretrained(model_id,dtype=torch.float16).to('cuda')
    model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False)
    model.eval()
    text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
    tokens=tokenizer(text,return_tensors='pt').to('cuda')
    outputs=model.generate(**tokens,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=tokenizer.eos_token_id)
    response=tokenizer.decode(outputs[0, tokens.input_ids.shape[1]:],skip_special_tokens=True)
    del model,base
    gc.collect();torch.cuda.empty_cache()
    return response

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--prompt',default='Explain in one sentence why data leakage invalidates a model benchmark.')
    p.add_argument('--max-new-tokens',type=int,default=100)
    args=p.parse_args()
    if not torch.cuda.is_available():raise SystemExit('CUDA unavailable')
    tokenizer=AutoTokenizer.from_pretrained(args.model)
    for name,adapter in [('ORIGINAL SFT','results/lora_adapter'),('AFTER DPO','results/dpo_adapter')]:
        path=ROOT/adapter
        if not (path/'adapter_config.json').is_file():raise SystemExit(f'Missing adapter: {path}')
        print(f'\n{name}:\n'+generate(args.model,path,tokenizer,args.prompt,args.max_new_tokens))
    print('\nThese two samples are illustrative, not a quality benchmark.')

if __name__=='__main__':main()
