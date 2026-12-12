"""Development-only LoRA experiments; run in existing HW12 environment."""
import argparse, json, math, time, random, os
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from hw12_icl_refined import clean, metrics, LABELS, MODELS, REVISIONS, NUMERIC

CONFIGS={'A':(8,16,2e-4),'B':(16,32,2e-4),'C':(8,16,1e-4)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',default='/content/HW12'); p.add_argument('--mode',choices=['smoke','full'],default='smoke'); p.add_argument('--config',choices=CONFIGS,default='A'); p.add_argument('--wandb',action='store_true'); args=p.parse_args()
    root=Path(args.root); out=root/'outputs/lora'/args.mode/args.config; out.mkdir(parents=True,exist_ok=True)
    adapter=root/'models/lora'/args.mode/args.config/'best'; adapter.mkdir(parents=True,exist_ok=True)
    random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    train,dev=[pd.read_json(root/'outputs'/f'{s}.jsonl',lines=True,dtype={'articleid':str}) for s in ['train','dev']]
    assert (len(train),len(dev))==(2400,600)
    for df in [train,dev]:
        assert df.articleid.is_unique and set(df.labels)==set(LABELS)
        df['text']=df.text.map(clean)
    assert not set(train.articleid)&set(dev.articleid) and not set(train.text)&set(dev.text)
    if args.mode=='smoke':
        train=train.groupby('labels',group_keys=False).sample(8,random_state=42)
        dev=dev.groupby('labels',group_keys=False).sample(6,random_state=42)
    mid=MODELS[0]; rev=REVISIONS[mid]; tok=AutoTokenizer.from_pretrained(mid,revision=rev)
    suffix={l:tok.encode(l,add_special_tokens=False) for l in LABELS}
    assert all(tok.decode(v)==k for k,v in suffix.items())
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    def encode(row):
        text=row.text; ids=tok.encode(text,add_special_tokens=False); trunc=len(ids)>1536
        if trunc: text=tok.decode(ids[:1536])
        prompt=tok.apply_chat_template([{'role':'system','content':NUMERIC},{'role':'user','content':text}],tokenize=True,add_generation_prompt=True)
        assert len(prompt)+max(map(len,suffix.values()))<=2048
        return {'articleid':row.articleid,'reference':row.labels,'prompt':prompt,'target':suffix[row.labels],'truncated':trunc}
    tr=[encode(r) for r in train.itertuples()]; va=[encode(r) for r in dev.itertuples()]
    def collate(rows):
        x=[r['prompt']+r['target'] for r in rows]; y=[[-100]*len(r['prompt'])+r['target'] for r in rows]; n=max(map(len,x))
        return {k:torch.tensor(v,device='cuda') for k,v in {'input_ids':[a+[pad]*(n-len(a)) for a in x],'attention_mask':[[1]*len(a)+[0]*(n-len(a)) for a in x],'labels':[a+[-100]*(n-len(a)) for a in y]}.items()}
    base=AutoModelForCausalLM.from_pretrained(mid,revision=rev,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    rank,alpha,lr=CONFIGS[args.config]
    model=get_peft_model(base,LoraConfig(r=rank,lora_alpha=alpha,lora_dropout=.05,target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False}); model.config.use_cache=False
    model.print_trainable_parameters(); trainable=sum(p.numel() for p in model.parameters() if p.requires_grad); total=sum(p.numel() for p in model.parameters())
    epochs=1 if args.mode=='smoke' else 3; batch_size=2; accum=8
    loader=DataLoader(tr,batch_size=batch_size,shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(42))
    steps=math.ceil(len(loader)/accum)*epochs
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.01)
    sched=get_cosine_schedule_with_warmup(optim,min(steps-1,math.ceil(.03*steps)),steps)
    config={'model':mid,'revision':rev,'system':NUMERIC,'template':'numeric','shots':0,'rank':rank,'alpha':alpha,'learning_rate':lr,'epochs':epochs,'batch_size':batch_size,'gradient_accumulation':accum,'trainable_parameters':trainable,'total_parameters':total,'seed':42,'mode':args.mode,'config':args.config,'precision':'bf16','attention':'sdpa','article_budget':1536,'max_sequence_length':2048,'training_target':'label tokens only, no EOS','n_train':len(tr),'n_dev':len(va)}
    (out/'config.json').write_text(json.dumps(config,indent=2)); run=None
    if args.wandb:
        import wandb
        run=wandb.init(project=os.environ.get('WANDB_PROJECT','cmu-11967-hw12'),name=f'lora-{args.config}-{args.mode}',config=config)
    @torch.inference_mode()
    def score(ids):
        if all(len(s)==1 for s in suffix.values()):
            logits=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).logits[0,-1].float().log_softmax(-1)
            return [logits[suffix[l][0]].item() for l in LABELS]
        scores=[]
        for l in LABELS:
            s=suffix[l]; x=torch.tensor([ids+s[:-1]],device='cuda'); logits=model(input_ids=x,use_cache=False).logits[0,len(ids)-1:len(ids)-1+len(s)].float().log_softmax(-1); scores.append(logits.gather(1,torch.tensor(s,device='cuda')[:,None]).sum().item())
        return scores
    def evaluate():
        model.eval(); score(va[0]['prompt']); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); rows=[]; start=time.perf_counter()
        for r in va:
            t=time.perf_counter(); a,b=score(r['prompt']); torch.cuda.synchronize(); rows.append({'articleid':r['articleid'],'reference':r['reference'],'prediction':LABELS[int(b>a)],'negative_loglik':a,'positive_loglik':b,'prompt_tokens':len(r['prompt']),'article_truncated':r['truncated'],'latency_s':time.perf_counter()-t})
        elapsed=time.perf_counter()-start; df=pd.DataFrame(rows); m=metrics(df.reference.tolist(),df.prediction.tolist()); m.update(n=len(df),mean_latency_s=df.latency_s.mean(),p95_latency_s=df.latency_s.quantile(.95),articles_per_second=len(df)/elapsed,mean_prompt_tokens=df.prompt_tokens.mean(),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20); return df,m
    best=-1; history=[]; total_train=0; step=0
    for epoch in range(1,epochs+1):
        model.train(); optim.zero_grad(set_to_none=True); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter(); loss_sum=0; n_batches=0
        for i,b in enumerate(loader):
            group_size=min(accum,len(loader)-(i//accum)*accum)
            loss=model(**b,use_cache=False).loss
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            (loss/group_size).backward(); loss_sum+=loss.item(); n_batches+=1
            if (i+1)%accum==0 or i+1==len(loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0); optim.step(); sched.step(); optim.zero_grad(set_to_none=True); step+=1
                if run and step%10==0: run.log({'step':step,'train_loss_batch':loss.item(),'learning_rate_step':sched.get_last_lr()[0]})
        torch.cuda.synchronize(); elapsed=time.perf_counter()-t; total_train+=elapsed; peak=torch.cuda.max_memory_allocated()/2**20
        df,m=evaluate(); m.update(epoch=epoch,train_loss=loss_sum/n_batches,train_seconds=elapsed,cumulative_train_seconds=total_train,train_peak_allocated_mib=peak); history.append(m)
        df.to_csv(out/f'epoch_{epoch}_predictions.csv',index=False); (out/'history.json').write_text(json.dumps(history,indent=2)); print('epoch',epoch,'macro_f1',m['macro_f1'],'loss',m['train_loss'],flush=True)
        if run: run.log({f'epoch/{k}':v for k,v in m.items() if isinstance(v,(int,float))})
        if m['macro_f1']>best:
            best=m['macro_f1']; model.save_pretrained(adapter); tok.save_pretrained(adapter); df.to_csv(out/'best_predictions.csv',index=False); (out/'best_metrics.json').write_text(json.dumps({**config,**m,'adapter_path':str(adapter)},indent=2))
    if run: run.finish()
    print('Best dev Macro-F1:',best,'Adapter:',adapter,flush=True)
if __name__=='__main__': main()
