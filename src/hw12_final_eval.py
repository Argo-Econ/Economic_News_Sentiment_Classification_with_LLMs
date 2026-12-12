"""Frozen HW12 comparison. Run dev replay first; explicitly opt in to test."""
import argparse, gc, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from hw12_icl_refined import clean, metrics, LABELS, MODELS, REVISIONS, NUMERIC


def paired(y, a, b, seed=42):
    y, a, b = [np.asarray(x) == 'positive' for x in (y,a,b)]
    rng = np.random.default_rng(seed)
    ix = np.concatenate([rng.choice(np.flatnonzero(y==v), (5000,int(sum(y==v))), replace=True) for v in (False,True)],axis=1)
    def f(y,p):
        tp=(y&p).sum(axis=-1); tn=(~y&~p).sum(axis=-1); e=(y!=p).sum(axis=-1)
        return .5*(2*tp/np.maximum(2*tp+e,1)+2*tn/np.maximum(2*tn+e,1))
    return dict(delta_macro_f1=float(f(y,b)-f(y,a)),ci95=np.quantile(f(y[ix],b[ix])-f(y[ix],a[ix]),[.025,.975]).tolist(),both_correct=int(sum((y==a)&(y==b))),both_wrong=int(sum((y!=a)&(y!=b))),lora_fixes=int(sum((y!=a)&(y==b))),lora_new_errors=int(sum((y==a)&(y!=b))))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='/content/HW12'); ap.add_argument('--split',choices=['dev','test'],default='dev'); ap.add_argument('--confirm-test',action='store_true'); ap.add_argument('--merged',action='store_true'); ap.add_argument('--repeats',type=int,default=3); args=ap.parse_args()
    if args.split=='test' and not args.confirm_test: ap.error('Freeze choices and use --confirm-test for final evaluation')
    if args.repeats<1: ap.error('repeats must be positive')
    root=Path(args.root); out=root/'outputs/final'/args.split; out.mkdir(parents=True,exist_ok=True)
    adapter=root/'models/lora/full/B/best'; best=json.loads((root/'outputs/lora/full/B/best_metrics.json').read_text())
    mid=MODELS[0]; rev=REVISIONS[mid]; assert best['epoch']==3 and best['rank']==16 and best['alpha']==32 and best['revision']==rev and best['system']==NUMERIC and best['learning_rate']==.0002
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    path=root/'outputs'/f'{args.split}.jsonl'; data=pd.read_json(path,lines=True,dtype={'articleid':str}); assert len(data)=={'dev':600,'test':382}[args.split] and data.articleid.is_unique and set(data.labels)==set(LABELS)
    for s in ['train']+(['dev'] if args.split=='test' else []):
        other=pd.read_json(root/'outputs'/f'{s}.jsonl',lines=True,dtype={'articleid':str}); assert not set(data.articleid)&set(other.articleid); assert not set(data.text.map(clean))&set(other.text.map(clean)), 'Exact normalized overlap: document before proceeding'
    tok=AutoTokenizer.from_pretrained(mid,revision=rev); suffix=[tok.encode(l,add_special_tokens=False) for l in LABELS]; assert all(len(s)==1 for s in suffix); assert [s[0] for s in suffix]==[42224,30487]
    def encode(text):
        text=clean(text); ids=tok.encode(text,add_special_tokens=False); truncated=len(ids)>1536
        if truncated: text=tok.decode(ids[:1536])
        ids=tok.apply_chat_template([{'role':'system','content':NUMERIC},{'role':'user','content':text}],tokenize=True,add_generation_prompt=True)
        assert len(ids)+1<=2048
        return ids,truncated
    def load(kind):
        model=AutoModelForCausalLM.from_pretrained(mid,revision=rev,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
        if kind!='icl': model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
        if kind=='merged': model=model.merge_and_unload()
        return model.eval()
    @torch.inference_mode()
    def score(model,ids):
        logits=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).logits[0,-1].float().log_softmax(-1)
        return logits[[s[0] for s in suffix]].tolist()
    results={}; frames={}; kinds=['icl','lora']+(['merged'] if args.merged else [])
    # Alternate model order across repeats; fresh load isolates allocator state.
    for rep in range(args.repeats):
        for kind in (kinds if rep%2==0 else kinds[::-1]):
            gc.collect(); torch.cuda.empty_cache(); model=load(kind)
            for row in data.iloc[:5].itertuples(): score(model,encode(row.text)[0])
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); rows=[]; start=time.perf_counter()
            for row in data.itertuples():
                t=time.perf_counter(); ids,trunc=encode(row.text); a,b=score(model,ids); torch.cuda.synchronize(); elapsed=time.perf_counter()-t
                rows.append(dict(articleid=row.articleid,reference=row.labels,prediction=LABELS[int(b>a)],negative_loglik=a,positive_loglik=b,prompt_tokens=len(ids),article_truncated=trunc,latency_s=elapsed))
            total=time.perf_counter()-start; df=pd.DataFrame(rows); m=metrics(df.reference,df.prediction); m.update(mean_latency_s=float(df.latency_s.mean()),p95_latency_s=float(df.latency_s.quantile(.95)),articles_per_second=len(df)/total,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,mean_prompt_tokens=float(df.prompt_tokens.mean()),truncated=int(df.article_truncated.sum()))
            if kind in frames:
                m['prediction_changes_vs_first']=int((frames[kind].prediction!=df.prediction).sum())
            else: frames[kind]=df
            df.to_csv(out/f'{kind}_repeat{rep+1}.csv',index=False); results.setdefault(kind,[]).append(m); print(kind,rep+1,m['macro_f1'],flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
    a,b=frames['icl'],frames['lora']; assert a.articleid.equals(b.articleid) and a.reference.equals(b.reference)
    comparison=paired(a.reference,a.prediction,b.prediction); comparison['majority']=metrics(a.reference,['negative']*len(a)); comparison['by_class']={}
    for label in LABELS:
        mask=a.reference==label; comparison['by_class'][label]={'fixes':int((mask&(a.prediction!=a.reference)&(b.prediction==b.reference)).sum()),'new_errors':int((mask&(a.prediction==a.reference)&(b.prediction!=b.reference)).sum())}
    if args.merged: comparison['merged_prediction_disagreements']=int((frames['merged'].prediction!=b.prediction).sum())
    if args.split=='dev':
        comparison['dev_replay_delta_from_saved']={'icl':results['icl'][0]['macro_f1']-.6747036391768906,'lora':results['lora'][0]['macro_f1']-best['macro_f1']}
    paired_df=a[['articleid','reference','prediction']].rename(columns={'prediction':'icl'}).merge(b[['articleid','prediction']].rename(columns={'prediction':'lora'}),on='articleid',validate='one_to_one'); paired_df['outcome']=np.select([(paired_df.icl==paired_df.reference)&(paired_df.lora==paired_df.reference),(paired_df.icl!=paired_df.reference)&(paired_df.lora==paired_df.reference),(paired_df.icl==paired_df.reference)&(paired_df.lora!=paired_df.reference)],['both_correct','lora_fix','lora_new_error'],default='both_wrong'); paired_df.to_csv(out/'paired_predictions.csv',index=False)
    # Local qualitative sample; no text is uploaded to W&B.
    examples=paired_df[paired_df.outcome!='both_correct'].groupby(['outcome','reference'],group_keys=False).apply(lambda g:g.sample(min(3,len(g)),random_state=42)).reset_index(drop=True).merge(data[['articleid','text']],on='articleid'); examples.to_csv(out/'error_examples.csv',index=False)
    summary=[]
    for kind, runs in results.items():
        m=runs[0]; summary.append(dict(method=kind,accuracy=m['accuracy'],macro_f1=m['macro_f1'],negative_recall=m['per_class']['negative']['recall'],positive_recall=m['per_class']['positive']['recall'],mean_latency_ms=1000*np.median([r['mean_latency_s'] for r in runs]),p95_latency_ms=1000*np.median([r['p95_latency_s'] for r in runs]),articles_per_second=np.median([r['articles_per_second'] for r in runs]),peak_allocated_mib=max(r['peak_allocated_mib'] for r in runs)))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False); (out/'metrics.json').write_text(json.dumps(dict(runs=results,comparison=comparison,model=mid,revision=rev,system=NUMERIC,adapter='B epoch 3',split=args.split,dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),adapter_sha256=hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__),indent=2)); print(pd.DataFrame(summary).to_string(index=False)); print(comparison)

if __name__=='__main__': main()
