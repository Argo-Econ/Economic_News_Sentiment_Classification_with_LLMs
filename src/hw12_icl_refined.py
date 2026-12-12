"""HW12 development-only ICL benchmark. Run inside cmu-11967-hw12."""
import argparse, json, time, random, re, html, hashlib, os
from pathlib import Path
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import HfApi

LABELS = ['negative', 'positive']
MODELS = ['Qwen/Qwen2.5-1.5B-Instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct']
CONFIGS = {'zero': [], 'one_negative': [0], 'one_positive': [1], 'two': [0,1], 'four': [0,1,2,3]}
SYSTEM = 'Classify the overall economic tone of the news article as positive or negative. Consider the balance of economic developments, not the emotional tone of the writing. Return only the label: positive or negative.'
ALT = 'Classify the overall economic tone of the article. Positive means predominantly favorable economic developments; negative means predominantly unfavorable developments. Weigh conflicting signals in context. Return only positive or negative.'

MIXED = 'Classify the overall economic tone of the news article as positive or negative. Weigh favorable and unfavorable developments by their relative economic importance. When signals conflict, identify the dominant economic message rather than counting sentiment words. Return only the label: positive or negative.'
NUMERIC = 'Classify the overall economic tone of the news article as positive or negative. Interpret changes in economic indicators relative to their context, expectations and implications. An increase or decrease is not inherently favorable or unfavorable. Distinguish financial-market movements from broader economic conditions where relevant. Return only the label: positive or negative.'
TEMPLATES = {'standard': SYSTEM, 'explicit': ALT, 'mixed': MIXED, 'numeric': NUMERIC}
REVISIONS = {MODELS[0]: '989aa7980e4cf806f80c7fef2b1adb7bc71aa306', MODELS[1]: '31b70e2e869a7173562077fd711b654946d38674'}

def clean(text):
    return re.sub(r'\s+', ' ', re.sub(r'</?br\s*/?>', ' ', html.unescape(text), flags=re.I)).strip()

def metrics(y,p):
    return {'accuracy':accuracy_score(y,p), 'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0), 'per_class':classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0), 'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='/content/HW12'); ap.add_argument('--mode',choices=['smoke','full'],default='smoke'); ap.add_argument('--model',choices=['all','qwen','smol'],default='all'); ap.add_argument('--configs',nargs='+',choices=list(CONFIGS),default=list(CONFIGS)); ap.add_argument('--template',choices=list(TEMPLATES),default='standard'); ap.add_argument('--wandb',action='store_true'); args=ap.parse_args()
    root=Path(args.root); out=root/'outputs'/'icl'/args.mode/args.template; out.mkdir(parents=True,exist_ok=True)
    train=pd.read_json(root/'outputs/train.jsonl',lines=True,dtype={'articleid':str}); dev=pd.read_json(root/'outputs/dev.jsonl',lines=True,dtype={'articleid':str})
    for df in [train,dev]:
        assert set(df.labels)==set(LABELS); assert df.articleid.is_unique; df['text']=df.text.map(clean); assert df.text.str.len().gt(0).all()
    assert not set(train.articleid)&set(dev.articleid)
    assert not set(train.text)&set(dev.text), 'Normalized train/dev text overlap'
    assert (len(train),len(dev))==(2400,600)
    if args.mode=='smoke': dev=pd.concat([g.sample(6,random_state=42) for _,g in dev.groupby('labels')]).sample(frac=1,random_state=42)
    demos=[]
    for label in LABELS:
        demos.append(train[train.labels==label].sample(2,random_state=42).to_dict('records'))
    demos=[demos[0][0],demos[1][0],demos[0][1],demos[1][1]]
    assert [str(d['articleid']) for d in demos] == ['110108655','92184367','108379207','123110734'], 'Demonstrations differ from baseline'
    (out/'demonstrations.json').write_text(json.dumps([{'articleid':d['articleid'],'label':d['labels']} for d in demos],indent=2))
    assert torch.cuda.is_available(), 'GPU required'; assert torch.cuda.is_bf16_supported(), 'BF16 GPU required'
    model_ids=MODELS if args.model=='all' else [MODELS[0 if args.model=='qwen' else 1]]
    summary=[]; system=TEMPLATES[args.template]
    print('Development rows:',len(dev),'GPU:',torch.cuda.get_device_name(0),flush=True)
    base=metrics(dev.labels.tolist(),['negative']*len(dev)); print('Majority baseline:',base['macro_f1'],flush=True)
    for mid in model_ids:
        revision=REVISIONS[mid]
        tok=AutoTokenizer.from_pretrained(mid,revision=revision)
        model=AutoModelForCausalLM.from_pretrained(mid,revision=revision,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        suffixes=[tok.encode(l,add_special_tokens=False) for l in LABELS]
        assert all(suffixes) and all(tok.decode(ids)==l for l,ids in zip(LABELS,suffixes)), 'Check label tokenization'
        pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        assert pad is not None
        budget=min(8192,getattr(model.config,'max_position_embeddings',8192))
        def prompt(text,indices):
            # Keep original article text intact unless it exceeds fixed article budget.
            ids=tok.encode(text,add_special_tokens=False); truncated=len(ids)>1536
            return (tok.decode(ids[:1536]) if truncated else text),truncated
        def encode(row,indices):
            messages=[{'role':'system','content':system}]
            trunc=False
            for i in indices:
                d=demos[i]; text,t=prompt(d['text'],indices); trunc|=t
                messages.extend([{'role':'user','content':text},{'role':'assistant','content':d['labels']}])
            text,t=prompt(row['text'],indices); trunc|=t
            messages.append({'role':'user','content':text})
            ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
            if len(ids)+max(map(len,suffixes))>budget: raise ValueError('Formatted prompt exceeds context budget; revise on dev only')
            return ids,trunc
        @torch.inference_mode()
        def score(ids):
            # Score the explicit continuation token sequences, excluding EOS.
            # Single-token verbalizers share one forward pass; multi-token labels use teacher forcing.
            if all(len(s)==1 for s in suffixes):
                x=torch.tensor([ids],device='cuda'); logits=model(input_ids=x,use_cache=False).logits[0,-1].float().log_softmax(-1)
                return [logits[s[0]].item() for s in suffixes]
            scores=[]
            for suffix in suffixes:
                x=torch.tensor([ids+suffix[:-1]],device='cuda'); logits=model(input_ids=x,use_cache=False).logits[0,len(ids)-1:len(ids)-1+len(suffix)].float().log_softmax(-1)
                scores.append(logits.gather(1,torch.tensor(suffix,device='cuda')[:,None]).sum().item())
            return scores
        for name in args.configs:
            indices=CONFIGS[name]; run=None
            config={'model':mid,'revision':revision,'template':args.template,'config':name,'shots':len(indices),'seed':42,'precision':'bf16','attention':'sdpa','article_budget':1536,'context_budget':budget,'mode':args.mode,'demo_ids':[demos[i]['articleid'] for i in indices],'system':system,'label_token_ids':dict(zip(LABELS,suffixes))}
            if args.wandb:
                import wandb
                run=wandb.init(project=os.environ.get('WANDB_PROJECT','cmu-11967-hw12'),name=f'{mid.split("/")[-1]}-{args.template}-{name}-{args.mode}',config=config, reinit=True)
            rows=[]
            first,_=encode(dev.iloc[0],indices); score(first); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            for j,(_,row) in enumerate(dev.iterrows(),1):
                start=time.perf_counter(); ids,trunc=encode(row,indices); scores=score(ids); torch.cuda.synchronize(); elapsed=time.perf_counter()-start
                pred=LABELS[max(range(2),key=lambda i:scores[i])]
                rows.append({'articleid':row.articleid,'reference':row.labels,'prediction':pred,'negative_loglik':scores[0],'positive_loglik':scores[1],'prompt_tokens':len(ids),'article_truncated':trunc,'latency_s':elapsed})
                if j%50==0: print(mid,name,j,'/',len(dev),flush=True)
            elapsed=time.perf_counter()-started; frame=pd.DataFrame(rows); result=metrics(frame.reference.tolist(),frame.prediction.tolist()); result.update(config); result.update({'n':len(frame),'mean_latency_s':frame.latency_s.mean(),'p95_latency_s':frame.latency_s.quantile(.95),'articles_per_second':len(frame)/elapsed,'mean_prompt_tokens':frame.prompt_tokens.mean(),'max_prompt_tokens':int(frame.prompt_tokens.max()),'truncated_prompts':int(frame.article_truncated.sum()),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20})
            stem=mid.split('/')[-1]+'_'+name; frame.to_csv(out/(stem+'_predictions.csv'),index=False); (out/(stem+'_metrics.json')).write_text(json.dumps(result,indent=2)); print(stem,'macro-F1:',result['macro_f1'],flush=True)
            if run: run.log({k:v for k,v in result.items() if isinstance(v,(float,int))}); run.finish()
            summary.append({k:v for k,v in result.items() if isinstance(v,(str,int,float))})
        del model; torch.cuda.empty_cache()
    # Merge completed metrics from earlier invocations; don't lose results when running one model at a time.
    all_rows=[]
    for file in out.glob('*_metrics.json'):
        obj=json.loads(file.read_text()); all_rows.append({k:v for k,v in obj.items() if isinstance(v,(str,int,float))})
    pd.DataFrame(all_rows).sort_values('macro_f1',ascending=False).to_csv(out/'summary.csv',index=False)
    print('Results saved in',out,flush=True)
if __name__=='__main__': main()
