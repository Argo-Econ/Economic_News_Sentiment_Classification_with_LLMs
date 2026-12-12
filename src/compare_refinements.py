from pathlib import Path
import pandas as pd
root = Path('/content/HW12/outputs/icl/full')
frames = [pd.read_csv(p) for p in sorted(root.glob('*/summary.csv'))]
df = pd.concat(frames,ignore_index=True)
assert not df.duplicated(['model','template','config']).any()
assert (df.n == 600).all()
cols = ['model','template','config','macro_f1','accuracy','mean_latency_s','mean_prompt_tokens','peak_allocated_mib']
df = df.sort_values(['macro_f1','mean_latency_s'],ascending=[False,True])
df.to_csv(root/'refinement_summary.csv',index=False)
print(df[cols].to_string(index=False))
