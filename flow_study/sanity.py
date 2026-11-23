"""Known two-mode distribution check, separate from driving experiments."""
import json
from pathlib import Path
import numpy as np
import torch
from flow_study.models import fit_policy


def main():
    torch.set_num_threads(2)
    folder=Path('runs/flow_study/synthetic_sanity')
    folder.mkdir(exist_ok=True)
    observations=np.zeros((1024,8),np.float32)
    actions=np.repeat(np.r_[np.full(512,-.1),np.full(512,.1)].astype(np.float32)[:,None],10,axis=1)
    policy,_=fit_policy('flow',observations,actions,11,4000,folder)
    rng=np.random.default_rng(99)
    samples=policy.sample_chunks(np.zeros((2048,8),np.float32),rng.normal(size=(2048,10)).astype(np.float32)).numpy()
    means=samples.mean(1)
    result=dict(note='Synthetic constant observation, equal mass at ten-step action chunks ±0.1; no driving labels.',
                left_probability=float((means<-.05).mean()),right_probability=float((means>.05).mean()),
                between_probability=float((abs(means)<.025).mean()),
                mode_absolute_error=float(np.abs(np.abs(means)-.1).mean()),
                within_chunk_std=float(samples.std(1).mean()))
    result['passed']=result['left_probability']>.2 and result['right_probability']>.2 and result['between_probability']<.1 and result['mode_absolute_error']<.04
    (folder/'check.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(folder/'samples.npz',samples=samples)
    print(json.dumps(result),flush=True)
    assert result['passed'], 'Flow failed known bimodal distribution check'


if __name__=='__main__':main()
