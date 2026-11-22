import os,json,hashlib,time
from pathlib import Path
os.environ.update(CARD_DEVICE='cpu',CARD_GST='0')
import torch
from code_generation.self_reflection.crowdnav_ppo_train import train_ppo,read_checkpoint_meta,load_policy_adapter,_eval_episodes
from code_generation.self_reflection.utils import set_seed_everywhere
torch.set_num_threads(1)
task='circle-crossing-v0'
root=Path('results/runs/crowdnav').resolve()
out=root/'coverage_cand1_vs_cand0_ppo'
out.mkdir(exist_ok=True)
sources=root/'PPO_GST_H20_2026-11-19-07-42-55/code_4/candidates'
budget=12000
eval_seed=10001
episodes=100
for seed in (1,2,3):
    for candidate in ('cand_0','cand_1'):
        folder=out/candidate/f'seed_{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        report=folder/'report.json'
        if report.is_file(): continue
        code=(sources/candidate/'specific.py').read_text(encoding='utf-8')
        print('START',candidate,seed,flush=True)
        start=time.perf_counter()
        set_seed_everywhere(seed)
        _,_,checkpoint=train_ppo(task_name=task,seed=seed,total_steps=budget,use_ground_truth_reward=False,
                                 reward_code=code,save_dir=str(folder),final_eval_episodes=0,max_episode_steps=200)
        meta=read_checkpoint_meta(checkpoint)
        assert meta['complete'] and meta['steps']==budget,meta
        train_s=time.perf_counter()-start
        set_seed_everywhere(eval_seed)
        model,env=load_policy_adapter(checkpoint,task_name=task,seed=eval_seed,phase='test',max_episode_steps=200)
        try:
            metrics=_eval_episodes(model.actor_critic,env,model.device,model.algo_args,episodes)
        finally:
            env.close()
        s=metrics['successes'].astype(int).ravel().tolist()
        c=metrics['collided'].astype(int).ravel().tolist()
        assert len(s)==len(c)==episodes and all(x+y<=1 for x,y in zip(s,c))
        data=dict(candidate=candidate,train_seed=seed,steps=meta['steps'],eval_seed=eval_seed,eval_phase='test',
                  episodes=episodes,max_episode_steps=200,deterministic=True,predictor='const_vel',device='cpu',
                  successes=sum(s),collisions=sum(c),timeouts=episodes-sum(s)-sum(c),episode_successes=s,
                  episode_collisions=c,episode_lengths=metrics['ep_lengths'].astype(int).ravel().tolist(),
                  checkpoint=str(Path(checkpoint).relative_to(out)),train_seconds=train_s,
                  reward_sha256=hashlib.sha256(code.encode()).hexdigest())
        report.write_text(json.dumps(data,indent=2),encoding='utf-8')
        print('RESULT',candidate,seed, sum(s),sum(c),round(train_s,1),flush=True)
reports=[json.loads(p.read_text()) for p in sorted(out.glob('cand_*/seed_*/report.json'))]
assert len(reports)==6
(out/'comparison.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
