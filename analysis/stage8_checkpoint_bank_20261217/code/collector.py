"""From CoBRA root, use research PYTHONPATH. No changes to learner or policy parameters."""
import copy,json,sys
from pathlib import Path

def collect(rp,model,setup,seeds,eps):
    state=rp.rng_state()
    runner=None
    try:
        mac=copy.deepcopy(model.mac)
        mac.action_selector.args.test_noise=eps
        runner=rp.EpisodeRunner(mac.args,rp.ProbeLogger())
        runner.setup(*setup,mac)
        runner.log_train_stats_t=runner.t_env
        batches=[]
        with rp.torch.no_grad():
            for seed in seeds:
                rp.seed_all(seed)
                batches.append(runner.run(test_mode=True))
                assert mac.action_selector.epsilon==eps
        return batches
    finally:
        try:
            if runner is not None: runner.close_env()
        finally:
            rp.restore_rng(state)

