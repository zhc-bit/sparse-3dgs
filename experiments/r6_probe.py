"""Repeat the unmodified native 7001 step without an intervention.

Same first camera, same restored parent, same RNG. Compare true native
re-render/gradient repeats against identical-gradient Adam repeats. The
test is diagnostic only and never relaxes a bitwise rollback requirement.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from . import r6_surface as r


class Complete(Exception):
    pass


def captured_grad(g):
    return [{key:copy.deepcopy(val) for key,val in group.items() if key!="params"}
            for group in g.optimizer.param_groups], [
             group["params"][0].grad.detach().clone() if group["params"][0].grad is not None else None
             for group in g.optimizer.param_groups]


def compare_groups(one,other):
    result=r.compare_state(one,other)
    result["per_group"]=[]
    for i,(lval,rval) in enumerate(zip(one[1],other[1])):
        if lval is None:
            continue
        result["per_group"].append(dict(group=one[0][i]["name"],
             n_different=int(torch.count_nonzero(lval!=rval)),max_abs_delta=float((lval-rval).abs().max()) if lval.numel() else 0.))
    return result


def repeat(run,opt,first_iteration,probe,n):
    if first_iteration!=7001:
        raise ValueError("Unexpected parent iteration")
    g=run.gaussians
    snapshot=copy.deepcopy(r.captured(g))
    rng=r.seed_state()
    run.rng=rng
    run.probe_fn=probe
    save=run.out/"native-probe.json"
    receipt=dict(scan=run.scan,repeats=n,protocol_sha256=r.io.sha(run.out/"protocol.json"),
        code_sha256=r.io.sha(Path(__file__)),trial_interventions=0,step=7001,rerenders=[],identical_gradient_adam=[])
    for i in range(n):
        model=copy.copy(g)
        restored=r.restore(model,snapshot,opt)
        records=[]
        original=model.optimizer.step

        def intercept(*args,**kwargs):
            records.append(captured_grad(model))
            return original(*args,**kwargs)

        with patch.object(model.optimizer,"step",intercept):
            trial=run.probe(model)
        if len(records)!=1:
            raise AssertionError("Probe did not use exactly one optimizer update")
        if i==0:
            ref=trial
            fixed=records[0]
            receipt.update(camera=ref["camera"],loss=ref["loss"])
        comparison=dict(index=i,restored=restored,loss_difference=abs(trial["loss"]-ref["loss"]),
                        same_camera=trial["camera"]==ref["camera"],state=r.compare_state(ref["state"],trial["state"]),
                        gradient=compare_groups(fixed,records[0]),post_rng=r.compare_state(ref["rng"],trial["rng"]))
        receipt["rerenders"].append(comparison)
        r.io.put(save,receipt)
        print("native",run.scan,i,comparison["state"],flush=True)
        del model,records,trial
    for i in range(n):
        model=copy.copy(g)
        restored=r.restore(model,snapshot,opt)
        r.reset_seed(rng)
        for group,hyper,gradient in zip(model.optimizer.param_groups,*fixed):
            if group["name"]!=hyper["name"]:
                raise ValueError("Different group names in gradient replay")
            group.update(copy.deepcopy(hyper))
            group["params"][0].grad=gradient.clone() if gradient is not None else None
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        comparison=dict(index=i,restored=restored,state=r.compare_state(ref["state"],r.captured(model)))
        receipt["identical_gradient_adam"].append(comparison)
        r.io.put(save,receipt)
        print("same gradient",run.scan,i,comparison["state"],flush=True)
        del model
    r.reset_seed(rng)
    receipt.update(original_parent=r.compare_state(snapshot,r.captured(g)),completed=True,
                   strict_next_step_reproducible=all(x["state"]["exact"] for x in receipt["rerenders"][1:]),
                   fixed_adam_reproducible=all(x["state"]["exact"] for x in receipt["identical_gradient_adam"]))
    r.io.put(save,receipt)
    r.io.put(run.out/"probe-complete.json",dict(probe_sha256=r.io.sha(save),n=n))
    raise Complete()


def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--repeats",type=int,default=5)
    args,rest=p.parse_known_args()
    if not 2<=args.repeats<=32:
        p.error("Choose 2 to 32 independent repeats")
    if "--mode" not in rest:
        rest.extend(["--mode","a4"])
    def wrapped(run,*values):
        return repeat(run,*values,n=args.repeats)
    with patch.object(r.Surface,"arm_transaction",wrapped),patch.object(sys,"argv",[sys.argv[0],*rest]):
        try:
            r.main()
        except Complete:
            return
    raise RuntimeError("Expected a native probe, but entered a training run")


if __name__=="__main__":
    main()
