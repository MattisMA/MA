import numpy as np
import torch
import pandas as pd
import time
import os
from botorch.models import SingleTaskGP, ModelListGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls.sum_marginal_log_likelihood import ExactMarginalLogLikelihood
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.optim import optimize_acqf
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.sampling.normal import SobolQMCNormalSampler
from scipy.stats import qmc
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.utils.multi_objective.hypervolume import infer_reference_point
from botorch import gen_candidates_torch
from batch_reactor_GluDH import Reactor
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


"""To optimize another reactor these things have to be changed: reactor import (line21), name in save_checkpoint (line68), name in excel save (line269+276)))"""
#=================================================================================================================================================================
#Reactor Simulation
#=================================================================================================================================================================
reactor = Reactor()
params = reactor.params
name = "Batch_GluDH_paretofront_1210"
#=======================================================================================================================================
#Optimization
#=======================================================================================================================================
#Results saving=================================================================================================================================================================
#Excel
def save_checkpoint(X, Y, hv_history, t_iter, reactor, params, filename):
    Y_obj = torch.tensor(Y[:, :3], dtype=torch.double)
    Y_con = torch.tensor(Y[:, 3], dtype=torch.double)

    feasible_mask = (Y_con >= params["X_target"])
    if feasible_mask.sum() > 0:
        mask = np.zeros(len(Y), dtype=bool)
        feasible_idx = feasible_mask.nonzero(as_tuple=True)[0]
        local_pareto = is_non_dominated(Y_obj[feasible_mask])
        mask[feasible_idx[local_pareto].numpy()] = True
    else:
        mask = is_non_dominated(Y_obj).numpy()

    pareto_X = 10 ** X[mask]
    pareto_Y = Y[mask, :3]
    pareto_PPO_final = np.array(reactor.ppo_final_history)[mask].reshape(-1, 1)

    col_x = list(reactor.v_names) + ["PPO_final [mM]"]
    col_y = ["STY", "TON_E", "TON_COF"]
    df = pd.DataFrame(np.hstack([pareto_X, pareto_PPO_final, pareto_Y]), columns=col_x + col_y)

    df_hv = pd.DataFrame({
        "Iteration": range(len(hv_history)),
        "Hypervolume": hv_history,
        "Duration [s]": [np.nan]*(len(hv_history) - len(t_iter)) + list(t_iter),
    })

    with pd.ExcelWriter(filename) as writer:
        df.to_excel(writer, sheet_name="Pareto", index=False)
        df_hv.to_excel(writer, sheet_name="Hypervolume", index=False)

#State of the loop saving as npz
STATE_FILE = f"{name}.npz"

def save_state(X, Y, hv_history, t_iter, reactor, it, filename=STATE_FILE, max_retries=5, retry_delay=1.0):
    base, ext = os.path.splitext(filename)
    tmp_filename = f"{base}.tmp{ext}"
    np.savez(tmp_filename, X=X, Y=Y, hv_history=np.array(hv_history), t_iter=np.array(t_iter), ppo_final_history=np.array(reactor.ppo_final_history), it=it)

    for attempt in range(max_retries):
        try:
            os.replace(tmp_filename, filename)
            return
        except PermissionError:
            if attempt == max_retries - 1:
                print(f"Warning: {filename} could not be updated after {max_retries} attempts, skipping this checkpoint.")
                return
            time.sleep(retry_delay)


#boundaries of the parameter domain in v/v (PPO, NAD, GluDH, FDH)=======================================================================
LOWER = np.asarray(reactor.LOWER, dtype=float)
UPPER = np.asarray(reactor.UPPER, dtype=float)

w =np.asarray(reactor.weights, dtype=float) #weighting of initial volumes to account for the volume of AF stock solution

#Initial design or start with old data==========================================================================================================================
N_INIT = 50                   #number of initial evaluations
d = len(LOWER)                 #dimensions of parameter domain
bounds_log = np.array([np.log10(LOWER), np.log10(UPPER)])
V_max = 1.0
V_max_safe = V_max - 0.05

w_torch = torch.tensor(w, dtype=torch.double, device=device)
lower_torch = torch.tensor(LOWER, dtype=torch.double, device=device)

def project_log10(Z):
    L, wt = lower_torch.to(Z), w_torch.to(Z)
    diff = torch.pow(10.0, Z) - L
    slack = V_max_safe - (wt * L).sum()
    denom = (wt * diff).sum(dim=-1, keepdim=True).clamp_min(1e-30)
    t = (slack / denom).clamp(max=1.0)
    t_vec = torch.where(wt > 0, t, torch.ones_like(t))  #if wi=0 (no starting volume contribution), no downscaling
    return torch.log10(L + t_vec * diff)

class VolumeProjectedAcqf(AcquisitionFunction):
    def __init__(self, acq_function):
        super().__init__(model=acq_function.model)
        self.acq_function = acq_function
    def forward(self, X):
        return self.acq_function(project_log10(X))
    

if os.path.exists(STATE_FILE):
    with np.load(STATE_FILE) as data:
        X = data["X"]
        Y = data["Y"]
        hv_history = data["hv_history"].tolist()
        t_iter = data["t_iter"].tolist()
        reactor.ppo_final_history = data["ppo_final_history"].tolist()
        it = int(data["it"])
    print(f"Resuming from checkpoint at iteration {it}")
else:
    lhs = qmc.scale(qmc.LatinHypercube(d=d, scramble=True, seed=1).random(N_INIT), LOWER, UPPER)
    X = project_log10(torch.tensor(np.(lhs), dtype=torch.double)).numpy()
    X_real = 10.0**X
    Y = np.array([reactor.simulate(row) for row in X_real])

    hv_history = []
    t_iter = []
    it = 0

print(len(X), len(Y), len(hv_history), len(reactor.ppo_final_history))
X_TARGET_WARPED = -np.log(1 - params["X_target"])   #fixed warped conversion constraint for the GP model

#Termination criteria=================================================================================================================================
# #Criterium 1:
#if the hypervolume for hv_window iterations doesnt improve by at least hv_tol*100 % 
ref_point_hv = torch.tensor([0.0, 0.0, 0.0], dtype=torch.double)
hv_tol = 0.00005
hv_window = 200

#Criterium 2:
#if there are min_pareto_points points on the determined pareto frontier
min_pareto_points = 50

#Criterium 3:
#maximum amount of iterations
max_bo = 5000

#Pareto front and hypervolume from the simulated data==========================================================================================
def pareto_front(Y):
    Y_t = torch.tensor(Y, dtype=torch.double)
    Y_obj = Y_t[:, :3]                                              #STY, TON_E, TON_COF
    g_warped = -torch.log(torch.clamp(1 - Y_t[:, 3], min=1e-12))    #g = -log(1 - X_PPO)

    #ensuring conversion constraint while determining points of pareto frontier
    feasible_mask = (g_warped >= X_TARGET_WARPED)
    if feasible_mask.sum() > 0:
        pareto_mask = torch.zeros(len(Y_t), dtype=torch.bool)
        feasible_idx = feasible_mask.nonzero(as_tuple=True)[0]
        local_pareto = is_non_dominated(Y_obj[feasible_mask])
        pareto_mask[feasible_idx[local_pareto]] = True
    else:
        pareto_mask = is_non_dominated(Y_obj)

    pareto_Y_obj = Y_obj[pareto_mask]
    current_hv = float(Hypervolume(ref_point_hv).compute(pareto_Y_obj))
    return pareto_Y_obj, int(pareto_mask.sum()), current_hv

pareto_Y_obj, n_pareto, current_hv = pareto_front(Y)
if len(hv_history) == it:           #HV of the current data not yet stored (fresh start)
    hv_history.append(current_hv)

#Bayesian Optimization loop=====================================================================================================================================================
prev_state = None
while it < max_bo:
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    #training data
    train_x = torch.tensor(X, dtype=torch.double)
    train_y = torch.tensor(Y, dtype=torch.double)

    #warping the conversion constraint to ensure that the GP model can handle the constraint properly
    g_warped = -torch.log(torch.clamp(1 - train_y[:, 3], min=1e-12))
    train_y = torch.cat([train_y[:, :3], g_warped.unsqueeze(-1)], dim=-1)
    
    #boundaries transformed into 
    bounds = torch.tensor(bounds_log,dtype=torch.double)

    #combined Gaussian Process------------------------------------------------------------------------------------------------------------------------------------------------------------------
    model = SingleTaskGP(
        train_x,
        train_y,
        input_transform=Normalize(d=d, bounds=bounds),
        outcome_transform=Standardize(m=4),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)

    if prev_state is not None:
        hypers = {k: v for k, v in prev_state.items()
                if "outcome_transform" not in k and "input_transform" not in k}
        model.load_state_dict(hypers, strict=False)

    tgp = time.perf_counter()
    fit_gpytorch_mll(mll)
    print(f"Time GP fitting:{time.perf_counter() - tgp}s")

    prev_state = model.state_dict()

    #GP model transformed to GPU for AF-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
    model_gpu = model.to(device)
    bounds_gpu = bounds.to(device)

    #Acquisition function-------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    constraints = [lambda Z: X_TARGET_WARPED - Z[..., 3]]                                                    #conversion constraint: X_target - X <=0

    #qEHVI
    tehvi = time.perf_counter()
    ref_point_ac = infer_reference_point(pareto_Y_obj).to(device)
    partitioning = FastNondominatedPartitioning(
        ref_point = ref_point_ac,
        Y=pareto_Y_obj.to(device),
    )
    qehvi = qLogExpectedHypervolumeImprovement(
        model=model_gpu,
        ref_point=ref_point_ac,
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([64])),
        partitioning=partitioning,
        constraints=constraints,
        objective=IdentityMCMultiOutputObjective(outcomes=[0, 1, 2]),
    )
    print(f"Time qEHVI construction: {time.perf_counter() - tehvi}s")

    if device.type == "cuda":
        torch.cuda.synchronize()
    taf = time.perf_counter()
    qehvi_proj = VolumeProjectedAcqf(qehvi)
    candidate, _ = optimize_acqf(
        acq_function=qehvi_proj,
        bounds=bounds_gpu,
        q=1,
        num_restarts=40,
        raw_samples=4096,
        gen_candidates=gen_candidates_torch,
        options={"stopping_criterion_options": {"maxiter": 200}, "init_batch_limit":8},
    )
    candidate = project_log10(candidate)

    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Time AF optimization: {time.perf_counter() - taf}s")

    candidates = candidate.detach().cpu().numpy()

    for x_new in candidates:
        y_new = reactor.simulate(10**x_new)

        X = np.vstack([X, x_new])
        Y = np.vstack([Y, y_new])

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_iter.append(time.perf_counter() - t0)

    #pareto front and hypervolume including the new candidate
    pareto_Y_obj, n_pareto, current_hv = pareto_front(Y)
    hv_history.append(current_hv)

    #Termination criteria---------------------------------------------------------------------------------------------------------------------------------------
    if len(hv_history) > hv_window:
        
        hv_old_1 = hv_history[-2]               #hypervolume before current iteration
        hv_old_20 = hv_history[-hv_window-1]    #hyperolume hv_window iterations ago
        hv_new = hv_history[-1]                 #current hypervolume

        rel_improvement_1 = (hv_new - hv_old_1) / abs(hv_old_1)     #relative improvement of hypervolume since last iteration
        rel_improvement_20 = ((hv_new - hv_old_20) / abs(hv_old_20))/hv_window  #median relative improvement of hypervolume over hv_window iterations

        print(f"Median HV improvement over {hv_window} iterations: {100*rel_improvement_20:.10f}%")
        print(f"HV improvement since last iteration: {100*rel_improvement_1:.10f}%")

        if rel_improvement_20 < hv_tol and n_pareto >= min_pareto_points:
            print(
                "Stopping criterion reached."
            )
            save_checkpoint(X, Y, hv_history, t_iter, reactor, params, f"{name}.xlsx")
            save_state(X, Y, hv_history, t_iter, reactor, it + 1)
            break

    checkpoint_interval = 5   #save every __ iterations

    if (it + 1) % checkpoint_interval == 0:
        save_checkpoint(X, Y, hv_history, t_iter, reactor, params, f"{name}.xlsx")
        save_state(X, Y, hv_history, t_iter, reactor, it + 1)



    print(f"Time Iteration: {time.perf_counter() - t0}s")
    print(f"Iteration {it+1} complete")
    print(f"Pareto-Punkte: {n_pareto}")
    print("=====================================================================================")
    it += 1
