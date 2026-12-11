"""Paper-ready figures for the Pi-CFO bathymetry-picfo branch.
Place at experiments/generate_paper_figures.py and run from repository root.
Does not retrain or modify the checkpoints. Requires local HDF5 datasets.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

CASES = ("two_hills", "narrow_tall", "elongated_ridge", "rotated_ridge", "multi_hill")
CHANNELS = ("h", "hu", "hv")


def configure_style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "legend.fontsize": 9, "savefig.dpi": 300, "figure.dpi": 120,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .25,
    })


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=300)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", path.with_suffix(".png"))


def rel_by_time(true, pred):
    true, pred = np.asarray(true), np.asarray(pred)
    a = (pred - true).reshape(len(true), -1)
    b = true.reshape(len(true), -1)
    return np.linalg.norm(a, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-10)


def component_errors(true, pred):
    # Samples are time frames, NOT independently drawn terrain geometries.
    return np.column_stack([
        rel_by_time(true[1:, ..., c], pred[1:, ..., c]) for c in range(3)
    ])


def make_workflow(out):
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set_xlim(0, 14); ax.set_ylim(0, 8); ax.set_axis_off()
    def box(x,y,w,h,label,edge="#53677e",face="#f4f7fb"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle="round,pad=0.07,rounding_size=0.10",
            edgecolor=edge,facecolor=face,linewidth=1.3))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=10)
    def arrow(a,b,col="#4e6176"):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=14,
                                      color=col,linewidth=1.35))
    # Two independent inputs: the dynamical state and the static bed.
    box(.3,6.6,2.5,.7,"PyClaw trajectories\n$[h,hu,hv](t_i)$")
    box(3.15,6.6,2.65,.7,"Quintic CFO spline\n"+r"$\mathbf{s}(t),\dot{\mathbf{s}}(t)$")
    box(8.1,6.6,2.15,.7,"Static bathymetry\n$b(x,y)$")
    box(10.65,6.6,2.9,.7,"Geometry encoder\n$[b,b_x,b_y]$")
    arrow((2.87,6.95),(3.07,6.95))
    arrow((10.32,6.95),(10.57,6.95))
    box(5.25,5.0,3.5,.82,"Geometry-U-FNO\n" + r"$\mathcal{N}_\theta(t,\mathbf{q},b)=d\mathbf{q}/dt$",
        "#29786f","#e8f5ef")
    arrow((4.65,6.48),(6.35,5.89))
    arrow((11.85,6.48),(7.78,5.89))
    # The predicted vector field is evaluated by all four objectives.
    arrow((7.0,4.93),(7.0,4.45))
    ax.plot([1.7,12.05],[4.45,4.45],color="#4e6176",lw=1.15)
    for x in (1.7,5.15,8.6,12.05):
        arrow((x,4.45),(x,4.01))
    # Objective terms, all contribute to the same base objective.
    specs=[(.3,r"$\mathcal{L}_{CFO}$" + "\nflow matching"),
           (3.75,r"$\mathcal{L}_{PDE}$" + "\nSWE residual"),
           (7.2,r"$\mathcal{L}_{bed}$" + "\nbed response"),
           (10.65,r"$\mathcal{L}_{WB}$" + "\nlake at rest")]
    for x,label in specs:
        box(x,3.05,2.8,.85,label,"#b36a21","#fff3e5")
        ax.plot([x+1.4,x+1.4],[3.05,2.58],color="#7b6b5c",lw=1.2)
    # One collection line beneath the loss boxes, not across their text.
    ax.plot([1.7,12.05],[2.58,2.58],color="#7b6b5c",lw=1.2)
    box(5.4,1.55,3.2,.65,"Combined base loss",
        "#b36a21","#fff3e5")
    arrow((7.,2.52),(7.,2.27))
    box(.3,.20,3.55,.65,"64$^2$ model + base training","#2b5797","#e9f0ff")
    box(5.25,.20,3.55,.65,"Two-step RK4 rollout fine-tuning","#2b5797","#e9f0ff")
    box(10.15,.20,3.55,.65,"Zero-shot 128$^2$\n"+r"area $\downarrow$ U-Net cubic $\uparrow$",
        "#2b5797","#e9f0ff")
    arrow((5.3,1.72),(3.8,.93))
    arrow((3.93,.53),(5.16,.53))
    arrow((8.88,.53),(10.06,.53))
    ax.set_title("Geometry-aware continuous-flow operator: training and zero-shot inference",
                 pad=12,fontsize=14)
    save(fig,out/"01_project_workflow")


def make_profiles(data, out, snapshot=.5):
    t = data["gauss_time"]
    i = int(np.argmin(abs(t - snapshot)))
    reference = data["gauss_truth"][i]
    n = reference.shape[0]
    j = n // 2
    x = -2.5 + (np.arange(n)+.5) * (5/n)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
    for c, (ax, title) in enumerate(zip(axs, CHANNELS)):
        for key, label, fmt, color in [
            ("gauss_truth", "PyClaw", "-", "black"),
            ("gauss_cfo", "Bathy-CFO", "--", "#d88b15"),
            ("gauss_final", "Final Geometry-U-FNO", "-", "#246fb0")]:
            ax.plot(x, data[key][i, j, :, c], fmt, color=color,
                    lw=2.1 if key=="gauss_truth" else 1.8, label=label)
        ax.set(title=f"{title} at $t={t[i]:.2f}$", xlabel="$x$", ylabel=title)
    axs[0].legend(frameon=False, loc="best")
    fig.suptitle("Cross-section through the centered Gaussian hill")
    save(fig, out / "02_pyclaw_vs_models_profiles")


def make_physics(data, out):
    t = data["id_time"]
    ref = data["id_truth"]
    methods = [("PyClaw", ref, "black"), ("Bathy-CFO", data["id_cfo"], "#d88b15"),
               ("Final Geometry-U-FNO", data["id_final"], "#246fb0")]
    fig, axes = plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for label, pred, color in methods:
        e = np.zeros(len(t)) if label=="PyClaw" else rel_by_time(ref,pred)
        axes[0].plot(t,e,lw=2,label=label,color=color)
        m = pred[...,0].sum(axis=(1,2))
        mass = abs(m-m[0]) / max(abs(m[0]),1e-10)
        axes[1].plot(t,mass,lw=2,label=label,color=color)
        def kinetic(q):
            h=np.maximum(q[...,0],1e-6)
            return ((q[...,1]**2+q[...,2]**2)/(2*h)).sum(axis=(1,2))
        kr=kinetic(ref); kp=kinetic(pred)
        # Physical kinetic energy is zero at the first dam-break snapshot.
        ratio=np.divide(kp,kr,out=np.full_like(kp,np.nan),where=kr>1e-9)
        axes[2].plot(t,ratio,lw=2,label=label,color=color)
    for ax, title, yl in zip(axes,
            ("Relative state error", "Relative mass drift", "Kinetic-energy ratio"),
            ("$E_q(t)$", "$|M(t)-M(0)|/M(0)$", "$K_{model}/K_{PyClaw}$")):
        ax.set(title=title,xlabel="Time",ylabel=yl)
    axes[2].axhline(1,ls=":",lw=1.2,color="gray")
    axes[0].legend(frameon=False)
    save(fig,out/"03_rollout_physics_evolution")


def make_error_vertical(data, out):
    cfo, final = data["ood_cfo_errors"],data["ood_final_errors"]
    fig,axs=plt.subplots(1,3,figsize=(13,4.2),constrained_layout=True)
    for c,ax in enumerate(axs):
        a,b=cfo[:,c],final[:,c]
        combined=np.r_[a,b]
        # Keep the full observed range, including difficult OOD cases.
        cutoff=np.nanmax(combined)
        bins=np.linspace(0,max(cutoff,1e-4)*1.001,28)
        for vals,label,color in [(a,"Bathy-CFO","#d88b15"),(b,"Final Geometry-U-FNO","#246fb0")]:
            # The y-axis contains RELATIVE ERROR, x-axis contains DENSITY.
            clipped=vals[(vals>=0)&np.isfinite(vals)&(vals<=bins[-1])]
            ax.hist(clipped,bins=bins,orientation="horizontal",density=True,
                    histtype="step",linewidth=2.0,label=label,color=color)
        ax.set(xlabel="Density",ylabel="Relative error",title=f"Unseen terrain: {CHANNELS[c]}")
        ax.legend(frameon=False)
    fig.suptitle("Vertical relative-error distributions on unseen bathymetry")
    save(fig,out/"03_ood_relative_error_distributions")


def make_histories(base_file, ft_file, out):
    if not base_file.exists() or not ft_file.exists():
        print("Skipping loss histories: supply --base-history and --ft-history (real .npz files).")
        return
    with np.load(base_file,allow_pickle=False) as base, np.load(ft_file,allow_pickle=False) as ft:
        fig, axs=plt.subplots(1,2,figsize=(12.8,3.7),constrained_layout=True)
        for key,label,factor in [("total_loss","Total",1),("cfo_loss","CFO",1),
                   ("pde_loss","Weighted PDE",float(base["lambda_pde"])),
                   ("bed_loss","Weighted bed",float(base["lambda_bed"])),
                   ("wb_loss","Weighted WB",float(base["lambda_wb"]))]:
            if key in base:
                y=np.asarray(base[key]).reshape(-1)*factor
                axs[0].plot(np.arange(1,len(y)+1),np.maximum(y,1e-12),label=label,lw=1.25)
        for key,label,factor in [("total_loss","Total",1),("base_loss","Base",1),
                                  ("rollout_loss","Weighted RK4 rollout",float(ft["lambda_rollout"]))]:
            if key in ft:
                y=np.asarray(ft[key]).reshape(-1)*factor
                axs[1].plot(np.arange(1,len(y)+1),np.maximum(y,1e-12),label=label,lw=1.5)
        for ax,title in zip(axs,("Base Geometry-U-FNO training","Rollout-stability fine-tuning")):
            ax.set(title=title,xlabel="Epoch",ylabel="Loss (log scale)",yscale="log")
            ax.legend(frameon=False)
        fig.suptitle("Actual training histories saved by the Pi-CFO repository")
        save(fig,out/"05_training_convergence")


def collect_cache(args,root,output_cache):
    # These helpers and the model checkpoint layout are from bathymetry-picfo.
    import experiments.plot_final_cfo_vs_geometry_ufno as suite
    from experiments.plot_wb_bed_diagnostics import H5Archive
    from utils.bathy_data import load_bathymetry_dataset,require_split

    suite.RESOLUTION=64
    suite.DX=suite.DY=5/64
    suite.CELL_AREA=(5/64)**2
    suite.configure_diag()
    model_args=argparse.Namespace(cfo_ckpt_dir=str(root/args.cfo_ckpt),cfo_prefix="bathy_cfo",
                final_ckpt=str(root/args.final_ckpt),lambda_pde=.01,lambda_bed=.70,
                lambda_wb=.10,wb_eta0=1.5)
    methods,states=suite.build_models(model_args)
    dataset=load_bathymetry_dataset(root/args.id_data)
    sp=require_split(dataset,"test_id")
    truth=np.asarray(sp["q"][args.id_sample],dtype=np.float32)
    bed=np.asarray(sp["bathymetry"][args.id_sample],dtype=np.float32)
    if bed.ndim==2: bed=bed[...,None]
    id_preds={key:suite.run_id_rollout(methods[key],states[key],truth[None],bed[None],
                    steps_per_segment=4)[0] for key in ("cfo","final")}
    # ID HDF5 provides per-split physical times.
    time=np.asarray(sp["time"])
    if time.ndim>1: time=time[args.id_sample]

    gauss=H5Archive(root/args.gaussian_data)
    ood=H5Archive(root/args.ood_data)
    try:
        g=suite.evaluate_case(gauss,"hill_center",methods=methods,states=states,
                             sample_index=0,steps_per_segment=4)
        gd=g["data"]
        gauss_arrays={"gauss_truth":gd["terrain_q"],"gauss_cfo":g["models"]["cfo"]["hill"],
                      "gauss_final":g["models"]["final"]["hill"],"gauss_time":gd["time"]}
        ec=[];ef=[]
        for name in CASES:
            z=suite.evaluate_case(ood,name,methods=methods,states=states,
                                  sample_index=0,steps_per_segment=4)
            td=z["data"]["terrain_q"]
            ec.append(component_errors(td,z["models"]["cfo"]["hill"]))
            ef.append(component_errors(td,z["models"]["final"]["hill"]))
    finally:
        gauss.close();ood.close()
    arrays={"id_truth":truth,"id_cfo":id_preds["cfo"],"id_final":id_preds["final"],
            "id_time":time,"id_b":bed,"ood_cfo_errors":np.concatenate(ec),
            "ood_final_errors":np.concatenate(ef),**gauss_arrays}
    np.savez_compressed(output_cache,**arrays)
    print("Saved rollout cache",output_cache)
    return arrays


def main():
    parser=argparse.ArgumentParser(description="Five publication-style figures from Pi-CFO")
    parser.add_argument("--repo-root",default=".")
    parser.add_argument("--output",default="results/paper_figures")
    parser.add_argument("--cache",default="results/paper_figures/predictions_cache.npz")
    parser.add_argument("--reuse-cache",action="store_true")
    parser.add_argument("--id-data",default="data/shallow_water_bathy/swe_bathy_64_id.h5")
    parser.add_argument("--gaussian-data",default="data/shallow_water_bathy/gaussian_counterfactual_64.h5")
    parser.add_argument("--ood-data",default="data/shallow_water_bathy/swe_bathy_ood_64.h5")
    parser.add_argument("--id-sample",type=int,default=0)
    parser.add_argument("--cfo-ckpt",default="checkpoints/final_resolution_study/bathy_cfo/res64/seed0/best")
    parser.add_argument("--final-ckpt",default="checkpoints/rollout_stable/geometry_ufno/res64/K2_lamroll_0p1_lamhf_0/seed0/best")
    parser.add_argument("--base-history",default="")
    parser.add_argument("--ft-history",default="")
    args=parser.parse_args()
    root=Path(args.repo_root).expanduser().resolve()
    sys.path.insert(0,str(root))
    out=root/args.output;out.mkdir(parents=True,exist_ok=True)
    cache=root/args.cache;cache.parent.mkdir(parents=True,exist_ok=True)
    configure_style()
    make_workflow(out)
    if args.reuse_cache:
        if not cache.exists():raise FileNotFoundError(f"Cache not found: {cache}")
        with np.load(cache,allow_pickle=False) as d: arrays={k:np.array(d[k]) for k in d.files}
    else:
        arrays=collect_cache(args,root,cache)
    make_profiles(arrays,out)
    make_physics(arrays,out)
    make_error_vertical(arrays,out)
    def find_history(pattern,required_key):
        matches=[]
        for f in (root/"results").rglob(pattern):
            try:
                with np.load(f,allow_pickle=False) as d:
                    if required_key in d and "resolution" in d and int(d["resolution"])==64:
                        matches.append(f)
            except (OSError,ValueError,KeyError):
                pass
        return max(matches,key=lambda f:f.stat().st_mtime) if matches else Path("/missing_history")
    base=(root/args.base_history) if args.base_history else find_history("metrics.npz","cfo_loss")
    ft=(root/args.ft_history) if args.ft_history else find_history("training_summary.npz","rollout_loss")
    print("Base history:",base)
    print("Fine-tune history:",ft)
    make_histories(base,ft,out)
    print("Finished. Upload output PNG or PDF figures to Overleaf figures/.")

if __name__=="__main__":
    main()
