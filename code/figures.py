"""Draw Figures 1 through 6 from the archive and the model evaluation."""
import argparse
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from course_data import VEHICLES


VEHICLE = "#305CA4"
BACKGROUND = "#A9551B"
TEAL = "#08796F"
INK = "#183345"
GROUPS = ((1,"Vehicle",VEHICLE),(0,"Background",BACKGROUND))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
                     "axes.labelcolor":INK,"axes.edgecolor":"#B4C3C8","xtick.color":INK,
                     "ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","figure.facecolor":"white","savefig.facecolor":"white"})


def save(fig,folder,name):
    fig.savefig(folder/name,dpi=190,bbox_inches="tight",pad_inches=.13)
    plt.close(fig)


def image_axes(ax):
    ax.set(xticks=[],yticks=[])
    for edge in ax.spines.values():
        edge.set_visible(False)


def source_montage(archive, folder):
    """Show one labeled image per source class before the binary filter."""
    classes = [*sorted(VEHICLES), "pedestrian", "background"]
    missing = set(classes)
    images = {}
    with tarfile.open(archive, mode="r:") as tar:
        for member in tar:
            parts = member.name.lstrip("./").split("/")
            if (member.isfile() and len(parts) == 3 and parts[0] == "train"
                    and parts[1] in missing and parts[2].lower().endswith(".jpg")):
                with tar.extractfile(member) as payload, Image.open(payload) as image:
                    images[parts[1]] = ImageOps.pad(image.convert("RGB"), (180, 108),
                                                    method=Image.Resampling.BILINEAR, color="#EDF1F3")
                missing.remove(parts[1])
                if not missing:
                    break
            tar.members.clear()
    if missing:
        raise ValueError(f"No labeled image found for {', '.join(sorted(missing))}.")
    fig, axes = plt.subplots(3, 4, figsize=(9, 5), layout="constrained")
    for ax, label in zip(axes.flat, classes):
        image_axes(ax)
        ax.imshow(images[label])
        ax.set_title(label.replace("_", " ").capitalize(), fontsize=10)
    axes.flat[-1].axis("off")
    save(fig, folder, "01_source_categories.png")


def distributions(train,folder):
    fig, axes = plt.subplots(1,2,figsize=(8.4,3.25),layout="constrained")
    measurements = (("strength", 3, "Mean edge strength"), ("contrast",5,"Original contrast"))
    for ax,(col,width,name) in zip(axes,measurements):
        largest = int(np.ceil(train[col].max()/width))*width
        edges = np.arange(0,largest+width,width)
        for lab,cls,color in GROUPS:
            values = train.loc[train.label==lab,col].to_numpy()
            counts,edges = np.histogram(values,bins=edges)
            ax.stairs(100*counts/len(values),edges,color=color,lw=2,label=cls)
            ax.axvline(np.median(values),color=color,alpha=.72,ls=":",lw=1.4)
        ax.set(xlabel=name+" (gray levels)",xlim=(0,largest))
        ax.set_title(name,loc="left",fontsize=12)
    axes[0].set_ylabel("Share within the true class (%)")
    axes[1].legend(frameon=False)
    save(fig,folder,"03_edge_strength_and_contrast.png")



def edge_patterns(results,analysis,folder):
    values=100*np.load(results/"spatial_maps.npz")["maps"]
    fig,axes=plt.subplots(1,2,figsize=(6.6,3.05),layout="constrained")
    for ax,(lab,cls,color) in zip(axes,GROUPS):
        im=ax.imshow(values[lab],cmap="viridis",interpolation="nearest",vmin=0,vmax=values.max())
        ax.add_patch(Rectangle((1.5,1.5),4,4,fill=False,edgecolor="white",linestyle="--",lw=1.6))
        ax.set(xticks=[],yticks=[]);ax.set_title(cls,color=color)
        ax.set_xlabel(f"Center share {analysis['center_percent'][cls]:.1f}%")
    fig.colorbar(im,ax=axes,shrink=.88).set_label("Mean share per cell (%)")
    save(fig,folder,"04_edge_location.png")

def cue_plot(analysis,folder):
    data=analysis["single_cues"]
    fig,ax=plt.subplots(figsize=(7.4,3.3),layout="constrained")
    for i,r in enumerate(data):
        color=VEHICLE if r["higher_values_favor"]=="Vehicle" else BACKGROUND
        ax.hlines(i,.5,r["auc"],lw=3,color=color,alpha=.43)
        ax.scatter(r["auc"],i,s=65,color=color)
        ax.text(r["auc"]+.014,i,f"{r['auc']:.3f}",va="center",fontsize=10)
    ax.set(yticks=range(len(data)),yticklabels=[row["name"] for row in data],xlim=(.49,1),xlabel="Test AUC")
    ax.axvline(.5,color="#617480",ls=":",lw=1);ax.invert_yaxis()
    legend=[Line2D([],[],ls="",marker="o",color=c,label="Higher values favor "+s.lower()) for _,s,c in GROUPS]
    ax.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False,fontsize=8.5)
    save(fig,folder,"02_single_cue_ranking.png")


def confusion_matrix(analysis,folder):
    counts=np.array(analysis["test"][analysis["primary"]]["confusion"])[::-1,::-1]
    share=counts/counts.sum(axis=1,keepdims=True)
    fig,ax=plt.subplots(figsize=(5.8,3.0),layout="constrained")
    art=ax.imshow(share*100,cmap="Blues",vmin=0,vmax=100,aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{counts[i,j]:,}\n{share[i,j]:.1%}",ha="center",va="center",fontsize=13,
                    weight="bold",color="white" if share[i,j]>.6 else INK)
    classes=["Vehicle","Background"]
    ax.set(yticks=[0,1],yticklabels=classes,xticks=[0,1],xticklabels=classes,
           xlabel="Predicted class",ylabel="True class")
    fig.colorbar(art,ax=ax,shrink=.82).set_label("Share of true class (%)")
    save(fig,folder,"05_confusion_matrix.png")


def subtype_errors(analysis,folder):
    types=analysis["types"]
    fig,ax=plt.subplots(figsize=(7.9,3.65),layout="constrained")
    ax.barh(np.arange(len(types)),[r["error_rate"]*100 for r in types],color=VEHICLE,height=.65)
    for i,r in enumerate(types):
        ax.text(r["error_rate"]*100+.3,i,f"{r['error_rate']:.1%}",va="center",fontsize=8.7)
    overall=100*sum(row["missed"] for row in types)/sum(row["images"] for row in types)
    ax.axvline(overall,color="#263943",ls="--",lw=1.4,label=f"All vehicles ({overall:.1f}%)")
    ax.set(yticks=range(len(types)),yticklabels=[f"{r['source_type'].replace('_',' ')}  (n={r['images']:,})" for r in types],
           xlabel="Vehicle images called background (%)",xlim=(0,max(r["error_rate"] for r in types)*115))
    ax.invert_yaxis();ax.legend(frameon=False,fontsize=8.5,loc="lower right")
    save(fig,folder,"06_vehicle_type_errors.png")


def draw(root, archive):
    results = root/"results"
    folder = results/"figures"
    folder.mkdir(exist_ok=True)
    analysis = json.loads((results/"analysis.json").read_text(encoding="utf-8"))
    source_montage(archive, folder)
    cue_plot(analysis,folder)
    data = pd.read_parquet(results/"image_measurements.parquet",columns=["split","label","strength","contrast"])
    distributions(data[data.split=="train"],folder)
    edge_patterns(results,analysis,folder)
    confusion_matrix(analysis,folder)
    subtype_errors(analysis,folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    args = p.parse_args()
    draw(args.root.resolve(), args.archive.resolve())
