"""Rebuild all figures from the delivered measurements, examples, and results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from gallery import display_original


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


def save_pairs(results, analysis):
    """Keep each original and the HOG view from its ID on the same panel."""
    folder = results/"hog_pairs"
    folder.mkdir(exist_ok=True)
    gallery = np.load(results/"hog_gallery.npz")
    by_id = dict(zip(gallery["image_ids"].tolist(), gallery["views"]))
    limit = float(gallery["ceiling"])
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 19)
    for entry in analysis["examples"]:
        key = entry["image_id"]
        with Image.open(results/"example_rgb"/(key+".png")) as source:
            rgb = source.convert("RGB")
        response = np.uint8(255*np.clip(by_id[key]/limit, 0, 1))
        original = display_original(rgb)
        visual = Image.fromarray(response).resize((190,190), Image.Resampling.NEAREST).convert("RGB")
        panel = Image.new("RGB", (492,227),"white")
        pen = ImageDraw.Draw(panel)
        pen.rounded_rectangle((0,30,247,224),radius=4,fill="#EDF1F3")
        panel.paste(original,((248-original.width)//2,32+(190-original.height)//2))
        panel.paste(visual,(276,32))
        pen.text((124,14),"Image",font=font,fill=INK,anchor="mm")
        pen.text((371,14),"HOG",font=font,fill=INK,anchor="mm")
        panel.save(folder/(key+".png"),optimize=True)


def draw_gallery(records, results, folder, file, kind):
    training = kind != "Decision gallery"
    ncol = 3 if training else 2
    rows = len(records)//ncol
    fig, axes = plt.subplots(rows,ncol,figsize=(10.2,rows*(1.61 if training else 2.12)),squeeze=False)
    fig.subplots_adjust(left=.015,right=.985,top=.953,bottom=.012,hspace=.32,wspace=.10)
    labels = {"car":"Car","pickup_truck":"Pickup truck","bus":"Bus","motorcycle":"Motorcycle","bicycle":"Bicycle",
              "work_van":"Work van","articulated_truck":"Articulated truck","single_unit_truck":"Single-unit truck",
              "non-motorized_vehicle":"Non-motorized vehicle"}
    for ax, r in zip(axes.flat,records):
        image_axes(ax)
        with Image.open(results/"hog_pairs"/(r["image_id"]+".png")) as pair:
            ax.imshow(np.asarray(pair))
        if kind == "Vehicle gallery":
            title = f"{labels[r['source_type']]}  |  edge {r['strength']:.1f}"
            color = VEHICLE
        elif kind == "Background gallery":
            title = f"Percentile {int(r['percentile'])}  |  edge {r['strength']:.1f}"
            color = BACKGROUND
        else:
            true, predicted = r["true_class"].lower(), r["prediction"].lower()
            title = f"{true.capitalize()} called {predicted}  |  {r['vehicle_score']:.3f}"
            color = VEHICLE if true == "vehicle" else BACKGROUND
        ax.set_title(title,color=color,fontsize=10.4,pad=2)
    save(fig,folder,file)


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
    save(fig,folder,"05_single_cue_ranking.png")


def outcomes(analysis,folder):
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
    save(fig,folder,"06_test_decisions.png")
    table=pd.DataFrame(analysis["thresholds"])
    fig,ax=plt.subplots(figsize=(7.1,3.1),layout="constrained")
    ax.plot(table.threshold,100*table.vehicle_miss_rate,color=VEHICLE,lw=2.3,marker="o",label="Vehicle called background")
    ax.plot(table.threshold,100*table.background_false_rate,color=BACKGROUND,lw=2.3,marker="s",label="Background called vehicle")
    ax.axvline(.5,color="#607582",ls=":",lw=1.4)
    ax.set(xticks=table.threshold,xlabel="Minimum score for a vehicle decision",ylabel="Errors within the true class (%)",ylim=(0,None))
    ax.legend(frameon=False,fontsize=9,loc="lower center",bbox_to_anchor=(.5,1),ncol=2);ax.grid(axis="y",alpha=.22)
    save(fig,folder,"09_decision_threshold.png")


def subtype_errors(analysis,folder):
    types=analysis["types"]
    fig,ax=plt.subplots(figsize=(7.9,3.65),layout="constrained")
    ax.barh(np.arange(len(types)),[r["error_rate"]*100 for r in types],color=VEHICLE,height=.65)
    for i,r in enumerate(types):
        ax.text(r["error_rate"]*100+.3,i,f"{r['error_rate']:.1%}",va="center",fontsize=8.7)
    overall=analysis["thresholds"][4]["vehicle_miss_rate"]*100
    ax.axvline(overall,color="#263943",ls="--",lw=1.4,label=f"All vehicles ({overall:.1f}%)")
    ax.set(yticks=range(len(types)),yticklabels=[f"{r['source_type'].replace('_',' ')}  (n={r['images']:,})" for r in types],
           xlabel="Vehicle images called background (%)",xlim=(0,max(r["error_rate"] for r in types)*115))
    ax.invert_yaxis();ax.legend(frameon=False,fontsize=8.5,loc="lower right")
    save(fig,folder,"08_vehicle_type_errors.png")


def draw(root):
    results = root/"results"
    folder = results/"figures"
    folder.mkdir(exist_ok=True)
    analysis = json.loads((results/"analysis.json").read_text(encoding="utf-8"))
    save_pairs(results,analysis)
    for kind,file in (("Vehicle gallery","01_vehicle_hog.png"),
                      ("Background gallery","02_background_hog.png"),
                      ("Decision gallery","07_decision_hog.png")):
        records = [r for r in analysis["examples"] if r["gallery"] == kind]
        draw_gallery(records,results,folder,file,kind)
    data = pd.read_parquet(results/"image_measurements.parquet",columns=["split","label","strength","contrast"])
    distributions(data[data.split=="train"],folder)
    edge_patterns(results,analysis,folder)
    cue_plot(analysis,folder)
    outcomes(analysis,folder)
    subtype_errors(analysis,folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    draw(p.parse_args().root.resolve())
