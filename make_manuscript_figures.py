"""Makes the manuscript figures (Figures 1-3, S1) from the outputs of never_tested_model.py.
Run after never_tested_model.py:  python make_manuscript_figures.py"""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, shutil
import os
HERE=os.path.dirname(os.path.abspath(__file__)); O=os.path.join(HERE,"outputs"); F=os.path.join(O,"manuscript_figures")
os.makedirs(F,exist_ok=True)
# Figure 1 flow
fig,ax=plt.subplots(figsize=(6.5,5.2)); ax.axis("off")
boxes=[(0.5,0.9,"Household members aged 15+ eligible in sampled households\nRUPHIA 2021 (n = 2,999)*"),
       (0.5,0.62,"Completed individual interview\n(n = 2,777)"),
       (0.5,0.34,"Analytic sample\n(n = 2,770; 40 enumeration areas)"),
       (0.25,0.08,"Ever tested for HIV\n(n = 1,965)"),(0.75,0.08,"Never tested for HIV\n(n = 805; weighted 31.0%)")]
for x,yv,t in boxes: ax.text(x,yv,t,ha="center",va="center",fontsize=9,bbox=dict(boxstyle="round,pad=0.5",fc="white",ec="black"))
ax.text(0.86,0.76,"Not interviewed (n = 222)",ha="center",fontsize=8,bbox=dict(boxstyle="round",fc="#f2f2f2",ec="grey"))
ax.text(0.86,0.48,"Missing HIV testing history\n(n = 7)",ha="center",fontsize=8,bbox=dict(boxstyle="round",fc="#f2f2f2",ec="grey"))
for y1,y2 in [(0.85,0.67),(0.57,0.39)]: ax.annotate("",xy=(0.5,y2),xytext=(0.5,y1),arrowprops=dict(arrowstyle="->"))
ax.annotate("",xy=(0.25,0.13),xytext=(0.45,0.29),arrowprops=dict(arrowstyle="->")); ax.annotate("",xy=(0.75,0.13),xytext=(0.55,0.29),arrowprops=dict(arrowstyle="->"))
ax.annotate("",xy=(0.70,0.76),xytext=(0.5,0.76),arrowprops=dict(arrowstyle="->")); ax.annotate("",xy=(0.70,0.48),xytext=(0.5,0.48),arrowprops=dict(arrowstyle="->"))
ax.text(0,-0.04,"*Eligible participants aged 15+ as reported in the RUPHIA 2021 final report (Ministry of Health, 2024).",fontsize=7)
plt.savefig(F+"/Figure1_participant_flow.png",dpi=300,bbox_inches="tight"); plt.close()
# Figure 2 copy
shutil.copy(O+"/fig1_roc_pr_calibration.png",F+"/Figure2_ROC_PR_calibration.png")
shutil.copy(O+"/fig2_shap_beeswarm.png",F+"/FigureS1_SHAP_beeswarm.png")
# Figure 3 forest
t=pd.read_csv(O+"/table2_weighted_logistic_adjusted_odds_ratios.csv",index_col=0).drop("const")
t=t[~t.index.str.contains("Missing|pregnancy missing")]
lab=[i.replace("_"," ").replace(": ",": ").replace("not in last 12m","not in last 12 months").replace(" 12m"," (12 months)").replace("phq2 over3","PHQ-2 >3").replace("gad2 over3","GAD-2 >3").replace("Two plus","Two or more").replace("two plus","two or more") for i in t.index]; lab=[l[0].upper()+l[1:] for l in lab][::-1]; t=t.iloc[::-1]
fig,ax=plt.subplots(figsize=(7.5,8.5))
yy=np.arange(len(t)); ax.errorbar(t.aOR,yy,xerr=[t.aOR-t.lo95,t.hi95-t.aOR],fmt="s",color="#1f4e79",ms=4,capsize=2,lw=1)
ax.axvline(1,color="grey",ls="--",lw=0.8); ax.set_xscale("log"); ax.set_yticks(yy); ax.set_yticklabels(lab,fontsize=7.5)
ax.set_xlabel("Adjusted odds ratio of never testing (log scale, 95% CI)"); ax.set_xticks([0.25,0.5,1,2,4,8]); ax.set_xticklabels(["0.25","0.5","1","2","4","8"]); import matplotlib.ticker as mt; ax.xaxis.set_minor_formatter(mt.NullFormatter())
plt.tight_layout(); plt.savefig(F+"/Figure3_forest_plot_aOR.png",dpi=300); plt.close()
