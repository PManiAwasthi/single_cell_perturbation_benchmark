"""Main Table 2 (metric robustness summary) + one supplementary metric figure."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O='results/metric_robustness/'; F='results/figures/'
plt.rcParams.update({'figure.dpi':200,'font.size':7.5,'axes.grid':True,'grid.alpha':.22,
                     'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
NAME={'additive_model':'Additive','no_change':'No-change','geneformer':'Geneformer','gears':'GEARS',
      'scgpt':'scGPT','scfoundation':'scFoundation','scbert':'scBERT','uce':'UCE','cpa':'CPA'}
DEEP=['geneformer','gears','scbert','uce','scfoundation','scgpt','cpa']
mc=pd.read_csv(O+'metric_comparison.csv')
nc=pd.read_csv(O+'residual_space_vs_nochange.csv').set_index('method')
cons=pd.read_csv(O+'metric_per_seed_consistency.csv')

META={'mse':('E1','overall error','lower'),'mae':('E1','overall error','lower'),
      'pearson_dctrl':('E2','control-relative response','higher'),
      'r2_dctrl':('E2','control-relative response','higher'),
      'r2_dadd':('E3','additive-residual error','higher'),
      'pearson_dadd':('E4','residual shape','higher')}
rows=[]
for k,(est,desc,dirn) in META.items():
    d=mc[mc.metric==k].set_index('method')
    add=d.loc['additive_model','estimate']
    dd=d.loc[[m for m in DEEP]]
    best=(dd.estimate.idxmin() if dirn=='lower' else dd.estimate.idxmax())
    nfav=int(dd.favours_model.sum())
    seeds=cons[(cons.metric==k)&(cons.method.isin(DEEP))].n_seeds_favouring_model.sum()
    rows.append(dict(metric=k,estimand=est,question=desc,direction=dirn,
        additive=round(add,4) if np.isfinite(add) else np.nan,
        best_deep_model=NAME[best],best_value=round(dd.loc[best,'estimate'],4),
        n_models_favoured=nfav,n_model_seed_favoured=int(seeds),
        interpretation=''))
t2=pd.DataFrame(rows)
t2.loc[t2.metric=='mse','interpretation']='Additive best; every deep-model CI strictly negative'
t2.loc[t2.metric=='mae','interpretation']='Additive best; outlier-robust, same conclusion'
t2.loc[t2.metric=='pearson_dctrl','interpretation']='Additive best by a wide margin; the shape metric raised in the rebuttal literature does not reverse the result'
t2.loc[t2.metric=='r2_dctrl','interpretation']='Additive best; equals 1 - MSE_model/MSE_no-change'
t2.loc[t2.metric=='r2_dadd','interpretation']='All deep models negative (worse than additive); equals 1 - MSE_model/MSE_additive'
t2.loc[t2.metric=='pearson_dadd','interpretation']='DEGENERATE-REFERENCE DIAGNOSTIC: additive predicts zero residual so its value (-0.0122) is archive noise. Meaningful null is no-change (0.3700); only scBERT/UCE exceed it (+0.040 [+0.010,+0.070])'
t2.to_csv(O+'table2_metric_robustness.csv',index=False)
print(t2[['metric','estimand','additive','best_deep_model','best_value','n_models_favoured','n_model_seed_favoured']].to_string(index=False))

# ---- supplementary figure -----------------------------------------------
fig,ax=plt.subplots(1,3,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1.5,1.0,1.0],wspace=.42))
MET=['mse','mae','pearson_dctrl','r2_dctrl','r2_dadd']
lab={'mse':'MSE\n(E1)','mae':'MAE\n(E1)','pearson_dctrl':'Pearson\n$\Delta$ctrl (E2)',
     'r2_dctrl':'R$^2$\n$\Delta$ctrl (E2)','r2_dadd':'R$^2$\n$\Delta$add (E3)'}
x=np.arange(len(MET)); w=.115
cols=plt.cm.tab10(np.linspace(0,1,10))
for i,m in enumerate(DEEP):
    v=[mc[(mc.metric==k)&(mc.method==m)].advantage_vs_additive.iloc[0] for k in MET]
    lo=[mc[(mc.metric==k)&(mc.method==m)].ci_lo.iloc[0] for k in MET]
    hi=[mc[(mc.metric==k)&(mc.method==m)].ci_hi.iloc[0] for k in MET]
    vv=[np.sign(a)*min(abs(a),1.2) for a in v]
    ax[0].bar(x+(i-3)*w,vv,w,color=cols[i],ec='k',lw=.3,label=NAME[m])
ax[0].axhline(0,color='k',lw=1.2)
ax[0].set(xticks=x,xticklabels=[lab[k] for k in MET],ylabel='advantage vs additive\n(clipped at $\pm$1.2)',ylim=(-1.35,.25))
ax[0].set_title('Every deep model is behind the additive baseline on all five metrics\n(0 of 35 model $\times$ metric tests favours a model)',fontsize=7.2,pad=6)
ax[0].legend(fontsize=5.4,ncol=4,loc='lower center')
d=mc[mc.metric=='pearson_dctrl'].set_index('method')
ms=['additive_model']+DEEP[:-1]+['cpa']
ax[1].barh(range(len(ms)),[d.loc[m,'estimate'] for m in ms],.62,
           color=['#000000']+[cols[i] for i in range(len(ms)-1)],ec='k',lw=.4)
ax[1].set(yticks=range(len(ms)),yticklabels=[NAME[m] for m in ms],xlabel=r'Pearson($\Delta$ctrl)')
ax[1].set_title('E2: the rebuttal-family shape metric\nadditive 0.893 vs best model 0.778',fontsize=7.2,pad=6)
ms2=[m for m in DEEP]
ax[2].barh(range(len(ms2)),nc.loc[ms2,'advantage_vs_no_change'],.62,
           color=['#2e7d32' if nc.loc[m,'beats_no_change'] else '#8898a8' for m in ms2],ec='k',lw=.4,
           xerr=[nc.loc[ms2,'advantage_vs_no_change']-nc.loc[ms2,'ci_lo'],
                 nc.loc[ms2,'ci_hi']-nc.loc[ms2,'advantage_vs_no_change']],
           error_kw=dict(lw=.7,capsize=1.6))
ax[2].axvline(0,color='k',lw=1.1)
ax[2].set(yticks=range(len(ms2)),yticklabels=[NAME[m] for m in ms2],
          xlabel=r'Pearson($\Delta$add) $-$ no-change null')
ax[2].set_title('E4 against the meaningful null (0.3700)\nonly scBERT/UCE clear it',fontsize=7.2,pad=6)
fig.savefig(F+'FigureS_metric_robustness.png',bbox_inches='tight'); plt.close(fig)
print('supplementary metric figure written')
