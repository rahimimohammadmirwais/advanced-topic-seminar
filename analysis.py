import pandas as pd, numpy as np, scanpy as sc, warnings, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Patch
from PIL import Image
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI, silhouette_score
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings('ignore'); Image.MAX_IMAGE_PIXELS=None
R='/home/claude/her2st/'; OUT='/home/claude/work/out/'; os.makedirs(OUT,exist_ok=True)
SEED=0; np.random.seed(SEED)
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'figure.dpi':110})

# %% [markdown]
# ## 1. Load data (expression matrix + spatial coordinates + H&E image)
# %%
c=pd.read_csv(R+'data/ST-cnts/H1.tsv.gz',sep='\t',index_col=0)
s=pd.read_csv(R+'data/ST-spotfiles/H1_selection.tsv',sep='\t',dtype={'pixel_x':str,'pixel_y':str})
s['id']=s.x.astype(str)+'x'+s.y.astype(str); s=s.set_index('id').loc[c.index]
ad=sc.AnnData(c.astype('float32')); ad.obs=s[['x','y','pixel_x','pixel_y']].copy()
ad.obs['pkey']=ad.obs.pixel_x+'x'+ad.obs.pixel_y
ad.obsm['spatial']=ad.obs[['pixel_x','pixel_y']].astype(float).values
print('raw spots x genes:',ad.shape)
lab=pd.read_csv(R+'res/ST-cluster/lbl/H1-cluster-annotation.tsv.gz',sep='\t',index_col=0)
ad.obs['ref']=ad.obs.pkey.map(lab.label)           # authors' reference cluster (patient-level), NaN if absent
mt=[g for g in ad.var_names if g.startswith('MT-')]; print('mitochondrial genes in matrix:',len(mt))

# %% [markdown]
# ## 2. Quality control
# %%
sc.pp.calculate_qc_metrics(ad,inplace=True)
n0=ad.n_obs; g0=ad.n_vars
MIN_GENES,MIN_COUNTS,MIN_CELLS=200,300,3
keep=(ad.obs.n_genes_by_counts>=MIN_GENES)&(ad.obs.total_counts>=MIN_COUNTS)
fig,ax=plt.subplots(1,3,figsize=(10,2.8))
ax[0].hist(ad.obs.total_counts,60,color='#4c78a8'); ax[0].axvline(MIN_COUNTS,color='r',ls='--'); ax[0].set_xlabel('Total UMI counts / spot'); ax[0].set_ylabel('Spots')
ax[1].hist(ad.obs.n_genes_by_counts,60,color='#59a14f'); ax[1].axvline(MIN_GENES,color='r',ls='--'); ax[1].set_xlabel('Detected genes / spot')
ax[2].scatter(ad.obs.total_counts,ad.obs.n_genes_by_counts,s=6,c=np.where(keep,'#4c78a8','#e15759')); ax[2].set_xlabel('Total UMI counts'); ax[2].set_ylabel('Detected genes')
fig.suptitle('Figure 1. QC metrics (red dashed = filtering thresholds; red points = removed)',y=1.03); fig.tight_layout(); fig.savefig(OUT+'fig1_qc.png',dpi=200,bbox_inches='tight'); plt.close()
qc_before=ad.obs[['total_counts','n_genes_by_counts']].describe().round(1)
ad=ad[keep].copy(); sc.pp.filter_genes(ad,min_cells=MIN_CELLS)
print(f'spots {n0} -> {ad.n_obs}; genes {g0} -> {ad.n_vars}')
qc_before.to_csv(OUT+'qc_summary_before_filtering.csv')

# %% [markdown]
# ## 3. Preprocessing: normalise, log, HVG, scale, PCA, neighbours, UMAP
# %%
ad.layers['counts']=ad.X.copy()
sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad)
ad.layers['lognorm']=ad.X.copy()
sc.pp.highly_variable_genes(ad,flavor='seurat',n_top_genes=2000)
sc.pp.scale(ad,max_value=10); sc.tl.pca(ad,n_comps=30,random_state=SEED)
sc.pp.neighbors(ad,n_neighbors=15,n_pcs=20,random_state=SEED)
sc.tl.umap(ad,random_state=SEED)

# %% [markdown]
# ## 4. Clustering (Leiden). Resolution sweep reported; final resolution chosen a priori for interpretability (not to maximise ARI).
# %%
m=ad.obs.ref.notna().values; sweep=[]
for r in [0.3,0.5,0.8,1.0]:
    sc.tl.leiden(ad,resolution=r,key_added=f'leiden_{r}',random_state=SEED,flavor='igraph',n_iterations=2,directed=False)
    sweep.append(dict(resolution=r,n_clusters=ad.obs[f'leiden_{r}'].nunique(),
                      silhouette=round(silhouette_score(ad.obsm['X_pca'][:,:20],ad.obs[f'leiden_{r}']),3) if ad.obs[f'leiden_{r}'].nunique()>1 else np.nan,
                      ARI_vs_ref=round(ARI(ad.obs.ref[m],ad.obs[f'leiden_{r}'][m]),3),NMI_vs_ref=round(NMI(ad.obs.ref[m],ad.obs[f'leiden_{r}'][m]),3)))
sweep=pd.DataFrame(sweep); print(sweep.to_string(index=False)); sweep.to_csv(OUT+'resolution_sweep.csv',index=False)
RES=0.8; ad.obs['cluster']=ad.obs[f'leiden_{RES}'].astype(str)
sizes=ad.obs.cluster.value_counts().sort_index(); print(sizes); sizes.rename('n_spots').to_csv(OUT+'cluster_sizes.csv')

# %% [markdown]
# ## 5. Marker genes and region annotation
# %%
b=ad.copy(); b.X=b.layers['lognorm'].copy()
sc.tl.rank_genes_groups(b,'cluster',method='wilcoxon',n_genes=25,use_raw=False)
top=pd.DataFrame(b.uns['rank_genes_groups']['names']).head(10); print(top.to_string())
sc.tl.rank_genes_groups(b,'cluster',method='wilcoxon',n_genes=ad.n_vars,use_raw=False)
rows=[]
for k in sorted(ad.obs.cluster.unique()):
    d=sc.get.rank_genes_groups_df(b,group=k); d=d[(d.logfoldchanges>0.5)&(d.pvals_adj<0.05)].head(25); d['cluster']=k; rows.append(d)
pd.concat(rows).to_csv(OUT+'de_markers_by_cluster.csv',index=False)
sets={'Tumour/epithelial':['ERBB2','GRB7','CD24','MGP','KRT8','KRT18','KRT19','EPCAM','MUC1'],
      'Plasma/B (Ig)':['IGKC','IGHG1','IGHG3','IGHG4','IGHA1','JCHAIN','MZB1'],
      'T/lymphoid':['CD3E','CD2','CD52','PTPRC','IL7R','TRBC1'],
      'Antigen-presenting':['CD74','HLA-DRA','HLA-DRB1','HLA-DPA1','HLA-DPB1'],
      'Stroma/fibroblast':['COL1A1','COL1A2','COL3A1','DCN','LUM','SPARC'],
      'Adipose':['FABP4','ADIPOQ','PLIN1','ADH1B','CFD','PLIN4'],
      'Normal gland':['APOD','AZGP1','SLPI','KRT15','SCGB3A1','LTF']}
for k,g in sets.items():
    g=[x for x in g if x in ad.var_names]; ad.obs['score_'+k]=np.asarray(ad.layers['lognorm'][:,[ad.var_names.get_loc(x) for x in g]].mean(1)).ravel()
score_tab=ad.obs.groupby('cluster')[[c_ for c_ in ad.obs if c_.startswith('score_')]].mean().round(2); score_tab.columns=[x[6:] for x in score_tab.columns]
print(score_tab.to_string()); score_tab.to_csv(OUT+'signature_scores_by_cluster.csv')

# %%
ANN={'0':'Adipose region','1':'Immune-enriched (lymphoid/myeloid; mixed)','2':'Immune-enriched (plasma-cell rich; mixed with epithelium)',
     '3':'Tumour-enriched region','4':'Immune-enriched (antigen-presenting/T-cell; mixed with stroma and tumour)','5':'Normal-like breast gland (luminal/ductal)'}
SHORT={'0':'Adipose','1':'Immune (lymphoid/myeloid) mixed','2':'Immune (plasma) mixed','3':'Tumour-enriched','4':'Immune (APC/T) mixed','5':'Normal-like gland'}
ad.obs['region']=ad.obs.cluster.map(SHORT)
order=[SHORT[k] for k in sorted(SHORT)]
pal=dict(zip(order,['#f2cf5b','#4c78a8','#9ecae9','#d62728','#76b7b2','#59a14f']))
REFN={0:'immune: B/plasma',1:'cancer',2:'breast glands',3:'adipose',4:'immune: APC/B/T'}
ad.obs['ref_label']=ad.obs.ref.map(REFN)

# %% [markdown]
# ## 6. Evaluation vs authors' reference annotation (expression-cluster based, annotated by the paper's authors; not independent pathologist labels)
# %%
mm=ad.obs.ref.notna().values; y=ad.obs.ref[mm].astype(int)
ev={'n_spots_with_reference':int(mm.sum()),'ARI_clusters_vs_reference':ARI(y,ad.obs.cluster[mm]),'NMI_clusters_vs_reference':NMI(y,ad.obs.cluster[mm])}
# collapse both sides to broad domains (tumour / immune / gland / adipose)
broad_mine=ad.obs.region.map({'Adipose':'adipose','Immune (lymphoid/myeloid) mixed':'immune','Immune (plasma) mixed':'immune','Tumour-enriched':'tumour','Immune (APC/T) mixed':'immune','Normal-like gland':'gland'})
broad_ref=ad.obs.ref.map({0:'immune',1:'tumour',2:'gland',3:'adipose',4:'immune'})
ev['ARI_broad_domains']=ARI(broad_ref[mm],broad_mine[mm]); ev['NMI_broad_domains']=NMI(broad_ref[mm],broad_mine[mm])
# spatial coherence: fraction of 6 nearest spatial neighbours sharing the same cluster vs. label-permutation null
xy=ad.obsm['spatial']; nn=NearestNeighbors(n_neighbors=7).fit(xy); idx=nn.kneighbors(xy)[1][:,1:]
lab_=ad.obs.cluster.to_numpy(dtype=str); coh=(lab_[idx]==lab_[:,None]).mean()
rng=np.random.default_rng(SEED); perm=[]
for _ in range(200):
    p=rng.permutation(lab_); perm.append((p[idx]==p[:,None]).mean())
ev['spatial_coherence_observed']=coh; ev['spatial_coherence_permutation_mean']=float(np.mean(perm))
ev['silhouette_PCA20']=silhouette_score(ad.obsm['X_pca'][:,:20],ad.obs.cluster)
ev={k:(round(float(v),3) if isinstance(v,(float,np.floating)) else v) for k,v in ev.items()}; print(ev); pd.Series(ev).to_csv(OUT+'evaluation_metrics.csv',header=['value'])
ct=pd.crosstab(ad.obs.cluster[mm].map(lambda k:f'{k}: {SHORT[k]}'),ad.obs.ref_label[mm]); print(ct.to_string()); ct.to_csv(OUT+'confusion_matrix_vs_reference.csv')

# %% [markdown]
# ## 7. Figures
# %%
im=Image.open(R+'data/ST-imgs/H/H1/HE_BT24044_D2.jpg').convert('RGB'); W,H=im.size; f=2000/max(W,H)
small=im.resize((int(W*f),int(H*f)),Image.LANCZOS); imarr=np.asarray(small)
d_nn=np.median(NearestNeighbors(n_neighbors=2).fit(xy).kneighbors(xy)[0][:,1])*f
def spatial(ax,vals,colors=None,cmap=None,vmin=None,vmax=None,alpha=0.8):
    ax.imshow(imarr); p=xy*f
    ec=EllipseCollection(widths=d_nn*0.9,heights=d_nn*0.9,angles=0,units='xy',offsets=p,transOffset=ax.transData,alpha=alpha,linewidths=0)
    if colors is not None: ec.set_facecolor(colors)
    else: ec.set_array(np.asarray(vals)); ec.set_cmap(cmap); ec.set_clim(vmin,vmax)
    ax.add_collection(ec); ax.set_xlim(p[:,0].min()-30,p[:,0].max()+30); ax.set_ylim(p[:,1].max()+30,p[:,1].min()-30); ax.set_xticks([]); ax.set_yticks([]); return ec
# Fig 2 UMAP
fig,ax=plt.subplots(1,2,figsize=(10,4.2)); U=ad.obsm['X_umap']
for k in order: mk=ad.obs.region==k; ax[0].scatter(U[mk,0],U[mk,1],s=10,c=pal[k],label=k)
ax[0].set_title('Leiden clusters (res 0.8), coloured by region label'); ax[0].set_xlabel('UMAP1'); ax[0].set_ylabel('UMAP2'); ax[0].legend(fontsize=7,markerscale=1.5,frameon=False,loc='best')
rc={0:'#aec7e8',1:'#d62728',2:'#59a14f',3:'#f2cf5b',4:'#17becf'}
for k,v in REFN.items():
    mk=ad.obs.ref==k; ax[1].scatter(U[mk,0],U[mk,1],s=10,c=rc[k],label=v)
ax[1].scatter(U[~mm,0],U[~mm,1],s=10,c='lightgrey',label='no reference'); ax[1].set_title("Same UMAP, authors' reference labels"); ax[1].set_xlabel('UMAP1'); ax[1].set_ylabel('UMAP2'); ax[1].legend(fontsize=7,markerscale=1.5,frameon=False)
fig.suptitle('Figure 2. UMAP of 612 spots. UMAP shows expression structure only; it does not validate annotation accuracy.',y=1.01,fontsize=9); fig.tight_layout(); fig.savefig(OUT+'fig2_umap.png',dpi=200,bbox_inches='tight'); plt.close()
# Fig 3 spatial
fig,ax=plt.subplots(1,3,figsize=(15,5.3))
ax[0].imshow(imarr); ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].set_title('H&E section (H1)')
spatial(ax[1],None,colors=ad.obs.region.map(pal).values); ax[1].set_title('Annotated spatial regions (this analysis)')
ax[1].legend(handles=[Patch(color=pal[k],label=f'{k}  (n={int((ad.obs.region==k).sum())})') for k in order],fontsize=7,loc='lower left',framealpha=.9)
rcol=ad.obs.ref.map(rc).fillna('lightgrey').values; spatial(ax[2],None,colors=rcol); ax[2].set_title("Authors' reference clusters")
ax[2].legend(handles=[Patch(color=rc[k],label=v) for k,v in REFN.items()],fontsize=7,loc='lower left',framealpha=.9)
fig.suptitle('Figure 3. Spatial mapping of annotated regions on the H&E image (spots drawn at their pixel coordinates).',y=0.98); fig.tight_layout(); fig.savefig(OUT+'fig3_spatial.png',dpi=170,bbox_inches='tight'); plt.close()
# Fig 4 dotplot
genes=['ERBB2','GRB7','CD24','MGP','KRT19','IGKC','IGHG1','JCHAIN','CD52','CD74','HLA-DRA','TRBC1','FABP4','ADH1B','CFD','APOD','AZGP1','SLPI','COL1A1','DCN']
genes=[g for g in genes if g in ad.var_names]
b.obs['region']=ad.obs.region.astype('category').cat.reorder_categories(order)
dp=sc.pl.dotplot(b,genes,groupby='region',standard_scale='var',return_fig=True,show=False,title='Figure 4. Marker genes by region (dot size = % spots expressing; colour = scaled mean log-expression)')
dp.savefig(OUT+'fig4_dotplot.png',dpi=200,bbox_inches='tight'); plt.close('all')
# Fig 5 feature plots on tissue
fp=['ERBB2','FABP4','IGKC','HLA-DRA','APOD','COL1A1']; fig,ax=plt.subplots(2,3,figsize=(13,8.6))
for a,g in zip(ax.ravel(),fp):
    v=np.asarray(ad.layers['lognorm'][:,ad.var_names.get_loc(g)]).ravel(); e=spatial(a,v,cmap='magma_r',vmin=0,vmax=np.percentile(v,99)); a.set_title(g); fig.colorbar(e,ax=a,fraction=.04,pad=.01,label='log-norm expr.')
fig.suptitle('Figure 5. Spatial expression of marker genes (FeaturePlot-style) on the H&E section.',y=0.99); fig.tight_layout(); fig.savefig(OUT+'fig5_featureplots.png',dpi=160,bbox_inches='tight'); plt.close()
# Fig 6 confusion heatmap
fig,ax=plt.subplots(figsize=(5.4,3.8)); im_=ax.imshow(ct.values,cmap='Blues'); ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns,rotation=35,ha='right',fontsize=7)
ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index,fontsize=7)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]): ax.text(j,i,ct.values[i,j],ha='center',va='center',fontsize=8,color='white' if ct.values[i,j]>ct.values.max()/2 else 'black')
ax.set_title('Figure 6. This analysis (rows) vs authors\' reference (columns)',fontsize=8); fig.tight_layout(); fig.savefig(OUT+'fig6_confusion.png',dpi=200,bbox_inches='tight'); plt.close()

# %% [markdown]
# ## 8. Annotation table and saved objects
# %%
ann=pd.DataFrame({'cluster_id':sorted(ANN),'n_spots':[int(sizes[k]) for k in sorted(ANN)],'region_label':[ANN[k] for k in sorted(ANN)]})
ann.to_csv(OUT+'annotation_table_draft.csv',index=False)
ad.obs.columns=[x.replace('/','_') for x in ad.obs.columns]
ad.write_h5ad(OUT+'H1_processed.h5ad'); print('done')
