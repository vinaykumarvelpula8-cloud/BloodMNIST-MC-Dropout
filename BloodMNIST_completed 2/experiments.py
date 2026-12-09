# %% Imports and reproducibility
"""BloodMNIST benchmark: Week 6 CNN and Monte Carlo Dropout.
Run from the repository root: python experiments.py
No test samples are used to select hyperparameters. Only official NPZ is accepted.
"""
import copy
import hashlib
import itertools
import json
import os
import platform
import random
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, log_loss, roc_auc_score, roc_curve, classification_report)
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ['Basophil', 'Eosinophil', 'Erythroblast', 'Immature granulocytes',
           'Lymphocyte', 'Monocyte', 'Neutrophil', 'Platelet']
SHORT = ['Baso', 'Eos', 'Eryth', 'ImmG', 'Lymph', 'Mono', 'Neut', 'Plate']
MODES = ['A: SimpleCNN', 'B: Dropout deterministic', 'C: MC Dropout']
COLORS = ['#566578', '#1f7894', '#c16d35']

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def md5sum(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'md5').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.md5(f.read()).hexdigest()


def obtain_data(cfg, root):
    d = cfg['dataset']; path = root / d['file']; path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix('.tmp')
        try:
            print('Downloading official BloodMNIST archive...', flush=True)
            with urllib.request.urlopen(d['url'], timeout=90) as response, open(temp, 'wb') as f:
                while chunk := response.read(1024 * 1024): f.write(chunk)
            if md5sum(temp) != d['md5']: raise ValueError('Downloaded archive checksum mismatch')
            temp.replace(path)
        except Exception as e:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f'Cannot download BloodMNIST. Download {d["url"]} in a browser and place it at {path}.') from e
    if md5sum(path) != d['md5']:
        raise ValueError('Dataset checksum mismatch. Replace with the official 28-pixel BloodMNIST archive.')
    with np.load(path, allow_pickle=False) as z:
        arrays = {split: (z[f'{split}_images'].copy(), z[f'{split}_labels'].reshape(-1).copy())
                  for split in ['train','val','test']}
    for split, n in [('train',11959),('val',1712),('test',3421)]:
        x,y = arrays[split]
        assert x.shape == (n,28,28,3) and x.dtype == np.uint8 and len(y)==n
        assert np.array_equal(np.unique(y), np.arange(8)), split
    return arrays


def dataset_from_arrays(x, y):
    # Equivalent to ToTensor followed by Normalize(mean=.5, std=.5) for each RGB channel.
    return TensorDataset(torch.from_numpy(x).permute(0,3,1,2).contiguous().float().div_(127.5).sub_(1),
                         torch.from_numpy(y).reshape(-1).long())


def loader(ds, cfg, shuffle=False, seed=0):
    return DataLoader(ds, batch_size=cfg['training']['batch_size'], shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)

# %% CNN architecture and training
class SimpleCNN(nn.Module):
    """Week 6 SimpleCNN adapted to RGB and eight classes; p=0 is the baseline."""
    def __init__(self, channels=3, classes=8, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(channels,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32*7*7,128), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(128,classes))
    def forward(self,x):
        return self.classifier(self.features(x))


def model_for(cfg,p):
    return SimpleCNN(cfg['dataset']['input_channels'],cfg['dataset']['num_classes'],p)


def synchronise(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


@torch.inference_mode()
def predict(model, dl, device, mc=1, seed=0):
    # Evaluation mode first; activate only dropout, never batch-normalisation.
    model.eval()
    if mc>1:
        for module in model.modules():
            if isinstance(module,nn.Dropout): module.train()
    seed_all(seed)
    probabilities=[]; labels=[]; mi=[]
    synchronise(device); start=time.perf_counter()
    for x,y in dl:
        x=x.to(device)
        samples=torch.stack([model(x).softmax(dim=1) for _ in range(mc)])
        p=samples.mean(0)
        h=-(p*p.clamp_min(1e-12).log()).sum(1)
        expected_h=-(samples*samples.clamp_min(1e-12).log()).sum(2).mean(0)
        mi.append((h-expected_h).clamp_min(0).cpu().numpy())
        probabilities.append(p.cpu().numpy()); labels.append(y.numpy())
    synchronise(device); elapsed=time.perf_counter()-start
    model.eval()
    return np.concatenate(probabilities),np.concatenate(labels),np.concatenate(mi),elapsed


def fit(cfg,train,val,p,lr,seed,device):
    seed_all(seed)
    m=model_for(cfg,p).to(device)
    opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=cfg['training']['weight_decay'])
    tl=loader(train,cfg,True,seed); vl=loader(val,cfg)
    best=float('inf'); best_state=None; best_epoch=0; history=[]; stale=0
    for epoch in range(1,cfg['training']['max_epochs']+1):
        m.train(); total=0.; correct=0; seen=0
        for x,y in tl:
            x=x.to(device); y=y.reshape(-1).long().to(device)
            opt.zero_grad(set_to_none=True); logits=m(x); loss=F.cross_entropy(logits,y)
            loss.backward(); opt.step()
            total+=loss.item()*len(y); correct+=int((logits.argmax(1)==y).sum()); seen+=len(y)
        # Validation is deterministic; preserve training RNG across validation.
        m.eval(); vp=[]; vy=[]
        with torch.inference_mode():
            for x,y in vl:
                vp.append(m(x.to(device)).softmax(1).cpu().numpy()); vy.append(y.numpy())
        vp=np.concatenate(vp); vy=np.concatenate(vy)
        nll=log_loss(vy,vp,labels=np.arange(8)); f1=f1_score(vy,vp.argmax(1),average='macro',zero_division=0)
        history.append(dict(epoch=epoch,train_loss=total/seen,train_accuracy=correct/seen,
                            val_nll=nll,val_accuracy=accuracy_score(vy,vp.argmax(1)),val_macro_f1=f1))
        if nll < best-1e-6:
            best=nll; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=cfg['training']['patience']: break
    m.load_state_dict(best_state)
    print(f'fit seed={seed} p={p} lr={lr}: best epoch={best_epoch}, val NLL={best:.4f}',flush=True)
    return m,pd.DataFrame(history),best_epoch

# %% Evaluation metrics

def entropy(p):
    return -(p*np.log(np.clip(p,1e-12,1))).sum(1)


def reliability(p,y,bins):
    conf=p.max(1); correct=(p.argmax(1)==y); idx=np.minimum((conf*bins).astype(int),bins-1)
    rows=[]
    for i in range(bins):
        mask=idx==i
        if mask.any(): rows.append(dict(bin=i,count=int(mask.sum()),confidence=float(conf[mask].mean()),accuracy=float(correct[mask].mean())))
    return pd.DataFrame(rows)


def risk_curve(p,y):
    order=np.argsort(entropy(p),kind='stable'); errors=(p.argmax(1)!=y)[order]
    return np.arange(1,len(y)+1)/len(y),np.cumsum(errors)/np.arange(1,len(y)+1)


def metrics(p,y,mi,seconds,cfg):
    pred=p.argmax(1); err=(pred!=y).astype(int); h=entropy(p)
    rel=reliability(p,y,cfg['uncertainty']['calibration_bins']); cov,risk=risk_curve(p,y)
    index=max(0,int(np.ceil(cfg['uncertainty']['coverage']*len(y)))-1)
    return dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro',zero_division=0),
                weighted_f1=f1_score(y,pred,average='weighted',zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y,pred),
                roc_auc=roc_auc_score(y,p,average='macro',multi_class='ovr',labels=np.arange(8)),
                nll=log_loss(y,p,labels=np.arange(8)),brier=np.square(p-np.eye(8)[y]).sum(1).mean(),
                ece=((rel['count']/len(y))*(rel.confidence-rel.accuracy).abs()).sum(),
                error_auroc=roc_auc_score(err,h) if np.unique(err).size==2 else np.nan,
                mi_error_auroc=roc_auc_score(err,mi) if np.unique(err).size==2 and np.any(mi>0) else np.nan,
                entropy_correct=h[err==0].mean() if (err==0).any() else np.nan,
                entropy_wrong=h[err==1].mean() if (err==1).any() else np.nan,
                mean_mi=mi.mean(),aurc=risk.mean(),risk_at_80=risk[index],ms_per_image=seconds*1000/len(y))


def corrupt(ds,sigma,seed):
    if sigma==0: return ds
    x,y=ds.tensors; noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(seed))
    # Sigma is defined on raw [0,1] intensity scale; normalised tensor uses [-1,1].
    return TensorDataset((x+2*sigma*noise).clamp(-1,1),y)

# %% Figures and exports

def savefig(fig,out,name):
    fig.tight_layout(); fig.savefig(out/name,dpi=160,bbox_inches='tight'); plt.close(fig)


def dataset_figures(arrays,out):
    x,y=arrays['train']; fig,axes=plt.subplots(2,4,figsize=(9,4.5))
    for i,ax in enumerate(axes.flat):
        ax.imshow(x[np.flatnonzero(y==i)[0]]); ax.set_title(SHORT[i]); ax.axis('off')
    savefig(fig,out,'sample_images.png')
    counts=pd.DataFrame({s:np.bincount(a[1],minlength=8) for s,a in arrays.items()},index=CLASSES)
    counts.to_csv(out/'class_counts.csv')
    fig,ax=plt.subplots(figsize=(9,4)); counts.plot.bar(ax=ax,color=COLORS); ax.set(ylabel='Images',xlabel='Blood cell type'); ax.tick_params(axis='x',rotation=30)
    savefig(fig,out,'class_distribution.png')


def result_figures(out, tuning, histories, records, robust, primary, bins):
    fig,ax=plt.subplots(figsize=(8,4)); lab=[f'{r.lr:g} / {r.dropout:g}' for r in tuning.itertuples()]
    ax.bar(lab,tuning.val_nll,color=COLORS[1]); ax.set(xlabel='Learning rate / dropout',ylabel='Validation NLL'); ax.tick_params(axis='x',rotation=30); savefig(fig,out,'hyperparameters.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(name,h) in zip(axes,histories.items()):
        ax.plot(h.epoch,h.train_loss,label='Training CE'); ax.plot(h.epoch,h.val_nll,label='Validation NLL'); ax.set(title=name,xlabel='Epoch',ylabel='Loss'); ax.legend()
    savefig(fig,out,'training_curves.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,(name,(p,y,mi)) in zip(axes,primary.items()):
        cm=confusion_matrix(y,p.argmax(1),labels=np.arange(8)); ax.imshow(cm,cmap='Blues'); ax.set(xticks=range(8),yticks=range(8),xticklabels=SHORT,yticklabels=SHORT,title=name[0],xlabel='Predicted',ylabel='True'); ax.tick_params(axis='x',rotation=45)
        for i,j in itertools.product(range(8),repeat=2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>cm.max()/2 else 'black')
    savefig(fig,out,'confusion_matrices.png')
    fig,ax=plt.subplots(figsize=(6,5))
    for i,(name,(p,y,mi)) in enumerate(primary.items()):
        # Interpolate eight one-vs-rest curves on a common FPR grid; show macro ROC.
        grid=np.linspace(0,1,501); tprs=[]
        for k in range(8):
            fpr,tpr,_=roc_curve(y==k,p[:,k]); tprs.append(np.interp(grid,fpr,tpr))
        ax.plot(grid,np.mean(tprs,axis=0),label=name,color=COLORS[i])
    ax.plot([0,1],[0,1],'--',color='grey'); ax.set(xlabel='False positive rate',ylabel='Mean true positive rate'); ax.legend(fontsize=8); savefig(fig,out,'roc_curves.png')
    fig,ax=plt.subplots(figsize=(6,5)); ax.plot([0,1],[0,1],'--',color='grey',label='Perfect calibration')
    for i,(name,(p,y,mi)) in enumerate(primary.items()):
        rel=reliability(p,y,bins); ax.plot(rel.confidence,rel.accuracy,'o-',label=name,color=COLORS[i],markersize=4)
    ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8); savefig(fig,out,'reliability.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4)); p,y,mi=primary[MODES[2]]; wrong=p.argmax(1)!=y
    for ax,values,label in [(axes[0],entropy(p),'Predictive entropy (nats)'),(axes[1],mi,'Mutual information (nats)')]:
        for mask,name,color in [(~wrong,'Correct',COLORS[1]),(wrong,'Incorrect',COLORS[2])]:
            if mask.any(): ax.hist(values[mask],bins=25,density=True,alpha=.5,label=name,color=color)
        ax.set(xlabel=label,ylabel='Density'); ax.legend()
    savefig(fig,out,'uncertainty.png')
    fig,ax=plt.subplots(figsize=(6,4.5))
    for i,(name,(p,y,mi)) in enumerate(primary.items()):
        c,r=risk_curve(p,y); ax.plot(c,r,label=name,color=COLORS[i])
    ax.set(xlabel='Coverage (fraction retained)',ylabel='Error among retained images'); ax.legend(fontsize=8); savefig(fig,out,'risk_coverage.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4)); r=robust.groupby(['mode','noise_std'])[['accuracy','ece']].mean().reset_index()
    for i,name in enumerate(MODES):
        d=r[r['mode']==name]; axes[0].plot(d.noise_std,d.accuracy,'o-',label=name,color=COLORS[i]); axes[1].plot(d.noise_std,d.ece,'o-',label=name,color=COLORS[i])
    for ax,metric in zip(axes,['Accuracy','ECE']): ax.set(xlabel='Gaussian noise SD (0–1 scale)',ylabel=metric); ax.legend(fontsize=7)
    savefig(fig,out,'robustness.png')

# %% Controlled experimental protocol

def run_experiments(cfg,arrays,root,fixture=False):
    root=Path(root); out=root/cfg['output']['results_dir']; models=root/cfg['output']['model_dir']
    out.mkdir(parents=True,exist_ok=True); models.mkdir(parents=True,exist_ok=True)
    (out/'run_metadata.json').unlink(missing_ok=True)
    torch.set_num_threads(cfg['training']['cpu_threads'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device,flush=True)
    train=dataset_from_arrays(*arrays['train']); val=dataset_from_arrays(*arrays['val'])
    t_seed=cfg['experiment']['tuning_seed']; tuning=[]; candidates={}
    # Candidate selection: validation only. Both families use identical tuning budget for LR.
    for lr,p in itertools.product(cfg['tuning']['learning_rates'],[0.0]+cfg['tuning']['dropout_rates']):
        m,h,ep=fit(cfg,train,val,p,lr,t_seed,device)
        row=dict(lr=lr,dropout=p,best_epoch=ep,val_nll=float(h.loc[h.epoch==ep,'val_nll'].iloc[0]),val_macro_f1=float(h.loc[h.epoch==ep,'val_macro_f1'].iloc[0]))
        tuning.append(row); candidates[(lr,p)]=(copy.deepcopy(m.state_dict()),h,ep); del m
    tune=pd.DataFrame(tuning); tune.to_csv(out/'hyperparameter_results.csv',index=False)
    base=tune[tune.dropout==0].sort_values(['val_nll','lr']).iloc[0]; drop=tune[tune.dropout>0].sort_values(['val_nll','dropout','lr']).iloc[0]
    selected={'baseline':(float(base.lr),0.0),'dropout':(float(drop.lr),float(drop.dropout))}
    m=model_for(cfg,selected['dropout'][1]).to(device); m.load_state_dict(candidates[selected['dropout']][0]); mc_rows=[]
    for n in cfg['uncertainty']['mc_samples']:
        p,y,mi,sec=predict(m,loader(val,cfg),device,n,t_seed+500)
        mc_rows.append(dict(mc_samples=n,val_nll=log_loss(y,p,labels=np.arange(8)),val_ece=metrics(p,y,mi,sec,cfg)['ece'],ms_per_image=1000*sec/len(y)))
    mc_tune=pd.DataFrame(mc_rows); mc_tune.to_csv(out/'mc_sample_tuning.csv',index=False)
    mc=int(mc_tune.sort_values(['val_nll','mc_samples']).iloc[0].mc_samples)
    del m
    # Only now construct the test tensor and inspect its distribution; model selection is locked.
    test=dataset_from_arrays(*arrays['test']); test_loader=loader(test,cfg)
    dataset_figures(arrays,out)
    rows=[]; robustness=[]; primary={}; histories={}; class_rows=[]
    for seed in cfg['experiment']['seeds']:
        fitted={}
        for family,(lr,p) in selected.items():
            if seed==t_seed:
                m=model_for(cfg,p).to(device); state,h,ep=candidates[(lr,p)]; m.load_state_dict(state)
            else: m,h,ep=fit(cfg,train,val,p,lr,seed,device)
            name='simplecnn' if family=='baseline' else 'dropoutcnn'
            checkpoint=models/f'bloodmnist_{seed}_{name}.pth'
            torch.save({'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'dropout':p,'lr':lr,'seed':seed,'best_epoch':ep,'dataset':'bloodmnist','fixture':fixture},checkpoint)
            # Verify the saved weights reload into an equivalent architecture.
            restored=model_for(cfg,p).to(device); restored.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict']); fitted[family]=restored
            h.to_csv(out/f'history_{seed}_{family}.csv',index=False)
            if seed==cfg['experiment']['seeds'][0]: histories[family]=h
        for name,model,n in [(MODES[0],fitted['baseline'],1),(MODES[1],fitted['dropout'],1),(MODES[2],fitted['dropout'],mc)]:
            p,y,mi,sec=predict(model,test_loader,device,n,seed+1000)
            row=dict(seed=seed,mode=name,**metrics(p,y,mi,sec,cfg)); rows.append(row)
            print(name,seed,'accuracy',round(row['accuracy'],4),'NLL',round(row['nll'],4),flush=True)
            np.savez_compressed(out/f'predictions_{seed}_{name[0]}.npz',probabilities=p,labels=y,entropy=entropy(p),mutual_information=mi)
            report=classification_report(y,p.argmax(1),labels=np.arange(8),target_names=CLASSES,output_dict=True,zero_division=0)
            for k in CLASSES: class_rows.append(dict(seed=seed,mode=name,cell_type=k,**report[k]))
            if seed==cfg['experiment']['seeds'][0]: primary[name]=(p,y,mi)
            for sigma in cfg['robustness']['noise_std']:
                if sigma==0: met=row
                else:
                    cp,cy,cmi,cs=predict(model,loader(corrupt(test,sigma,cfg['robustness']['noise_seed']),cfg),device,n,seed+1000)
                    met=metrics(cp,cy,cmi,cs,cfg)
                robustness.append(dict(seed=seed,mode=name,noise_std=sigma,**{k:met[k] for k in ['accuracy','macro_f1','nll','ece','aurc','error_auroc']}))
    records=pd.DataFrame(rows); robust=pd.DataFrame(robustness)
    records.to_csv(out/'metrics_per_seed.csv',index=False); robust.to_csv(out/'robustness.csv',index=False); pd.DataFrame(class_rows).to_csv(out/'class_metrics.csv',index=False)
    metric_cols=[c for c in records.columns if c not in ['seed','mode']]
    summary=records.groupby('mode',sort=False)[metric_cols].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary.to_csv(out/'metrics_summary.csv')
    result_figures(out,tune,histories,records,robust,primary,cfg['uncertainty']['calibration_bins'])
    meta=dict(status='synthetic_fixture_only' if fixture else 'official_bloodmnist_completed',dataset='BloodMNIST',dataset_md5=None if fixture else cfg['dataset']['md5'],seed_list=cfg['experiment']['seeds'],selected=selected,mc_samples=mc,calibration_bins=cfg['uncertainty']['calibration_bins'],max_epochs=cfg['training']['max_epochs'],batch_size=cfg['training']['batch_size'],device=str(device),hardware=torch.cuda.get_device_name(0) if device.type=='cuda' else platform.processor() or platform.machine(),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,parameter_count=sum(x.numel() for x in model_for(cfg,0).parameters()),figure_seed=cfg['experiment']['seeds'][0])
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2)); print(summary.round(4).to_string(),flush=True)
    return meta


def main(root=None):
    root=Path.cwd() if root is None else Path(root)
    cfg=yaml.safe_load((root/'config.yaml').read_text())
    arrays=obtain_data(cfg,root)
    return run_experiments(cfg,arrays,root)

if __name__=='__main__':
    main()
