"""Matched HU and anatomy-boundary-weighted fine-grid forecasts."""
import argparse
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import SimpleITK as sitk
import torch

from src import anatomy_resolution_trial as prior_trial
from src.measure_internal_anatomy import native_points, physical, segment
from src.model import configure, load_model, normalize
from src.target_cycle import paired, read, save


OLD = prior_trial.OUT
OUT = Path('reports/peripheral-branch-trial')
DEVICE = prior_trial.DEVICE
STRUCTURES = ('airways', 'vessels')
LIMIT_MM = 2.
PERIPHERAL_MM = 35.
WEIGHT = 4.
BAND_MM = 2.


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def freeze():
    path = OUT/'protocol.json'
    archived = read(OLD/'protocol.json')
    previous = read(OLD/'result.json')['validation']['summary']
    references = {
        key: {name: previous[key]['native_centerline_recall']['means'][name]
              for name in ('fine','fine_copy')}
        for key in STRUCTURES
    }
    if [round(100*references[k][n],1) for k in STRUCTURES for n in ('fine','fine_copy')] != [40.8,67.7,26.2,59.3]:
        raise ValueError('Archived recall does not match the stated reference')
    forbidden = set()
    for manifest in Path('data/manifests').glob('*.json'):
        contents = read(manifest)
        if isinstance(contents,list):
            forbidden.update(str(row['patient_id']) for row in contents if isinstance(row,dict) and
                'patient_id' in row and (row.get('split')=='test' or manifest.stem.startswith(('nlstx-confirmation','tcia-incident','published-nodule'))))
    train, validation = archived['train'], archived['validation']
    ids = [str(r['patient_id']) for r in train+validation]
    if len(ids)!=len(set(ids)) or set(ids)&forbidden:
        raise ValueError('Frozen development patients overlap each other or a reserve')
    files = [OLD/'protocol.json',OLD/'protocol-amendment.json',OLD/'result.json',prior_trial.PRIOR,
             OLD/'baseline-centered-fine/checkpoint.pt', Path(prior_trial.__file__), Path(__file__)]
    files += sorted(Path('models/totalsegmentator').rglob('checkpoint_final.pth'))
    if digest(prior_trial.PRIOR)!=archived['checkpoint_sha256']:
        raise ValueError('Starting checkpoint no longer matches the earlier trial')
    frozen = dict(train=train, validation=validation, prior_scores=references, verified_reserve_ids=len(forbidden),
        hashes={str(p):digest(p) for p in files}, seed=prior_trial.SEED, steps=prior_trial.STEPS,
        starting_checkpoint=str(prior_trial.PRIOR), optimizer='AdamW lr 5e-5, batch 1, CUDA bfloat16',
        segmenter=f'TotalSegmentator {version("TotalSegmentator")} lung_vessels',
        crop='existing 128 x 128 x 96 mm nominal baseline lung centroid. In-plane 1 mm, baseline acquired z spacing. Shared fine and 2 mm eroded covered lung region.',
        peripheral='absolute left-right patient-space distance from baseline patch center >= 35 mm; an operational lateral region, not airway generation',
        tolerance_mm=LIMIT_MM, boundary_mm=BAND_MM, boundary_multiplier=WEIGHT,
        boundary_definition='within 2 mm inside or outside either aligned follow-up mask, union with no double weight; 4x HU MAE normalized by sum of weights',
        reference='native actual automatic centerline transformed into baseline frame; Dice against fine actual mask; directional distances use all valid points, then group query points by region',
        promotion='higher peripheral recall than both controls on both structures without lower mean peripheral precision; requires full-volume independent confirmation')
    if path.exists() and read(path)!=frozen:
        raise ValueError('Frozen inputs or protocol changed')
    save(path,frozen)
    return frozen


def as_array(image):
    return sitk.GetArrayFromImage(image)


def image_on(mask, source):
    out = sitk.GetImageFromArray(mask.astype(np.uint8))
    out.CopyInformation(source)
    return out


def on_grid(mask, source, grid, transform=prior_trial.IDENTITY):
    return as_array(prior_trial.resample(image_on(mask,source),grid,transform,mask=True))>0


def cached_source(folder):
    return sitk.ReadImage(str(folder/'source.nii.gz'))


def roi(case):
    patches,(native,rigid,_,_) = prior_trial.patches(case)
    earlier,target,valid,grid = patches['fine']
    _,coarse,coarse_valid,coarse_grid = patches['coarse']
    valid &= on_grid(coarse_valid,coarse_grid,grid)
    center = np.asarray(grid.TransformContinuousIndexToPhysicalPoint(tuple((np.array(grid.GetSize())-1)/2)))
    x = np.indices(valid.shape,sparse=True)
    widths=(np.asarray(grid.GetDirection()).reshape(3,3)[0]*np.asarray(grid.GetSpacing()))[::-1]
    lateral = np.abs(sum(a*b for a,b in zip(x,widths))+grid.GetOrigin()[0]-center[0])>=PERIPHERAL_MM
    return earlier,target,coarse,native,rigid,grid,valid,center,np.broadcast_to(lateral,valid.shape)


def masks_on(source, folder, grid, valid):
    if (folder/'source.nii.gz').exists() and not np.array_equal(as_array(source),as_array(cached_source(folder))):
        raise ValueError(f'Segmentation cache does not belong to expected CT: {folder}')
    return {s:on_grid(mask,source,grid)&valid for s,mask in segment(source,folder).items()}


def distances(query, reference):
    return cKDTree(reference).query(query)[0] if len(reference) else np.full(len(query),np.inf)


def fraction(distance, subset):
    return float((distance[subset]<=LIMIT_MM).mean()) if np.any(subset) else None


def score(volume, masks, target, reference_masks, refs, grid, valid, center, lateral):
    error=np.abs(as_array(prior_trial.resample(volume,grid))-as_array(target))
    groups={'central':~lateral,'peripheral':lateral,'overall':np.ones_like(valid)}
    result={name:{'mae_hu':float(error[valid & region].mean()) if (valid & region).any() else None}
            for name,region in groups.items()}
    for structure in STRUCTURES:
        ref=refs[structure]
        pred=physical(grid,np.argwhere(skeletonize(masks[structure])))
        rd,pd=distances(ref,pred),distances(pred,ref)
        rfar=np.abs(ref[:,0]-center[0])>=PERIPHERAL_MM
        pfar=np.abs(pred[:,0]-center[0])>=PERIPHERAL_MM
        selectors={'central':(~rfar,~pfar),'peripheral':(rfar,pfar),
                   'overall':(np.ones(len(rd),bool),np.ones(len(pd),bool))}
        for name,region in groups.items():
            r,p=selectors[name]
            a,b=masks[structure]&region,reference_masks[structure]&region
            denominator=int(a.sum()+b.sum())
            result[name][structure]={'recall':fraction(rd,r),'precision':fraction(pd,p),
                'dice':float(2*(a&b).sum()/denominator) if denominator else None,
                'reference_points':int(r.sum()),'predicted_points':int(p.sum())}
    return result


def overlays(path, volumes, masks, grid, zones, references, mode):
    colors={'airways':'cyan','vessels':'orange'}
    fig, axes=plt.subplots(2,len(volumes),figsize=(3*len(volumes),6),layout='constrained',squeeze=False)
    for row, (name, zone) in enumerate(zones.items()):
        structure='airways' if row==0 else 'vessels'
        ref=references[structure]&zone
        index=int(np.argmax(ref.sum(axis=(1,2))))
        coords=np.where(ref[index])
        if coords[0].size:
            yc,xc=[float(np.median(axis)) for axis in coords]
        else:
            yc,xc=np.asarray(ref.shape[1:])/2
        for ax,(method, volume) in zip(axes[row],volumes.items()):
            hu=as_array(prior_trial.resample(volume,grid))[index]
            ax.imshow(hu,cmap='gray',vmin=-1000,vmax=250,origin='lower')
            for key,color in colors.items():
                m=masks[method][key][index]
                if m.any():
                    ax.contour(m,[.5],colors=color,linewidths=.65)
            ax.set_xlim(max(0,xc-25),min(hu.shape[1],xc+25))
            ax.set_ylim(max(0,yc-24),min(hu.shape[0],yc+24))
            ax.set_title(f'{method} · {name}')
            ax.axis('off')
    fig.suptitle(f'{mode} · cyan airways, orange vessels · same physical slices')
    fig.savefig(path,dpi=130)
    plt.close(fig)


def validate(protocol, models, deadline, phase):
    output=OUT/f'{phase}.json'
    rows=read(output)['cases'] if output.exists() else []
    for i,case in enumerate(protocol['validation'],1):
        if any(row['case']==i for row in rows):
            continue
        if time.monotonic()>=deadline:
            break
        started=time.monotonic()
        folder=OUT/f'validation-{i:02}'
        folder.mkdir(exist_ok=True)
        old=OLD/f'baseline-centered-validation-{i:02}'
        try:
            earlier,target,coarse,native,rigid,grid,valid,center,lateral=roi(case)
            native_mask=segment(native,old/'native')
            refs={s:native_points(mask,native,rigid,grid,valid) for s,mask in native_mask.items()}
            native_aligned={s:on_grid(mask,native,grid,rigid)&valid for s,mask in native_mask.items()}
            actual=masks_on(target,old/'actual',grid,valid)
            volumes={'Actual fine':target,'Copy-forward fine':earlier}
            masks={'Actual fine':actual,'Copy-forward fine':masks_on(earlier,old/'fine_copy',grid,valid)}
            if phase=='diagnosis':
                for name,source,cache in (('Actual 2 mm',coarse,folder/'actual-2mm'),
                        ('Existing full forecast',cached_source(old/'current'),old/'current'),
                        ('Existing fine forecast',cached_source(old/'fine'),old/'fine')):
                    volumes[name]=source
                    masks[name]=masks_on(source,cache,grid,valid)
                volumes={'Native mask on fine view':target,'Actual 2 mm':coarse,**volumes}
                masks['Native mask on fine view']=native_aligned
            else:
                for name,model in models.items():
                    source=prior_trial.prediction(model,earlier)
                    cache=folder/name
                    volumes[name]=source
                    masks[name]=masks_on(source,cache,grid,valid)
            scores={name:score(volume,masks[name],target,actual,refs,grid,valid,center,lateral)
                    for name,volume in volumes.items() if name!='Native mask on fine view'}
            if phase=='diagnosis':
                zones={'central airway':~lateral,'lateral vessels':lateral}
                selected=actual
            else:
                zones={'lateral airway':lateral,'lateral vessels':lateral}
                selected={s:(masks['boundary'][s]^masks['control'][s]) if (masks['boundary'][s]^masks['control'][s]).any()
                          else actual[s] for s in STRUCTURES}
            overlays(folder/f'{phase}.png',volumes,masks,grid,zones,selected,phase)
            rows.append(dict(case=i,metrics=scores,seconds=time.monotonic()-started,
               spacing_xyz=grid.GetSpacing(), origin_xyz=grid.GetOrigin(), direction=grid.GetDirection(),
               crop_size_xyz=grid.GetSize(), center_lps=center.tolist(), common_voxels=int(valid.sum())))
        except (OSError,RuntimeError,ValueError) as error:
            rows.append(dict(case=i,exclusion=str(error)))
        save(output,{'cases':rows})
        print(f'{phase}: case {i}/{len(protocol["validation"])} '+('excluded' if 'exclusion' in rows[-1] else 'saved'),flush=True)
    return rows


def training_data(protocol, deadline):
    rows, results = [], []
    folder=OUT/'training-cases'
    folder.mkdir(exist_ok=True)
    for i,case in enumerate(protocol['train'],1):
        if time.monotonic()>=deadline:
            raise TimeoutError('Deadline during training mask preparation')
        cache=folder/f'{i:02}'
        data_file=cache/'paired.npz'
        if data_file.exists() and (cache/'qc.json').exists():
            with np.load(data_file,allow_pickle=False) as data:
                rows.append(tuple(data[k] for k in ('input','target','control','boundary')))
            results.append(read(cache/'qc.json'))
            continue
        prepared,_=prior_trial.patches(case)
        earlier,target,valid,grid=prepared['fine']
        masks=segment(target,cache)
        if not np.array_equal(as_array(target),as_array(cached_source(cache))):
            raise ValueError('Training segmenter source changed')
        coverage={s:int((mask&valid).sum()) for s,mask in masks.items()}
        if any(count<8 for count in coverage.values()):
            save(folder/'blocked.json',dict(case=i,covered_mask_voxels=coverage,
                 reason='A target mask has fewer than eight covered voxels. Matched roster kept fixed.'))
            raise ValueError('Insufficient boundary supervision on frozen training case')
        spacing=np.asarray(grid.GetSpacing())[::-1]
        band=np.zeros_like(valid)
        for mask in masks.values():
            outside=ndimage.distance_transform_edt(~mask,sampling=spacing)
            inside=ndimage.distance_transform_edt(mask,sampling=spacing)
            band |= (outside+inside)<=BAND_MM
        if not (band&valid).any():
            raise ValueError('Boundary band has no covered voxels')
        original=valid.astype(np.float32)
        emphasis=original*np.where(band,WEIGHT,1.).astype(np.float32)
        row=normalize(as_array(earlier)),normalize(as_array(target)),original,emphasis
        np.savez_compressed(data_file,input=row[0],target=row[1],control=row[2],boundary=row[3])
        info=dict(case=i,shape_zyx=valid.shape,origin_xyz=grid.GetOrigin(),spacing_xyz=grid.GetSpacing(),
                  direction=grid.GetDirection(),mask_voxels=coverage,covered_voxels=int(valid.sum()),
                  boosted_voxels=int((valid&band).sum()),source_sha256=digest(cache/'source.nii.gz'),
                  training_arrays_sha256=digest(data_file))
        save(cache/'qc.json',info)
        rows.append(row)
        results.append(info)
        print(f'Target mask QC {i}/{len(protocol["train"])} passed',flush=True)
    save(folder/'summary.json',results)
    return rows


def fit(rows, name, deadline):
    folder=OUT/name
    folder.mkdir(exist_ok=True)
    checkpoint=folder/'checkpoint.pt'
    if (folder/'training.json').exists():
        if digest(checkpoint)!=read(folder/'training.json')['sha256']:
            raise ValueError('Experiment checkpoint changed on resume')
        return load_model(checkpoint,DEVICE)
    started=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    configure(prior_trial.SEED,DEVICE)
    rng=np.random.default_rng(prior_trial.SEED)
    model=load_model(prior_trial.PRIOR,DEVICE).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5)
    mask_idx=2 if name=='control' else 3

    def loss(row):
        x,y,weight=(torch.from_numpy(row[k])[None,None].to(DEVICE) for k in (0,1,mask_idx))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            estimate=model(x).float()
        value=((estimate-y).abs()*weight).sum()/weight.sum()
        if not torch.isfinite(value):
            raise ValueError(f'Invalid {name} loss')
        return value

    first=loss(rows[0])
    smoke_value=first.item()
    first.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError('Nonfinite smoke-test gradient')
    optimizer.zero_grad(set_to_none=True)
    del first
    print(f'{name}: forward/backward CUDA smoke passed',flush=True)
    for i in range(prior_trial.STEPS):
        if time.monotonic()>=deadline:
            raise TimeoutError('Deadline during training')
        optimizer.zero_grad(set_to_none=True)
        value=loss(rows[rng.integers(len(rows))])
        value.backward()
        optimizer.step()
    torch.save(dict(width=model.first[0].out_channels,patch=64,state=model.state_dict()),checkpoint)
    archived=OLD/'baseline-centered-fine/checkpoint.pt'
    same=None
    if name=='control':
        state=torch.load(archived,map_location='cpu',weights_only=True)['state']
        same=all(torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items())
    save(folder/'training.json',dict(sha256=digest(checkpoint), seconds=time.monotonic()-started,
         smoke_loss=smoke_value, final_loss=value.item(), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
         same_state_as_archived_control=same, steps=prior_trial.STEPS, seed=prior_trial.SEED))
    print(f'{name}: training checkpoint saved',flush=True)
    return model.eval()


def aggregate(rows):
    valid=[r['metrics'] for r in rows if 'metrics' in r]
    if not valid:
        return {}
    result={}
    for region in ('central','peripheral','overall'):
        result[region]={}
        for item,metric in [(s,m) for s in STRUCTURES for m in ('recall','precision','dice')]+[(None,'mae_hu')]:
            result[region].setdefault(item or 'HU',{})
            names=list(valid[0])
            values={n:[r[n][region][item][metric] if item else r[n][region][metric] for r in valid] for n in names}
            common=[i for i in range(len(valid)) if all(values[n][i] is not None for n in names)]
            pool=lambda n: np.array([values[n][i] for i in common],dtype=float)
            means={n:float(pool(n).mean()) for n in names} if common else {}
            comparisons={n:paired((pool('boundary')-pool(n))*(-1 if metric=='mae_hu' else 1))
                         for n in ('control','Copy-forward fine') if 'boundary' in names}
            result[region][item or 'HU'][metric]={'shared_patients':len(common),'means':means,'paired':comparisons,
                'available_by_method':{n:sum(x is not None for x in scores) for n,scores in values.items()}}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('diagnosis','fit'))
    phase=parser.parse_args().phase
    OUT.mkdir(exist_ok=True)
    budget=OUT/'budget.json'
    if not budget.exists():
        save(budget,{'end_epoch':time.time()+4*3600})
    deadline=time.monotonic()+max(0,read(budget)['end_epoch']-time.time())
    protocol=freeze()
    if phase=='diagnosis':
        rows=validate(protocol,{},deadline,phase)
    else:
        if not (OUT/'diagnosis.json').exists():
            raise ValueError('Complete and inspect diagnosis before training')
        rows=training_data(protocol,deadline)
        models={name:fit(rows,name,deadline) for name in ('control','boundary')}
        rows=validate(protocol,models,deadline,phase)
    save(OUT/f'{phase}.json',{'cases':rows,'summary':aggregate(rows)})


if __name__=='__main__':
    main()
