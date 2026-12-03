#!/usr/bin/env python3
"""Match paired material UV boundaries without changing mesh, UV, alpha or detail.

Requires a read-only mesh export and a reviewed job. Colors are corrected in Lab
with a shared boundary profile and a tapered cubic correction on both sides.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from .harmonize_aluminum import rgb_to_lab, lab_to_rgb, gamut_safe_lab, gaussian, digest, inward_weight
from .extract_uv_seams import build as extract_chains


def sample(image, points):
    h,w=image.shape[:2]
    p=np.asarray(points)
    x=np.clip(p[...,0],0,w-1)
    y=np.clip(p[...,1],0,h-1)
    x0=x.astype(int)
    y0=y.astype(int)
    x1=np.minimum(x0+1,w-1)
    y1=np.minimum(y0+1,h-1)
    fx=(x-x0)[...,None]
    fy=(y-y0)[...,None]
    return (image[y0,x0]*(1-fx)+image[y0,x1]*fx)*(1-fy)+(image[y1,x0]*(1-fx)+image[y1,x1]*fx)*fy


def pixel(uv, size):
    w,h=size
    return np.asarray(uv)*[w,-h]+[-.5,h-.5]


def resample_side(side,arc,ss):
    p=np.stack([np.interp(ss,arc,side['points'][:,i])for i in range(2)],axis=1)
    n=np.stack([np.interp(ss,arc,side['normals'][:,i])for i in range(2)],axis=1)
    n/=np.linalg.norm(n,axis=1)[:,None]
    return p,n


def apply_band(shape, side, arc, ss, offset, slope, width_units, guard):
    """Extend the correction continuously across a monotone UV cross-section.

    Closest-segment projection is multivalued on the inside of a curved seam.
    Its arc coordinate jumps across the curve's medial axis, creating diagonal
    color blocks even for perfectly smooth input. Frame seams are graphs over
    their long axis: intersecting each transverse image line with that graph
    gives one continuous correspondence. This changes only the correction
    field, never the UV coordinates, source texture, or material masks.
    """
    h,w=shape
    pts=np.asarray(side['points'])
    arc=np.asarray(arc)
    normals=np.asarray(side['normals'])
    width=width_units*side['px_per_unit']
    if width <= 0 or guard <= 0:
        raise ValueError('Seam width and guard must be positive')
    axis=int(np.argmax(np.ptp(pts,axis=0)))
    cross=1-axis
    along=pts[:,axis]
    differences=np.diff(along)
    if np.all(differences < 0):
        pts=pts[::-1]
        arc=arc[::-1]
        normals=normals[::-1]
    elif np.all(differences > 0):
        pass
    else:
        raise ValueError('UV seam must be a monotone cross-section; split the turning chain')
    along=pts[:,axis]
    if np.any(np.abs(normals[:,cross]) < .1) or np.any(normals[:,cross]*normals[0,cross] <= 0):
        raise ValueError('UV seam normals do not define a consistent cross-section')
    # The band width is a normal distance. Its transverse image extent grows
    # at a curved end; a width-sized rectangular crop would cut the field off
    # before the cubic taper reaches zero and create a new straight boundary.
    pad=np.full(2,int(np.ceil(guard))+2)
    pad[cross]=int(np.ceil(max(width,guard)/np.min(np.abs(normals[:,cross]))+guard))+2
    lo=np.maximum(np.floor(pts.min(0)-pad).astype(int),[0,0])
    hi=np.minimum(np.ceil(pts.max(0)+pad).astype(int),[w,h])
    yy,xx=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    grid=np.stack([xx,yy],axis=-1)
    tangent=grid[...,axis]
    clamped=np.clip(tangent,along[0],along[-1])
    coord=np.interp(clamped,along,arc)
    normal=np.stack([np.interp(clamped,along,normals[:,i]) for i in range(2)],axis=-1)
    normal/=np.linalg.norm(normal,axis=-1)[...,None]
    boundary=np.interp(clamped,along,pts[:,cross])
    # Continue the end tangent only beyond the two genuine chain endpoints.
    # Capping every constituent segment also introduced artificial wedges.
    boundary-=normal[...,axis]/normal[...,cross]*(tangent-clamped)
    dist=(grid[...,cross]-boundary)*normal[...,cross]
    endpoint_excess=np.abs(tangent-clamped)/np.abs(normal[...,cross])
    t=np.clip(dist/width,0,1)
    delta=np.stack([np.interp(coord,ss,offset[:,c]) for c in range(3)],axis=-1)
    deriv=np.stack([np.interp(coord,ss,slope[:,c]) for c in range(3)],axis=-1)
    correction=delta*(1-3*t*t+2*t*t*t)[...,None]+deriv*width_units*(t-2*t*t+t*t*t)[...,None]
    outside=dist<0
    ext_weight=np.clip(1+dist/guard,0,1)
    ext_weight=ext_weight**2*(3-2*ext_weight)
    correction[outside]=(delta+deriv*(dist/side['px_per_unit'])[...,None])[outside]*ext_weight[outside,None]
    active=(dist>=-guard)&(dist<=width)&(endpoint_excess<=guard)
    # A short continuation beyond the ends supports bilinear filtering at bevels.
    cap=np.clip(1-endpoint_excess/guard,0,1)
    cap=cap*cap*(3-2*cap)
    correction*=active[...,None]*cap[...,None]
    full=np.zeros((h,w,3))
    full[lo[1]:hi[1],lo[0]:hi[0]]=correction
    mask=np.zeros((h,w),bool)
    mask[lo[1]:hi[1],lo[0]:hi[0]]=active&(cap>0)
    return full,mask


def correction_continuity(field, valid):
    """Measure the added field, not photographic grain or material edges."""
    maximum=0.
    maximum_l=0.
    location=None
    count=0
    for axis in (0,1):
        adjacent=(valid[1:]&valid[:-1]) if axis==0 else (valid[:,1:]&valid[:,:-1])
        delta=np.diff(field,axis=axis)
        values=np.linalg.norm(delta,axis=-1)
        if not np.isfinite(delta[adjacent]).all():
            raise ValueError('Nonfinite UV seam correction field')
        count+=int(adjacent.sum())
        if not adjacent.any():
            continue
        maximum_l=max(maximum_l,float(np.abs(delta[...,0])[adjacent].max()))
        values=np.where(adjacent,values,0.)
        y,x=np.unravel_index(values.argmax(),values.shape)
        if values[y,x]>maximum:
            maximum=float(values[y,x])
            location=[int(x),int(y),axis]
    return dict(max_step_deltaE76=maximum,max_step_L=maximum_l,
                max_step_xy_axis=location,adjacent_pairs=count,
                scope='added floating Lab field within opaque editable material')


def run(job_path):
    job=json.loads(Path(job_path).read_text())
    scene=json.loads(Path(job['scene']).read_text())
    output=Path(job['output_dir'])
    records=Path(job['records_dir'])
    if records.resolve()==output.resolve() or output.resolve()in records.resolve().parents:raise ValueError('Keep records outside delivery')
    ims={n:Image.open(v['source']).convert('RGBA')for n,v in job['views'].items()}
    originals={n:np.array(im)for n,im in ims.items()}
    if any((output/(n+'.png')).exists()for n in ims):raise FileExistsError('Choose new output directory')
    sources=[Path(v['source']).resolve()for v in job['views'].values()]
    if any((output/(n+'.png')).resolve()in sources for n in ims):raise ValueError('Cannot overwrite source')
    hashes={n:digest(v['source'])for n,v in job['views'].items()}
    labs={n:rgb_to_lab(a[...,:3])for n,a in originals.items()}
    allows={}
    protects={}
    low={}
    weights={}
    for n,a in originals.items():
        v=job['views'][n]
        allow=np.array(Image.open(v['editable_mask']).convert('L'))>0
        protect=np.array(Image.open(v['protected_mask']).convert('L'))>0
        if allow.shape!=a.shape[:2]or protect.shape!=a.shape[:2]:raise ValueError('Mask dimensions differ')
        allows[n]=allow&(a[...,3]>0)&~protect
        protects[n]=protect
        # Exclude nonmetal and transparency from local low-frequency samples.
        fit=allows[n]&(a[...,3]>=240)
        den=gaussian(fit.astype(float),job.get('sigma',3))
        low[n]=gaussian(labs[n]*fit[...,None],job.get('sigma',3))/np.maximum(den[...,None],1e-8)
        weights[n]=inward_weight(allows[n],job.get('protection_feather',3))
    if job.get('seam_chains'):
        paired=json.loads(Path(job['seam_chains']).read_text())
        if isinstance(paired,dict):paired=paired['chains']
        for c in paired:
            c['arc']=np.array(c['arc'],dtype=float)
            for s in c['sides']:
                s['points']=np.array(s['points'],dtype=float)
                s['normals']=np.array(s['normals'],dtype=float)
    else:
        for material in scene['materials']:
            if material['name'] in job['views']:
                for node in material['nodes']:
                    if node['type']=='ShaderNodeTexImage':node['path']=job['views'][material['name']]['source']
        paired=extract_chains(scene)['chains']
        for c in paired:
            c['arc']=np.array(c['arc'],dtype=float)
            for s in c['sides']:
                s['points']=np.array(s['points'],dtype=float)
                s['normals']=np.array(s['normals'],dtype=float)
    if not paired:raise ValueError('No paired UV seams found')
    for chain in paired:
        if not np.all(np.diff(chain['arc'])>0):raise ValueError('Seam arc must be strictly increasing')
        for side in chain['sides']:
            if side.get('image_size') and tuple(side['image_size'])!=ims[side['name']].size:
                raise ValueError('Seam UV pixel coordinates refer to a different image size')
    limit=job.get('maximum_correction_step_deltaE76',float('inf'))
    if np.isnan(limit) or limit<=0:
        raise ValueError('Correction continuity limit must be positive')
    def solve(along_sigma):
        fields={n:np.zeros_like(l)for n,l in labs.items()}
        bands={n:np.zeros(a.shape[:2],bool)for n,a in originals.items()}
        info=[]
        for chain in paired:
            arc=chain['arc']
            ss=np.linspace(0,arc[-1],192)
            samples=[]
            derivatives=[]
            metric_valid=np.ones(len(ss),bool)
            visible_joint=np.ones(len(ss),bool)
            for side in chain['sides']:
                p,n=resample_side(side,arc,ss)
                step=job.get('derivative_step_units',.015)*side['px_per_unit']
                values=sample(low[side['name']],p)
                derivative=(sample(low[side['name']],p+n*step)-values)/job.get('derivative_step_units',.015)
                samples.append(values)
                derivatives.append(derivative)
                metric_valid &= sample(weights[side['name']][...,None],p)[:,0]>.98
                visible_joint &= sample((originals[side['name']][...,3]>0).astype(float)[...,None],p)[:,0]>.98
            target=(samples[0]+samples[1])/2
            desired=[(derivatives[0]-derivatives[1])/2,(derivatives[1]-derivatives[0])/2]
            for k,side in enumerate(chain['sides']):
                offset=np.clip(target-samples[k],-np.array(job.get('max_lab_shift',[18,12,12])),np.array(job.get('max_lab_shift',[18,12,12])))
                if along_sigma:offset=gaussian_filter1d(offset,along_sigma,axis=0,mode='nearest')
                slope=desired[k]-derivatives[k]
                # Limit derivative corrections so the transition cannot overshoot heavily.
                lim=np.array(job.get('max_slope_effect',[16,10,10]))/job.get('width_units',.20)
                slope=np.clip(slope,-lim,lim)
                if along_sigma:slope=gaussian_filter1d(slope,along_sigma,axis=0,mode='nearest')
                field,mask=apply_band(originals[side['name']].shape[:2],side,arc,ss,offset,slope,job.get('width_units',.20),job.get('guard_pixels',6))
                if np.any(bands[side['name']]&mask):raise ValueError('Overlapping seam bands need joint solve')
                fields[side['name']]+=field
                bands[side['name']]|=mask
            before=np.linalg.norm(samples[0]-samples[1],axis=-1)[metric_valid]
            if not len(before):raise ValueError('Seam contains no jointly editable samples')
            min_cov=job.get('minimum_joint_coverage',0)
            coverage=float(metric_valid.mean())
            if coverage < min_cov:
                # A photographed rounded-bevel corner can curve 1-3 px inside the
                # model UV seam's outermost terminal tip (alpha=0), leaving all
                # visible pixels 100% editable. Allow only a short contiguous
                # terminal transparent tip (<=8% of the seam); any non-editable
                # visible pixel or interior transparent gap still fails closed.
                nonvis=np.flatnonzero(~visible_joint)
                terminal_only=bool(len(nonvis)) and all(
                    (i < len(ss)//2 and np.all(~visible_joint[:i+1])) or
                    (i >= len(ss)//2 and np.all(~visible_joint[i:]))
                    for i in nonvis)
                vis_cov=float(metric_valid[visible_joint].mean()) if visible_joint.any() else 0.
                if not (terminal_only and float(visible_joint.mean()) >= .92 and vis_cov >= min_cov):
                    raise ValueError('UV seam lacks required jointly editable material coverage')
            info.append({'pair':chain['names'],'edge_ids':chain['edges'],'before_mean_deltaE76':float(before.mean()),'before_p95_deltaE76':float(np.quantile(before,.95)),
                         'metric_samples':int(metric_valid.sum()),'total_samples':len(ss),
                         'joint_coverage':float(metric_valid.mean()),'width_pixels':{s['name']:job.get('width_units',.20)*s['px_per_unit']for s in chain['sides']}})
        # Evaluate the finite sampling footprint, not only the ideal seam line.
        # Accumulate bounded residual fields against the original pixels; do not
        # blur/reprocess already quantized outputs or alter the detail residual.
        refinements=job.get('sampling_refinements',0)
        if type(refinements) is not int or not 0<=refinements<=3:
            raise ValueError('sampling_refinements must be an integer from 0 to 3')
        for _ in range(refinements):
            predicted={}
            for name,src in originals.items():
                effective=allows[name]&bands[name]
                if effective.any():
                    proposed=labs[name][effective]+fields[name][effective]*weights[name][effective,None]
                    safe,_=gamut_safe_lab(labs[name][effective],proposed)
                    lab=labs[name].copy()
                    lab[effective]=rgb_to_lab(lab_to_rgb(safe))
                else:
                    lab=labs[name]
                fit=allows[name]&(src[...,3]>=240)
                den=gaussian(fit.astype(float),job.get('sigma',3))
                predicted[name]=gaussian(lab*fit[...,None],job.get('sigma',3))/np.maximum(den[...,None],1e-8)
            for chain in paired:
                arc=chain['arc']
                ss=np.linspace(0,arc[-1],192)
                samples=[sample(predicted[s['name']],resample_side(s,arc,ss)[0]) for s in chain['sides']]
                target=(samples[0]+samples[1])/2
                for k,side in enumerate(chain['sides']):
                    residual=np.clip(target-samples[k],-2.,2.)
                    field,_=apply_band(originals[side['name']].shape[:2],side,arc,ss,residual,
                        np.zeros_like(residual),job.get('width_units',.20),job.get('guard_pixels',6))
                    fields[side['name']]+=field
        continuity={}
        for n,src in originals.items():
            effective=allows[n]&bands[n]
            applied=np.where(effective[...,None],fields[n]*weights[n][...,None],0.)
            continuity[n]=correction_continuity(applied,allows[n]&(src[...,3]>=240))
        return fields,bands,info,continuity
    def worst(continuity):
        return max(continuity.items(),key=lambda item:item[1]['max_step_deltaE76'])
    def predicted_p95(fields,bands):
        values=[]
        for chain in paired:
            arc=chain['arc']
            ss=np.linspace(0,arc[-1],192)
            samples=[]
            metric_valid=np.ones(len(ss),bool)
            for side in chain['sides']:
                name=side['name']
                effective=allows[name]&bands[name]
                if effective.any():
                    proposed=labs[name][effective]+fields[name][effective]*weights[name][effective,None]
                    safe,_=gamut_safe_lab(labs[name][effective],proposed)
                    lab=labs[name].copy()
                    lab[effective]=rgb_to_lab(lab_to_rgb(safe))
                else:
                    lab=labs[name]
                fit=allows[name]&(originals[name][...,3]>=240)
                den=gaussian(fit.astype(float),job.get('sigma',3))
                normalized=gaussian(lab*fit[...,None],job.get('sigma',3))/np.maximum(den[...,None],1e-8)
                p,_=resample_side(side,arc,ss)
                samples.append(sample(normalized,p))
                metric_valid &= sample(weights[name][...,None],p)[:,0]>.98
            values.append(float(np.quantile(np.linalg.norm(samples[0]-samples[1],axis=-1)[metric_valid],.95)))
        return max(values)
    fields,bands,info,continuity=solve(0.)
    continuity_resolution=None
    name,check=worst(continuity)
    if check['max_step_deltaE76']>limit:
        # A steep correction is usually a few unreliable samples at a rounded
        # rim end. Retry with mild along-seam smoothing of the same targets.
        attempts=[dict(along_sigma=0.,max_step_deltaE76=check['max_step_deltaE76'],face=name)]
        accepted=None
        warning_limit=job.get('continuity_warning_limit_deltaE76')
        smooth_warning=None
        for along_sigma in job.get('continuity_retry_sigmas',[]):
            trial=solve(float(along_sigma))
            tname,tcheck=worst(trial[3])
            p95=predicted_p95(trial[0],trial[1])
            attempts.append(dict(along_sigma=float(along_sigma),max_step_deltaE76=tcheck['max_step_deltaE76'],face=tname,predicted_p95_deltaE76=p95))
            if tcheck['max_step_deltaE76']<=limit and p95<=job.get('maximum_p95_deltaE76',float('inf')):
                accepted=trial
                break
            # When the original field would be rejected, retain the smoothest
            # measured retry that meets both existing effect and colour limits.
            if (warning_limit is not None and check['max_step_deltaE76']>warning_limit
                    and tcheck['max_step_deltaE76']<=warning_limit
                    and p95<=job.get('maximum_p95_deltaE76',float('inf'))
                    and (smooth_warning is None or tcheck['max_step_deltaE76']<smooth_warning[0])):
                smooth_warning=(tcheck['max_step_deltaE76'], float(along_sigma), tname)
        if accepted is not None:
            fields,bands,info,continuity=accepted
            continuity_resolution=dict(method='along_seam_smoothing',attempts=attempts,along_sigma=attempts[-1]['along_sigma'])
        elif smooth_warning is not None:
            step,along_sigma,name=smooth_warning
            fields,bands,info,continuity=solve(along_sigma)
            continuity_resolution=dict(method='smoothed_with_steep_step_warning',attempts=attempts,
                along_sigma=along_sigma,face=name,max_step_deltaE76=step,limit=limit,warning_limit=warning_limit)
        else:
            fields,bands,info,continuity=solve(0.)
            warn=job.get('continuity_warning_limit_deltaE76')
            if warn is None or check['max_step_deltaE76']>warn:
                raise ValueError('UV seam correction field discontinuity on '+name+': '+
                                 str(check['max_step_deltaE76'])+' exceeds '+str(limit))
            continuity_resolution=dict(method='applied_with_steep_step_warning',attempts=attempts,
                face=name,max_step_deltaE76=check['max_step_deltaE76'],limit=limit,warning_limit=warn)
    output.mkdir(parents=True,exist_ok=True)
    records.mkdir(parents=True,exist_ok=True)
    checks={}
    outputs={}
    for n,src in originals.items():
        effective=allows[n]&bands[n]
        dst=src.copy()
        if effective.any():
            proposed=labs[n][effective]+fields[n][effective]*weights[n][effective,None]
            safe,_=gamut_safe_lab(labs[n][effective],proposed)
            dst[effective,:3]=lab_to_rgb(safe)
        Image.fromarray(dst).save(output/(n+'.png'))
        saved=np.array(Image.open(output/(n+'.png')).convert('RGBA'))
        assert np.array_equal(saved[...,3],src[...,3])
        assert np.array_equal(saved[~effective],src[~effective])
        assert np.array_equal(saved[protects[n]],src[protects[n]])
        assert digest(job['views'][n]['source'])==hashes[n]
        outputs[n]=rgb_to_lab(saved[...,:3])
        Image.fromarray(effective.astype(np.uint8)*255).save(records/(n+'-seam-mask.png'))
        checks[n]={'source':job['views'][n]['source'],'source_sha256':hashes[n],'output':str(output/(n+'.png')),'size':list(ims[n].size),'alpha_changed':0,'protected_changed':0,'outside_changed':0,'changed_pixels':int(np.any(saved!=src,axis=-1).sum()),'correction_continuity':continuity[n]}
    for chain,entry in zip(paired,info):
        arc=chain['arc']
        ss=np.linspace(0,arc[-1],192)
        samples=[]
        metric_valid=np.ones(len(ss),bool)
        for side in chain['sides']:
            p,n=resample_side(side,arc,ss)
            name=side['name']
            fit=allows[name]&(originals[name][...,3]>=240)
            den=gaussian(fit.astype(float),job.get('sigma',3))
            normalized=gaussian(outputs[name]*fit[...,None],job.get('sigma',3))/np.maximum(den[...,None],1e-8)
            samples.append(sample(normalized,p))
            metric_valid &= sample(weights[name][...,None],p)[:,0]>.98
        diff=np.linalg.norm(samples[0]-samples[1],axis=-1)[metric_valid]
        entry.update(after_mean_deltaE76=float(diff.mean()),after_p95_deltaE76=float(np.quantile(diff,.95)))
    report={'seams':info,'checks':checks,'field_coordinates':'monotone_uv_cross_sections',
            'continuity_resolution':continuity_resolution,
            'validation_scope':'actual paired mesh UV samples; render separately'}
    (records/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (records/'job.json').write_text(json.dumps(job,ensure_ascii=False,indent=2))
    if any(s['after_p95_deltaE76'] > job.get('maximum_p95_deltaE76',float('inf')) for s in info):
        raise ValueError('UV seam color difference exceeds the delivery limit')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--job', required=True)
    run(ap.parse_args().job)


if __name__ == '__main__':
    main()
