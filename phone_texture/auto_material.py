"""Conservative source-derived proposals for the aluminum studio-photo profile.

Material classification, fit exclusion and pixel protection are separate.
Only detected real paper enters pixel protection. Proposals are auditable and
never derive a mask from the corrected image or read a historical SKU mask.
"""
import cv2
import numpy as np
from scipy import ndimage
from PIL import Image
from pathlib import Path
from .geometry_review import digest

REAR_GAMUT_CONTINUITY_STEP_L = .6


def red_markers(a):
    h,w=a.shape[:2]
    hsv=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2HSV)
    red=(((hsv[...,0]<10)|(hsv[...,0]>170))&(hsv[...,1]>80)&(hsv[...,2]>80)&(a[...,3]>128)).astype(np.uint8)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(red,8)
    result=[]
    for i in range(1,n):
        x,y,bw,bh,area=map(int,stats[i])
        cx,cy=centroids[i]
        if 2<=bw<=h*.09 and 2<=bh<=h*.09 and 4<=area<=h*h*.006 and cy>h*.35 and .4<bw/max(1,bh)<2.5:
            result.append((float(cy),float(cx),bw,bh))
    return result


def seeded_paper(a,face,resolve_end=True):
    """Recover printed paper on pale metal using print seeds + local background.

    The printed QR/vertical text locates the current label. GrabCut classifies
    its actual source pixels against a row-wise background colour field; no
    stored label rectangle is used as the final protection mask.
    """
    h,w=a.shape[:2]
    rgb=a[...,:3]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if face=='back':
        def _valid_qr_quad(quad):
            qx0,qy0=quad.min(axis=0)
            qx1,qy1=quad.max(axis=0)
            bw,bh=float(qx1-qx0),float(qy1-qy0)
            scale=max(bw,bh)
            if not (.02*w<scale<.25*w and min(bw,bh)>0):
                return False
            if not (.72<=bw/bh<=1.38):
                return False
            edges=[float(np.linalg.norm(quad[(i+1)%4]-quad[i])) for i in range(4)]
            if min(edges)<=0 or max(edges)>1.45*min(edges):
                return False
            area=float(cv2.contourArea(quad.astype(np.float32)))
            if area<.68*bw*bh:
                return False
            sub=gray[max(0,int(qy0)):min(h,int(qy1)+1),max(0,int(qx0)):min(w,int(qx1)+1)]
            if sub.size<16 or sub.shape[1]<4:
                return False
            mid=sub.shape[1]//2
            ink_thr=min(140.,float(np.percentile(sub,85))-20.)
            if min(float((sub[:,:mid]<ink_thr).mean()),float((sub[:,mid:]<ink_thr).mean()))<.05:
                return False
            return True

        detector=cv2.QRCodeDetector()
        q=None
        x_mid0,x_mid1=int(w*.2),int(w*.8)
        y55,y65=int(h*.55),int(h*.65)
        qr_attempts=[
            (rgb[y55:],0,y55),
            (gray[y65:,x_mid0:x_mid1],x_mid0,y65),
            (cv2.adaptiveThreshold(gray[y65:,x_mid0:x_mid1],255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,10),x_mid0,y65),
            (cv2.adaptiveThreshold(gray[y55:],255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,10),0,y55),
        ]
        for crop_img,x_off,y_off in qr_attempts:
            if crop_img.size==0:
                continue
            ok,points=detector.detect(crop_img)
            if not ok or points is None:
                continue
            cand=points.reshape(-1,2).copy()
            cand[:,0]+=x_off
            cand[:,1]+=y_off
            if _valid_qr_quad(cand):
                q=cand
                break
        if q is None:return None,None
        qx0,qy0=q.min(axis=0)
        qx1,qy1=q.max(axis=0)
        scale=max(qx1-qx0,qy1-qy0)
        x0=max(0,int(qx0-.8*scale))
        x1=min(w,int(qx1+.8*scale))
        y0=max(int(h*.55),int(qy0-1.7*scale))
        y1=h
        seed_box=[int(qx0),int(qy0),int(qx1)+1,int(qy1)+1]
        prior=(int(qx0-.20*scale),int(qx1+.20*scale),int(qy1+.7*scale))
        cue='detected_QR_quadrilateral'
    elif face=='bottom':
        smoothed=ndimage.gaussian_filter1d(gray.astype(float),.6,axis=0)
        nearby_dark=ndimage.minimum_filter1d(gray,size=3,axis=0)<110
        magnitude=np.abs(np.gradient(smoothed,axis=0))
        vertical=(magnitude>12)&(magnitude>np.roll(magnitude,1,axis=0))&(magnitude>=np.roll(magnitude,-1,axis=0))&nearby_dark
        vertical[:int(h*.12)]=False
        vertical[int(h*.88):]=False
        count=ndimage.uniform_filter1d(vertical.sum(axis=0).astype(float),5)
        count[:int(w*.18)]=0
        count[int(w*.82):]=0
        peak=int(count.argmax())
        if count[peak]<max(5,h*.035):return None,None
        active=count>max(3,count[peak]*.60)
        active[:max(0,int(peak-h*.75))]=False
        active[min(w,int(peak+h*.75)+1):]=False
        printed=np.flatnonzero(active)
        if not len(printed):return None,None
        lo,hi=int(printed.min()),int(printed.max())+1
        # Include the complete printed glyphs, not just their strongest
        # strokes. Reject large aperture/rim components before edge search.
        ink=(gray<120)&(a[...,3]>=128)
        n,components,stats,centroids=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
        markers=[v for v in red_markers(a) if abs(v[1]-peak)<h*.65]
        marker=max(markers) if markers else None
        boxes=[]
        glyphs=[]
        for i in range(1,n):
            ix,iy,iw,ih,area=map(int,stats[i])
            cx,cy=centroids[i]
            if lo-h*.18<cx<hi+h*.18 and iw<w*.10 and ih<h*.90 and 3<area<h*h*.10 and .05*h<cy<.95*h and active[ix:ix+iw].any():
                boxes.append([ix,ix+iw])
            circle=.7<iw/max(1,ih)<1.3 and area/max(1,iw*ih)>.55 and ih>h*.08
            in_label=(marker is None or (marker[1]-h*.65<cx<marker[1]+max(5,marker[2]*1.5) and cy<marker[0]-2))
            if abs(cx-peak)<h*.75 and 4<=ih<h*.30 and iw<w*.045 and 3<area<h*h*.05 and not circle and in_label:
                glyphs.append((cx,cy,ix,iy,iw,ih))
        supported_glyphs=[]
        for glyph in glyphs:
            group=[v for v in glyphs if abs(v[0]-glyph[0])<max(4,h*.06)]
            if len(group)>=2 and np.ptp([v[1] for v in group])>h*.12:
                supported_glyphs.extend(group)
        if supported_glyphs:
            boxes.extend([[v[2],v[2]+v[4]] for v in supported_glyphs])
        if boxes:
            lo=min(lo,min(b[0] for b in boxes))
            hi=max(hi,max(b[1] for b in boxes))
        if marker:
            lo=max(lo,int(marker[1]-h*.65))
            hi=min(hi,int(np.ceil(marker[1]+max(5,marker[2]*1.5))))
        if hi-lo>w*.18:raise ValueError('Printed paper columns are not separated from hardware')
        scale=max(hi-lo,w*.035)
        padding=max(.8*scale,h*.6)
        x0=max(0,int(lo-padding))
        x1=min(w,int(hi+padding))
        y0=0
        y1=h
        seed_box=[lo,int(h*.18),hi,int(h*.82)]
        prior=(int(lo-h*.25),int(hi+h*.25),h)
        cue='source_vertical_print_density'
    else:return None,None
    roi=rgb[y0:y1,x0:x1]
    rh,rw=roi.shape[:2]
    if min(rh,rw)<10:return None,None
    margin=max(3,int(rw*.12))
    l=np.median(roi[:,:margin].astype(float),axis=1)
    r=np.median(roi[:,-margin:].astype(float),axis=1)
    t=np.linspace(0,1,rw)[None,:,None]
    background=l[:,None,:]*(1-t)+r[:,None,:]*t
    features=np.clip(128+(roi.astype(float)-background)*2,0,255).astype(np.uint8)
    labels=np.full((rh,rw),cv2.GC_PR_BGD,np.uint8)
    pl=max(margin,prior[0]-x0)
    pr=min(rw-margin,prior[1]-x0)
    labels[:,pl:pr]=cv2.GC_PR_FGD
    labels[:,:margin]=cv2.GC_BGD
    labels[:,-margin:]=cv2.GC_BGD
    if face=='back':
        tail_center=int((seed_box[0]+seed_box[2])/2)-x0
        labels[max(0,prior[2]-y0):]=cv2.GC_PR_BGD
        labels[max(0,prior[2]-y0):,max(margin,int(tail_center-.38*scale)):min(rw-margin,int(tail_center+.38*scale))]=cv2.GC_PR_FGD
        labels[:max(1,int(scale*.08))]=cv2.GC_BGD
    sx0,sy0,sx1,sy1=seed_box
    sx0-=x0
    sx1-=x0
    sy0-=y0
    sy1-=y0
    # Print seeds are certainly paper; white margins within the print block
    # also train the foreground model so the result is not ink-only.
    labels[max(0,sy0):min(rh,sy1),max(margin,sx0):min(rw-margin,sx1)]=cv2.GC_FGD
    labels[np.array(a[y0:y1,x0:x1,3])<(240 if face=='back' else 1)]=cv2.GC_BGD
    cv2.setRNGSeed(0)
    cv2.grabCut(features,labels,None,np.zeros((1,65)),np.zeros((1,65)),5,cv2.GC_INIT_WITH_MASK)
    fg=(labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD)
    n,components,stats,_=cv2.connectedComponentsWithStats(fg.astype(np.uint8),8)
    seed_region=components[max(0,sy0):min(rh,sy1),max(0,sx0):min(rw,sx1)]
    counts=np.bincount(seed_region.ravel(),minlength=n)
    counts[0]=0
    if not counts.max():return None,None
    fg=ndimage.binary_fill_holes(components==counts.argmax())
    result=np.zeros((h,w),bool)
    result[y0:y1,x0:x1]=fg
    result &= a[...,3]>0
    strip_edges=None
    if face=='bottom':
        from phone_normalizer.frame_strip import _line
        valid_rows=np.arange(int(h*.12),int(h*.88))
        valid_rows=valid_rows[result[valid_rows].any(axis=1)]
        if len(valid_rows)<h*.40:raise ValueError('Printed paper has insufficient continuous source rows')
        gradient=np.gradient(ndimage.gaussian_filter(gray.astype(float),.7),axis=1)
        fitted_by_side={}
        common_slope=None
        edge_order=[(seed_box[0],-1),(seed_box[2],1)]
        if marker and marker[1]>w/2:edge_order.reverse()
        for core,direction in edge_order:
            font=max(h*.10,float(np.percentile([v[5] for v in supported_glyphs],85))) if supported_glyphs else h*.12
            quiet=max(4,font*(.55 if direction<0 else .40))
            center_prior=core+direction*quiet
            if marker:
                # This named QC capture profile has a printed red registration
                # dot. Its layout prior supplies a bounded search neighbourhood,
                # not a final mask: both edges are fitted to this source photo.
                label_width=h*.56
                center_prior=marker[1]+label_width*(.20 if direction>0 else -.80)
            radius=6
            xx=np.arange(max(1,int(center_prior)-radius),min(w-1,int(center_prior)+radius+1))
            if not len(xx):raise ValueError('Printed paper edge search is empty')
            best=None
            middle=float(np.median(valid_rows))
            for slope in ([common_slope] if common_slope is not None else np.linspace(-.12,.12,25)):
                columns=np.rint(xx[None,:]+slope*(valid_rows[:,None]-middle)).astype(int)
                columns=np.clip(columns,1,w-2)
                values=-direction*gradient[valid_rows[:,None],columns]
                prior_weight=np.exp(-.5*((xx-center_prior)/3.)**2)
                score=(np.median(values,axis=0)+.4*np.percentile(values,25,axis=0))*prior_weight
                k=int(np.argmax(score))
                candidate=(float(score[k]),slope,float(xx[k]))
                if best is None or candidate[0]>best[0]:best=candidate
            _,slope,center=best
            predicted=center+slope*(valid_rows-middle)
            columns=np.rint(predicted[:,None]+np.arange(-2,3)).astype(int)
            columns=np.clip(columns,1,w-2)
            values=-direction*gradient[valid_rows[:,None],columns]
            measured=columns[np.arange(len(valid_rows)),np.argmax(values,axis=1)]
            good=values.max(axis=1)>.7
            if good.sum()<h*.3:raise ValueError('Printed paper side has weak source contrast')
            line,keep,error=_line(valid_rows[good]+.5,measured[good].astype(float))
            if common_slope is not None:
                intercept=float(np.median(measured[good]-common_slope*(valid_rows[good]+.5)))
                line=np.array([common_slope,intercept])
                residual=np.abs(np.polyval(line,valid_rows[good]+.5)-measured[good])
                keep=residual<=2.5
                error=float(np.percentile(residual[keep],95)) if keep.any() else float('inf')
            if error>2.5:
                from .auto_geometry import consensus_line
                try:line,keep,error=consensus_line(valid_rows[good]+.5,measured[good].astype(float),2.5,.15)
                except ValueError:pass
            if error>2.5 and keep.mean()>=.6:
                # A real paper strip can bow around the frame. Fit its measured
                # source curve instead of forcing a straight protection box.
                yy_fit=valid_rows[good][keep]+.5
                xx_fit=measured[good][keep].astype(float)
                curve=np.polyfit(yy_fit,xx_fit,2)
                curve_error=float(np.percentile(np.abs(np.polyval(curve,yy_fit)-xx_fit),95))
                displacement=np.polyval(curve,np.array([0,h/2,h]))-np.polyval(line,np.array([0,h/2,h]))
                if curve_error<=2.5 and np.max(np.abs(displacement))<=5:
                    line,error=curve,curve_error
            if error>2.5 or keep.mean()<.6:
                raise ValueError(f'Printed paper side is not independently resolved: center={center:.1f}, residual={error:.2f}, support={keep.mean():.2f}')
            fitted_by_side[direction]=line
            if common_slope is None:common_slope=float(np.polyval(np.polyder(line),h/2))
        fitted=[fitted_by_side[-1],fitted_by_side[1]]
        yy=np.arange(h)[:,None]
        xx=np.arange(w)[None,:]
        l=np.polyval(fitted[0],yy+.5)-.6
        r=np.polyval(fitted[1],yy+.5)+.6
        if np.any(r-l<5) or np.any(r-l>w*.18):raise ValueError('Printed paper width is inconsistent')
        result=(xx>=l)&(xx<=r)&(a[...,3]>0)
        strip_edges=[line.tolist() for line in fitted]
    proof=dict(method='printed_seed_local_background_grabcut_v1',cue=cue,
        seed_box=seed_box,analysis_roi=[x0,y0,x1,y1],pixels=int(result.sum()),source_strip_edges=strip_edges)
    if face=='bottom' and resolve_end:result,proof=trim_strip_to_source_end(a,result,proof,font)
    return result,proof


def _trim_strip_marker_end(a,paper,proof,font=None):
    """Resolve the physical paper end; do not freeze the metal below a label."""
    h,w=paper.shape
    font=float(font or h*.13)
    markers=[v for v in red_markers(a) if paper[min(h-1,int(v[0])),min(w-1,int(v[1]))]]
    if not markers:return paper,dict(proof,source_paper_end='unresolved_no_marker')
    cy,cx,bw,bh=max(markers)
    predicted=cy+h*.56*.25
    radius=9
    if predicted>=h-2:
        return paper,dict(proof,source_paper_end='continues_to_face_canvas',red_marker=[cx,cy,bw,bh])
    ys=np.arange(max(int(cy+bh),int(predicted-radius)),min(h-2,int(predicted+radius)+1))
    if len(ys)<3:raise ValueError('Paper end falls outside the measurable frame')
    gray=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2GRAY).astype(float)
    gy=-np.gradient(ndimage.gaussian_filter1d(gray,.8,axis=0),axis=0)
    profile=[]
    for y in ys:
        xx=np.flatnonzero(paper[y])
        if len(xx)<10:
            profile.append(0.)
            continue
        cols=np.concatenate([xx[2:min(7,len(xx)//3)],xx[max(0,len(xx)-7):len(xx)-2]])
        profile.append(float(np.median(gy[y,cols])))
    weighted=np.array(profile)*np.exp(-.5*((ys-predicted)/5.)**2)
    peak=int(np.argmax(weighted))
    end=int(ys[peak])+1
    if peak in (0,len(ys)-1) or profile[peak]<.7:
        raise ValueError(f'Physical paper bottom edge lacks independent source support: predicted={predicted:.1f}, search={ys[0]}..{ys[-1]}, peak={ys[peak]}, strength={profile[peak]:.2f}')
    result=paper.copy()
    result[end+1:]=False
    return result,dict(proof,source_paper_end=end,red_marker=[cx,cy,bw,bh],source_end_gradient=float(profile[peak]))


def trim_strip_to_source_end(a,paper,proof,font=None):
    """Prefer unchanged source closures; retry source-aligned independent proof."""
    from .bottom_paper_audit import guard_bottom_paper_end
    try:
        result,info=_trim_strip_marker_end(a,paper,proof,font)
        if (info.get('source_paper_end')=='unresolved_no_marker' and info.get('source_strip_edges')
                and proof.get('method')!='white_paper_component_with_enclosed_print_v1'):
            from .bottom_paper_closure import resolve_unmarked_strip_end
            result,info=resolve_unmarked_strip_end(a,result,info)
        return guard_bottom_paper_end(a,result,info)
    except ValueError as original_error:
        if not proof.get('source_strip_edges'):raise
        from .bottom_paper_closure import resolve_aligned_strip_end
        try:
            result,info=resolve_aligned_strip_end(a,paper,proof)
            return guard_bottom_paper_end(a,result,info)
        except ValueError as aligned_error:
            raise ValueError('Bottom paper end unresolved: '+str(original_error)+
                '; source-aligned proof: '+str(aligned_error)) from aligned_error


def source_paper_tail(a,paper,proof,physical_end=None):
    """Resolve the printed back-label stem through the body's dark turn.

    White-component and GrabCut masks are seeds, not physical paper edges:
    both can collapse to isolated ink when the paper enters the body shadow.
    Fit the two visible source sides independently, then require printed
    source detail at the terminal rows before carrying those sides onward.
    Only alpha-visible pixels between these measured sides become paper.
    """
    from phone_normalizer.frame_strip import _line
    canvas_h,w=paper.shape
    ys,xs=np.nonzero(paper)
    if not len(ys):return paper,proof
    # Raw photographs contain the stand and blank canvas below the phone.
    # Geometry supplies its independently measured body contact plane; a
    # tight texture instead ends at its already reviewed visible canvas.
    ends=np.full(w,float(canvas_h)) if physical_end is None else np.asarray(physical_end,dtype=float).reshape(-1)
    if ends.shape!=(w,) or not np.isfinite(ends).all():
        raise ValueError('Paper tail requires one finite physical end per source column')
    h=min(canvas_h,int(np.ceil(np.max(ends[int(xs.min()):int(xs.max())+1]))))
    if h<=0:raise ValueError('Paper tail physical end lies outside source foreground')
    first,last=int(ys.min()),int(ys.max())
    height=last-first+1
    if physical_end is not None and last>h+2:
        # A caller-supplied paper tail already crossing the phone contour is
        # not a missing-contact reconstruction. Preserve its source mask.
        return paper,dict(proof,source_paper_tail=dict(status='existing_paper_crosses_body_contact'))
    if last<h-3:
        edge=np.flatnonzero(paper[last])
        if len(edge)>max(8,.015*w) and len(edge)/(edge[-1]-edge[0]+1)>.9:
            lo,hi=int(edge[0]),int(edge[-1])
            cols=np.arange(lo+2,hi-1)
            outside=np.r_[np.arange(max(0,lo-8),max(0,lo-3)),np.arange(min(w,hi+4),min(w,hi+9))]
            if len(cols)>=8 and len(outside)>=8:
                before=np.median(a[max(first,last-2):last+1,cols,:3].astype(float),axis=0)
                after=np.median(a[last+1:last+4,cols,:3].astype(float),axis=0)
                metal=np.median(a[last+1:last+4,outside,:3].astype(float),axis=(0,1))
                transition=np.linalg.norm(before-after,axis=1)
                # An actual closed label may end above the body. Its complete
                # transverse RGB transition and newly exposed adjacent metal
                # provide evidence to keep the original mask, without fitting
                # a nonexistent continuation down to the canvas.
                metal_error=np.linalg.norm(after-metal,axis=1)
                if np.mean(transition>3)>=.75 and np.percentile(metal_error,75)<=max(3.,np.median(transition)*.25):
                    return paper,dict(proof,source_paper_tail=dict(status='source_closed_label',
                        source_end_row=last,transition_support=float(np.mean(transition>3)),
                        exposed_metal_error_p75=float(np.percentile(metal_error,75))))
    if last<h-max(20,.10*height):
        return paper,dict(proof,source_paper_tail=dict(status='label_ends_before_body_contact'))
    if physical_end is not None:
        # Once geometry has independently located the real end, a variable
        # GrabCut ink fragment must not decide the source fitting interval.
        last=h-1
        height=h-first
    start=int(first+.65*height)
    stop=last-max(10,int(.07*height))
    rows=np.arange(start,stop)
    if len(rows)<16:raise ValueError('Paper tail has insufficient source rows')
    lefts=[]
    rights=[]
    for row in rows[:max(12,len(rows)//4)]:
        xx=np.flatnonzero(paper[row])
        if len(xx)>6 and len(xx)/(xx[-1]-xx[0]+1)>.9:
            lefts.append(xx[0])
            rights.append(xx[-1])
    if len(lefts)<8:raise ValueError('Paper tail lacks a continuous printed-label seed')
    prior=[float(np.median(lefts)),float(np.median(rights))]
    width=prior[1]-prior[0]
    if not .015*w<width<.18*w:raise ValueError('Paper tail is not independently separated from the body')
    gray=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2GRAY).astype(float)
    gradient=np.gradient(ndimage.gaussian_filter(gray,(.6,.7)),axis=1)
    fitted=[]
    evidence=[]
    middle=float(np.median(rows))
    radius=max(7,int(width*.17))
    for center,sign in zip(prior,[1,-1]):
        centers=np.arange(max(1,int(center)-radius),min(w-2,int(center)+radius+1))
        best=None
        for slope in np.linspace(-.16,.16,65):
            columns=np.rint(centers[None,:]+slope*(rows[:,None]-middle)).astype(int)
            values=sign*gradient[rows[:,None],columns]
            weight=np.exp(-.5*((centers-center)/(radius*.8))**2)
            score=(np.median(values,axis=0)+.35*np.percentile(values,25,axis=0))*weight
            index=int(score.argmax())
            candidate=(float(score[index]),float(slope),float(centers[index]))
            if best is None or candidate[0]>best[0]:best=candidate
        strength,slope,center=best
        predicted=center+slope*(rows-middle)
        columns=np.rint(predicted[:,None]+np.arange(-2,3)).astype(int)
        values=sign*gradient[rows[:,None],columns]
        measured=columns[np.arange(len(rows)),np.argmax(values,axis=1)]
        good=values.max(axis=1)>.7
        if good.mean()<.6:raise ValueError('Paper tail side lacks independent source contrast')
        line,keep,error=_line(rows[good]+.5,measured[good].astype(float))
        if error>2.5 or keep.mean()<.6:raise ValueError('Paper tail side is not independently resolved')
        fitted.append(line);evidence.append(dict(coefficients=line.tolist(),source_support=float(good.mean()),
            residual_p95=float(error),median_strength=strength))
    yy=np.arange(start,h)[:,None]
    xx=np.arange(w)[None,:]
    left=np.polyval(fitted[0],yy+.5)-.6
    right=np.polyval(fitted[1],yy+.5)+.6
    if np.any(right-left<width*.65) or np.any(right-left>width*1.35):
        raise ValueError('Paper tail source boundaries cross or diverge')
    # The terminal paper must still contain source print. A short label that
    # ends above the contact cannot turn a fitted strip of metal into paper.
    detail=ndimage.gaussian_filter1d(gray,3,axis=1)-gray
    terminal_rows=np.arange(max(start,h-max(12,min(32,int(.08*height)))),h)
    inside=[]
    outside=[]
    visible_rows=0
    printed_rows=0
    for row in terminal_rows:
        lo,hi=[int(round(np.polyval(line,row+.5))) for line in fitted]
        core=detail[row,max(0,lo+3):min(w,hi-2)]
        visible=a[row,max(0,lo+3):min(w,hi-2),3]>=128
        visible &= row<=ends[max(0,lo+3):min(w,hi-2)]
        if visible.sum()<8:continue
        core=core[visible]
        visible_rows+=1
        printed_rows+=int(np.sum(core>8)>=3)
        inside.extend(core.tolist())
        outside.extend(detail[row,max(0,lo-15):max(0,lo-4)].tolist())
        outside.extend(detail[row,min(w,hi+5):min(w,hi+16)].tolist())
    if (visible_rows<8 or printed_rows<visible_rows*.6 or not outside
            or np.percentile(inside,95)<np.percentile(outside,95)+3):
        raise ValueError('Paper tail continuation lacks independent terminal print evidence')
    result=paper.copy()
    region=(xx>=left)&(xx<=right)&(a[start:h,:,3]>0)
    if physical_end is not None:region &= yy<=ends[None,:]
    vicinity=(xx>=min(prior)-radius*2)&(xx<=max(prior)+radius*2)
    result[start:h]=np.where(vicinity,region,result[start:h])
    return result,dict(proof,pixels=int(result.sum()),source_paper_tail=dict(
        method='printed_tail_source_side_consensus_v1',source_rows=[start,stop],sides=evidence,
        physical_end_source='independent_body_contact_plane' if physical_end is not None else 'tight_visible_canvas',
        physical_end_at_label=[float(ends[int(np.clip(v,0,w-1))]) for v in prior],
        terminal_visible_rows=visible_rows,terminal_printed_rows=printed_rows,
        terminal_print_p95=float(np.percentile(inside,95)),adjacent_metal_print_p95=float(np.percentile(outside,95)),
        alpha_unchanged=True,added_paper_pixels=int((result&~paper).sum()),removed_metal_pixels=int((paper&~result).sum())))


def paper_mask(image,face,resolve_end=True,source_tail=True):
    a=np.array(image.convert('RGBA'))
    h,w=a.shape[:2]
    rgb=a[...,:3]
    mask=np.zeros((h,w),bool)
    if face not in ('back','bottom'):return mask,dict(method='profile_no_label_face',components=[])
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    white=(hsv[...,1]<65)&(hsv[...,2]>155)&(rgb.min(axis=2)>120)&(a[...,3]>=(240 if face=='back' else 128))
    if face=='back':white[:int(h*.55)]=False
    if face=='bottom':
        # A white paper strip can touch a specular outer rail. Discover its
        # printed interior independently, rather than merging the whole rail.
        band=max(2,int(h*.10))
        white[:band]=False
        white[h-band:]=False
    opaque=a[...,3]>=128
    widest=int(np.argmax(opaque.sum(axis=1)))
    body_x=np.flatnonzero(opaque[widest])
    if not len(body_x):raise ValueError('Paper detection requires visible phone foreground')
    body_left,body_right=int(body_x[0]),int(body_x[-1])
    body_width=body_right-body_left
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(white.astype(np.uint8),8)
    selected=[]
    source_strip_edges=[]
    for i in range(1,n):
        x,y,bw,bh,area=map(int,stats[i])
        cx,cy=centroids[i]
        if area<max(20,.00012*h*w) or not .18*w<cx<.82*w:continue
        if face=='back' and not body_left+.15*body_width<cx<body_right-.15*body_width:continue
        if face=='back' and not (.008*w<bw<.18*w and bh>.02*h):continue
        if face=='bottom' and not (.008*w<bw<.18*w and bh>.20*h):continue
        component=(labels==i).astype(np.uint8)
        contours,_=cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        polygon=np.zeros_like(component)
        cv2.drawContours(polygon,contours,-1,1,cv2.FILLED)
        # Printed text/QR supplies a second cue; bright metal or a flash alone
        # cannot become a protected sticker.
        ink=(rgb.mean(axis=2)<110)&(polygon>0)
        if ink.sum()<max(8,polygon.sum()*.02):continue
        if face=='bottom':
            sy,sx=np.nonzero(component)
            # Fit the two actual paper sides from the white margins on source
            # rows. The signed print holes are filled, not painted or edited.
            unique=np.unique(sy)
            lefts=np.array([sx[sy==r].min() for r in unique])
            rights=np.array([sx[sy==r].max() for r in unique])
            widths=rights-lefts+1
            good=widths>=np.percentile(widths,65)
            if good.sum()<max(8,h*.2):continue
            lfit=np.polyfit(unique[good],lefts[good],1)
            rfit=np.polyfit(unique[good],rights[good],1)
            source_strip_edges.append([lfit.tolist(),rfit.tolist()])
            yy=np.arange(h)[:,None]
            xx=np.arange(w)[None,:]
            polygon=((xx>=np.polyval(lfit,yy)-.5)&(xx<=np.polyval(rfit,yy)+.5)&(a[...,3]>0)).astype(np.uint8)
        mask|=polygon>0
        selected.append(dict(box=[x,y,x+bw,y+bh],white_pixels=area,ink_pixels=int(ink.sum())))
    if not mask.any():
        try:recovered,proof=seeded_paper(a,face,resolve_end=resolve_end)
        except ValueError as error:
            if resolve_end:raise
            return mask,dict(method='unresolved_source_label_fit_hint',reason=str(error),pixel_protection=False)
        if recovered is not None:
            if not resolve_end:return recovered,dict(proof,usage='material_fit_exclusion_only',pixel_protection=False)
            return source_paper_tail(a,recovered,proof) if face=='back' and source_tail else (recovered,proof)
    proof=dict(method='white_paper_component_with_enclosed_print_v1',components=selected)
    if face=='bottom' and len(source_strip_edges)==1:
        proof['source_strip_edges']=source_strip_edges[0]
        proof['paper_side_evidence']='current_source_white_component_margin_fits_with_enclosed_print'
    if not resolve_end:return mask,dict(proof,usage='material_fit_exclusion_only',pixel_protection=False)
    if face=='bottom' and mask.any():mask,proof=trim_strip_to_source_end(a,mask,proof)
    if face=='back' and source_tail and mask.any():mask,proof=source_paper_tail(a,mask,proof)
    return mask,proof


def source_color(image,mask):
    a=np.array(image.convert('RGBA'))
    rgb=a[...,:3]
    samples=rgb[mask&(a[...,3]>=240)]
    if len(samples)<20:raise ValueError('Too few opaque material pixels')
    return np.median(samples,axis=0)


def save_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)
    return str(Path(path).resolve())


def reference_box(a,mask):
    """Choose a complete, opaque source patch within this material only."""
    from .lighting_review import lightness
    opaque=mask&(a[...,3]>=250)
    h,w=mask.shape
    L=lightness(a[...,:3])
    target=float(np.percentile(L[opaque],60)) if opaque.any() else 0
    distance=ndimage.distance_transform_edt(opaque)
    for bh,bw in ((7,7),(12,3),(3,12),(24,1),(1,24)):
        if bh>h or bw>w:continue
        valid=ndimage.minimum_filter(opaque.astype(np.uint8),size=(bh,bw),mode='constant')>0
        yy,xx=np.nonzero(valid)
        if not len(xx):continue
        score=np.abs(L[yy,xx]-target)-np.minimum(distance[yy,xx],6)*.05
        i=int(np.argmin(score))
        y,x=int(yy[i]),int(xx[i])
        y0=max(0,y-bh//2)
        x0=max(0,x-bw//2)
        y1=min(h,y0+bh)
        x1=min(w,x0+bw)
        if opaque[y0:y1,x0:x1].all() and (y1-y0)*(x1-x0)>=20:return [x0,y0,x1,y1]
    raise ValueError('No complete opaque source reference patch for material domain')


def front_metal(image, *, allow_partial=False):
    """Measure the glass/rim transition on four straight source edges."""
    a=np.array(image.convert('RGBA'))
    h,w=a.shape[:2]
    opaque=a[...,3]>=128
    distance=ndimage.distance_transform_edt(np.pad(a[...,3]>=128,1))[1:-1,1:-1]
    y=np.arange(int(h*.30),int(h*.70))
    left=np.median(np.argmax(opaque[y],axis=1))
    right=np.median(w-1-np.argmax(opaque[y,::-1],axis=1))
    gray=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2GRAY).astype(float)
    g=np.gradient(ndimage.gaussian_filter1d(gray,.8,axis=1),axis=1)
    profile=np.median(g[y],axis=0)
    transitions=[]
    support_checks=[]
    x=np.arange(int(w*.30),int(w*.70))
    top=np.median(np.argmax(opaque[:,x],axis=0))
    bottom=np.median(h-1-np.argmax(opaque[::-1,x],axis=0))
    gy=np.gradient(ndimage.gaussian_filter1d(gray,.8,axis=0),axis=0)
    yprofile=np.median(gy[:,x],axis=1)
    for edge_index,(edge,sign,values_profile,extent) in enumerate(((left,1,profile,w),(right,-1,profile,w),(top,1,yprofile,h),(bottom,-1,yprofile,h))):
        offsets=np.arange(-2,max(8,int(w*.045)))
        xx=np.rint(edge+sign*offsets).astype(int)
        xx=np.clip(xx,0,extent-1)
        # The metal-to-glass transition darkens inwards. The opposite sign is
        # the transparent edge, while a deeper, weaker transition is the LCD
        # bezel and must not be included in the aluminum fitting mask.
        values=-sign*values_profile[xx]
        from scipy.signal import find_peaks
        # Alpha's soft outer shoulder also creates a darkening RGB peak.
        # A metal/glass boundary must be supported by opaque source pixels
        # across the sampled straight edge, not just a strong RGB gradient.
        alpha_samples=a[y[:,None],xx[None,:],3] if edge_index<2 else a[xx[:,None],x[None,:],3].T
        opaque_support=np.mean(alpha_samples>=240,axis=0)
        valid=(offsets>=(6 if edge_index<2 else 1))&(opaque_support>=.8)
        if not valid.any():
            if allow_partial:
                transitions.append(-1.)
                support_checks.append(0.)
                continue
            raise ValueError('Front glass/metal transition lacks opaque support')
        peaks,_=find_peaks(values,height=max(.5,float(values[valid].max())*.30))
        peaks=peaks[valid[peaks]]
        if not len(peaks):
            if allow_partial:
                transitions.append(-1.)
                support_checks.append(0.)
                continue
            raise ValueError('Front glass/metal transition is uncertain')
        selected=int(peaks[0] if edge_index<2 else peaks[np.argmax(values[peaks])])
        transitions.append(float(np.abs(xx[selected]-edge)))
        support_checks.append(float(opaque_support[selected]))
    thickness=np.array(transitions)+1
    valid_width = (thickness>=2)&(thickness<=w*.045)
    if not allow_partial and not valid_width.all():raise ValueError('Implausible front metal rim thickness')
    if allow_partial:
        if valid_width.sum()<2:
            raise ValueError('Fewer than two front metal edges have usable source evidence')
        thickness[~valid_width]=0.
    # Photographing the bevel exposes different widths on the four edges.
    # Use the local contour normal to interpolate only around curved corners;
    # a side width must not extend across bottom glass or leave a top rim out.
    dy,dx=np.gradient(ndimage.gaussian_filter(distance,3))
    total=np.maximum(np.abs(dx)+np.abs(dy),1e-8)
    vertical=np.where(dx>=0,thickness[0],thickness[1])
    horizontal=np.where(dy>=0,thickness[2],thickness[3])
    local=(np.abs(dx)*vertical+np.abs(dy)*horizontal)/total
    observed = (a[...,3]>0)&(distance<=local)
    if allow_partial:
        observed &= (((vertical>0)&(abs(dx)/total>=.92)) |
                     ((horizontal>0)&(abs(dy)/total>=.92)))
    return observed,dict(method='four_source_glass_rim_gradients_v3_opaque_boundary',opaque_boundary_support=support_checks,edge_order=['left','right','top','bottom'],thickness_px=thickness.tolist(),edge_measurements_px=transitions)


def rear_panel(image):
    """Measure the actual inset rear panel seam in this studio capture.

    Independent straight-edge peaks and four source-supported rounded corners
    replace the old image-height split. Only classifies material; never edits
    the silhouette or alpha. Unsupported captures are rejected.
    """
    from scipy.signal import find_peaks
    a=np.array(image.convert('RGBA'))
    h,w=a.shape[:2]
    gray=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2GRAY).astype(float)
    ridge=ndimage.gaussian_filter(gray,3)-ndimage.gaussian_filter(gray,.6)
    vertical=np.percentile(ridge[int(h*.45):int(h*.70)],70,axis=0)
    horizontal=np.median(ridge[:,int(w*.3):int(w*.7)],axis=1)
    def peak(profile,start,stop,last=False):
        lo,hi=int(len(profile)*start),int(len(profile)*stop)
        values=profile[lo:hi]
        peaks,_=find_peaks(values,height=max(.8,float(values.max())*.25),distance=5)
        if not len(peaks):raise ValueError('Rear panel boundary is uncertain')
        index=int(peaks[-1] if last else peaks[np.argmax(values[peaks])])+lo
        return index,float(profile[index])
    left,ls=peak(vertical,.04,.13)
    right,rs=peak(vertical,.87,.96)
    top,ts=peak(horizontal,.27,.39,True)
    bottom_fallback=None
    try:
        bottom,bs=peak(horizontal,.90,.99)
    except ValueError:
        bottom,bs=None,0.0
    if not .7*w<right-left<.95*w or min(ls,rs,ts)<2:
        raise ValueError('Rear panel has insufficient independent seam evidence')
    angles=np.linspace(.08,np.pi/2-.08,100)
    def measure_corners(top_y, bot_y):
        found=[]
        for x,y,sx,sy in [(left,top_y,1,1),(right,top_y,-1,1),(left,bot_y,1,-1),(right,bot_y,-1,-1)]:
            radii=np.arange(int(w*.035),int(w*.2))
            scores=[]
            for r in radii:
                xx=x+sx*r*(1-np.cos(angles))
                yy=y+sy*r*(1-np.sin(angles))
                scores.append(float(ndimage.map_coordinates(ridge,[yy,xx],order=1).mean()))
            radius=int(radii[np.argmax(scores)])
            supported=not (max(scores)<2 or radius in (radii[0],radii[-1]))
            found.append(dict(radius=radius,mean_seam_evidence=max(scores),supported=supported))
        return found
    if bottom is None or bs<2:
        # OPT-05: On dark anodized backs (e.g. deep blue) where the centered QC sticker
        # and lower studio shadow attenuate the 0.3..0.7 horizontal median ridge below 2.0,
        # require strong independent support on the other three edges (>= 6.0), re-measure
        # on sticker-free flanks inside the rim-thickness prior band, and verify all four
        # corners independently before accepting.
        if min(ls,rs,ts)<6.0:
            raise ValueError('Rear panel has insufficient independent seam evidence')
        rim=int(round(.5*(left+(w-1-right))))
        lo_b=max(int(h*.90),h-1-int(round(rim*1.45)))
        hi_b=min(int(h*.99),h-1-int(round(rim*.60))+1)
        flank_l=np.median(ridge[:,int(w*.18):int(w*.40)],axis=1)
        flank_r=np.median(ridge[:,int(w*.60):int(w*.82)],axis=1)
        flanks=np.median(ridge[:,np.r_[int(w*.18):int(w*.40),int(w*.60):int(w*.82)]],axis=1)
        cand_rows=[]
        if hi_b>lo_b+4:
            flank_idx=lo_b+int(np.argmax(flanks[lo_b:hi_b]))
            flank_score=float(flanks[flank_idx])
            side_max=max(float(flank_l[flank_idx]),float(flank_r[flank_idx]))
            if flank_score>=.9 and side_max>=1.2:
                cand_rows.append((flank_idx,flank_score,'sticker_free_flank_peak'))
            sym_idx=int(np.clip(h-1-rim,lo_b,hi_b-1))
            if sym_idx!=flank_idx and (flank_score>=.9 or side_max>=1.2):
                cand_rows.append((sym_idx,float(flanks[sym_idx]),'side_rim_symmetry_prior'))
        best_choice=None
        for cand_bot,cand_score,cand_mode in cand_rows:
            cc=measure_corners(top,cand_bot)
            if all(c['supported'] for c in cc):
                corner_min=min(c['mean_seam_evidence'] for c in cc)
                if best_choice is None or corner_min>best_choice[0]:
                    best_choice=(corner_min,cand_bot,cand_score,cand_mode,cc)
        if best_choice is None:
            raise ValueError('Rear panel has insufficient independent seam evidence')
        _,bottom,bs,bottom_fallback,corners=best_choice
    else:
        corners=measure_corners(top,bottom)
    weak=[i for i,c in enumerate(corners) if not c['supported']]
    if len(weak)>1:
        # A strong camera-plateau lower bevel near 0.28*h can raise the 0.25*max
        # peak threshold above the actual inset-panel top seam (~0.32*h). Check
        # lower ridge peaks (>= 2.0) in the same band against the same strict
        # corner-support gate before rejecting.
        lo_t,hi_t=int(len(horizontal)*.27),int(len(horizontal)*.39)
        alt_peaks,_=find_peaks(horizontal[lo_t:hi_t],height=2.,distance=5)
        for p in reversed(alt_peaks):
            cand_top=int(p)+lo_t
            if cand_top<=top:
                continue
            cand_corners=measure_corners(cand_top,bottom)
            cand_weak=[i for i,c in enumerate(cand_corners) if not c['supported']]
            if len(cand_weak)<=1:
                top,ts=cand_top,float(horizontal[cand_top])
                corners,weak=cand_corners,cand_weak
                break
    # Lighting direction can make one seam corner read bright instead of dark.
    # With all four edges and three corners measured, borrow the radius of the
    # mirrored corner on the same row (same y, so perspective keystone matches).
    # Two or more weak corners still reject: the panel is then not measured.
    if len(weak)>1 or (weak and min(ls,rs,ts,bs)<2):
        raise ValueError('Rear panel corner lacks source seam support')
    for i in weak:
        partner=corners[i^1]
        corners[i].update(measured_radius=corners[i]['radius'],radius=partner['radius'],
                          radius_source='mirrored_same_row_corner')
    # Fit corners independently: perspective can expose different radii.
    yy,xx=np.indices((h,w))
    panel=(xx>=left)&(xx<=right)&(yy>=top)&(yy<=bottom)
    for (x,y,sx,sy),c in zip([(left,top,1,1),(right,top,-1,1),(left,bottom,1,-1),(right,bottom,-1,-1)],corners):
        r=c['radius']
        cx=x+sx*r
        cy=y+sy*r
        corner=((xx-cx)*sx<0)&((yy-cy)*sy<0)
        panel &= ~corner|((xx-cx)**2+(yy-cy)**2<=r*r)
    proof=dict(method='source_inset_panel_seam_v1',bounds=[left,top,right,bottom],
        edge_evidence=[ls,ts,rs,bs],corners=corners,source_rgba_sha256=digest_image_array(a))
    if bottom_fallback is not None:
        proof['bottom_seam_fallback']=bottom_fallback
    return panel,proof


def digest_image_array(a):
    import hashlib
    return hashlib.sha256(a.tobytes()).hexdigest()



def rear_body_contour(image):
    """Illumination coordinates follow the body, never the protruding buttons.

    A quantile quadratic estimates each exposed long edge from the current
    alpha, rejecting outward hardware. This is only a coordinate mask: the
    saved image silhouette and editable button pixels are never cropped.
    """
    from scipy.optimize import linprog
    a=np.array(image.convert('RGBA'))
    h,w=a.shape[:2]
    inside=a[...,3]>=128
    rows=np.arange(int(h*.12),int(h*.88),max(1,h//500))
    if len(rows)<60 or not inside[rows].any(axis=1).all():
        raise ValueError('Rear body lacks continuous source edges')
    t=rows/h*2-1
    X=np.column_stack([t*t,t,np.ones(len(t))])
    n=len(rows)
    edges=[np.argmax(inside,axis=1),w-1-np.argmax(inside[:,::-1],axis=1)]
    virtual=inside.copy()
    proof=dict(method='source_body_quantile_contour_v1',sides={})
    yy=np.arange(h)
    xx=np.arange(w)[None,:]
    ramp=np.clip(np.minimum(yy-h*.12,h*.88-yy)/(h*.025),0,1)
    ramp=ramp*ramp*(3-2*ramp)
    for side,edge,q,sign in zip(('left','right'),edges,(.75,.25),(-1,1)):
        result=linprog(np.r_[np.zeros(3),np.full(n,q),np.full(n,1-q)],
            A_eq=np.column_stack([X,np.eye(n),-np.eye(n)]),b_eq=edge[rows],
            bounds=[(None,None)]*3+[(0,None)]*(2*n),method='highs')
        if not result.success:raise ValueError('Rear body contour fit failed')
        coefficients=result.x[:3]
        curve=np.polyval(coefficients,yy/h*2-1)
        residual=np.abs(edge[rows]-curve[rows])
        support=float(np.mean(residual<=1.5))
        if support<.55 or np.max(np.abs(edge[rows]-curve[rows]))>w*.025:
            raise ValueError('Rear body contour lacks independent source support')
        blended=edge+(curve-edge)*ramp
        strip=xx<w*.1 if side=='left' else xx>w*.9
        replacement=xx>=blended[:,None] if side=='left' else xx<=blended[:,None]
        virtual=np.where(strip&((ramp>0)[:,None]),replacement,virtual)
        protrusion=(sign*(edge-curve)>2)&(ramp>.99)
        protrusion=ndimage.binary_closing(protrusion,iterations=3)
        components,count=ndimage.label(protrusion)
        ranges=[]
        for label in range(1,count+1):
            found=np.flatnonzero(components==label)
            if len(found)>=max(10,h*.012):ranges.append([int(found[0]),int(found[-1])+1])
        proof['sides'][side]=dict(coefficients=coefficients.tolist(),source_support=support,protrusion_rows=ranges)
    if np.any(virtual.sum(axis=1)[rows]<w*.75):raise ValueError('Rear body contour width is inconsistent')
    return virtual,proof

def rear_camera_glass(a, remaining):
    """Separate interior camera components from dark outer-body fragments.

    Camera glass on this rear-view capture is enclosed by opaque phone pixels.
    A round bounding box alone cannot authenticate a silhouette arc as glass.
    The one-pixel neighbourhood tests source separation, not a protected rim.
    """
    h,w=a.shape[:2]
    gray=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2GRAY)
    upper=np.zeros((h,w),bool)
    upper[:int(h*.30)]=True
    upper_samples=gray[remaining&upper]
    p15=float(np.percentile(upper_samples,15)) if upper_samples.size else 35.
    dark=(gray<max(35.,p15))&remaining&upper
    n,labels,stats,_=cv2.connectedComponentsWithStats(dark.astype(np.uint8),8)
    glass=np.zeros((h,w),bool)
    interior=ndimage.binary_erosion(a[...,3]>=240,border_value=0)
    accepted=[]
    outer_fragments=[]
    shadow_arcs=[]
    oversized_dark_merged=False
    for i in range(1,n):
        x,y,bw,bh,area=map(int,stats[i])
        if (bw>=.35*w or bh>=.35*w) and area>.02*w*w:
            oversized_dark_merged=True
        if .025*w<bw<.35*w and .025*w<bh<.35*w and .5<bw/max(1,bh)<2 and area>40:
            component=ndimage.binary_fill_holes(labels==i)
            outer=int(np.count_nonzero(component&~interior))
            evidence=dict(box=[x,y,bw,bh],source_component_pixels=area,
                          filled_pixels=int(component.sum()),outer_neighbourhood_pixels=outer)
            if outer:
                outer_fragments.append(evidence)
                continue
            # A cast-shadow crescent can have a round box (and even enclose
            # a complete hole). Its SOURCE occupancy is not a glass disk.
            # Test before hole filling; otherwise a thin closed ring passes.
            occupancy=area/max(1,bw*bh)
            if occupancy < .50:
                shadow_arcs.append(dict(evidence,source_box_occupancy=occupancy))
                continue
            glass|=component
            accepted.append(evidence)
    # On underexposed dark-anodized backs (e.g. deep blue where plateau metal
    # sits near 30-45 gray and p15 < 35), the 35-gray floor can merge plateau
    # metal with dark lens disks into one oversized component (>0.35*w).
    # Re-separate remaining compact dark lens disks using strictly lower
    # source thresholds without absorbing shadow arcs or plateau metal.
    dark_metal_recovered=[]
    if oversized_dark_merged and p15 < 35.:
        for sub_thr in (14., 20., 26.):
            if sub_thr >= max(35., p15):
                continue
            dark_sub=(gray<sub_thr)&remaining&upper&~glass
            ns,labels_s,stats_s,_=cv2.connectedComponentsWithStats(dark_sub.astype(np.uint8),8)
            for i in range(1,ns):
                x,y,bw,bh,area=map(int,stats_s[i])
                if not (.04*w<bw<.35*w and .04*w<bh<.35*w and .65<=bw/max(1,bh)<=1.5 and area>200):
                    continue
                occupancy=area/max(1,bw*bh)
                if occupancy<.55:
                    continue
                component=ndimage.binary_fill_holes(labels_s==i)
                if np.any(component&~interior) or np.any(component&glass):
                    continue
                ring=ndimage.binary_dilation(component,iterations=12)&~ndimage.binary_dilation(component,iterations=4)&remaining&~glass
                if ring.sum()<50:
                    continue
                contrast=float(np.median(gray[ring])-np.median(gray[component]))
                if contrast<18.:
                    continue
                evidence=dict(box=[x,y,bw,bh],source_component_pixels=area,
                              filled_pixels=int(component.sum()),outer_neighbourhood_pixels=0,
                              source_box_occupancy=float(occupancy),ring_contrast_gray=contrast,
                              sub_threshold_gray=sub_thr,detection='dark_plateau_separated_lens')
                glass|=component
                accepted.append(evidence)
                dark_metal_recovered.append(evidence)
    # On bright metallic backs (e.g. silver where plateau metal ~220+), the 3
    # large lenses alone occupy ~15% of the upper frame so p15 can bisect a
    # mid-dark LiDAR disk (~50-60 gray). Recover disjoint compact circular
    # hardware surrounded by much brighter metal without absorbing shadow arcs.
    mid_contrast_accepted=[]
    if upper_samples.size:
        p60=float(np.percentile(upper_samples,60))
        mid_thr=min(110.,max(35.,p15,p60*.45))
        if p60>120. and mid_thr>max(35.,p15)+5.:
            dark2=(gray<mid_thr)&remaining&upper
            n2,labels2,stats2,_=cv2.connectedComponentsWithStats(dark2.astype(np.uint8),8)
            for i in range(1,n2):
                x,y,bw,bh,area=map(int,stats2[i])
                if not (.04*w<bw<.16*w and .04*w<bh<.16*w and .75<=bw/max(1,bh)<=1.33 and area>200):
                    continue
                occupancy=area/max(1,bw*bh)
                if occupancy<.60:
                    continue
                component=ndimage.binary_fill_holes(labels2==i)
                if np.any(component&~interior) or np.any(component&glass):
                    continue
                ring=ndimage.binary_dilation(component,iterations=12)&~ndimage.binary_dilation(component,iterations=4)&remaining
                if ring.sum()<50:
                    continue
                contrast=float(np.median(gray[ring])-np.median(gray[component]))
                if contrast<50.:
                    continue
                evidence=dict(box=[x,y,bw,bh],source_component_pixels=area,
                              filled_pixels=int(component.sum()),outer_neighbourhood_pixels=0,
                              source_box_occupancy=float(occupancy),ring_contrast_gray=contrast,
                              detection='mid_contrast_dark_hardware')
                glass|=component
                accepted.append(evidence)
                mid_contrast_accepted.append(evidence)
    # Bright glare inside a dark lens disk can exceed the fixed gray threshold
    # and leak outer glass into camera_surround. When camera_metal measures a
    # verified glass-to-metal inner edge overlapping an accepted glass disk,
    # exclude the complete measured glass disk interior (leaving the metal rim).
    lens_inner_completed=[]
    if glass.any() and min(h,w)>=300:
        from . import camera_metal
        try:
            plan=camera_metal.measure(a,'triple')
        except ValueError:
            plan=None
        if plan is not None:
            yy,xx=np.ogrid[:h,:w]
            angles=np.arange(360)
            for idx,lens in enumerate(plan.get('lenses',[])):
                if sum(lens.get('supported',[]))<210:
                    continue
                cx,cy,r=lens['centre']
                inner_arr=np.asarray(lens['inner'],float)
                ang=np.rad2deg(np.arctan2(yy-cy,xx-cx))%360
                rad=np.hypot(xx-cx,yy-cy)
                inner_r=np.interp(ang,angles,inner_arr,period=360)
                disk=(rad<=inner_r)&interior&remaining
                if not disk.any():
                    continue
                overlap=float(np.count_nonzero(disk&glass)/disk.sum())
                if overlap>=.40:
                    added=int(np.count_nonzero(disk&~glass))
                    if added>0:
                        glass|=disk
                        lens_inner_completed.append(dict(lens_index=idx,added_pixels=added,
                            overlap_fraction=overlap,centre=[float(cx),float(cy),float(r)]))
    return glass,dict(method='source_interior_camera_components_v3',
                      accepted=accepted,rejected_outer_fragments=outer_fragments,
                      rejected_shadow_arcs=shadow_arcs,
                      dark_metal_recovered=dark_metal_recovered,
                      mid_contrast_accepted=mid_contrast_accepted,
                      lens_inner_completed=lens_inner_completed)


def _independent_rear_material_reference(image,side,edge,source):
    """Classify rear plastic from this rear image; certify no side geometry.

    Use the existing stricter no-width-prior, three-window consensus. A side's
    unresolved terminal pixels are not evidence against a visible rear strip.
    """
    from .auto_structure import _rear_reference
    rows,_,columns,proof=_rear_reference(image,side,edge,None,3,per_band=True)
    return rows,columns,dict(proof,
        material_reference_basis='current_rear_three_window_consensus',
        rear_source_sha256=digest(source),side_width_prior_used=False,
        structural_alignment_certified=False)


def propose_job(source,face,folder,companions=None,landmarks=None,protection_policy='sticker_only'):
    """Create fresh material masks/reference boxes for one geometry candidate."""
    from .auto_structure import antenna_rows,per_column_boundaries,hardware_ranges
    image=Image.open(source).convert('RGBA')
    a=np.array(image)
    h,w=a.shape[:2]
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    if protection_policy not in ('sticker_only','none'):raise ValueError('Unknown automatic protection policy')
    visible=a[...,3]>0
    label_fit=np.zeros((h,w),bool)
    label_fit_proof=None
    label_hint=None
    if protection_policy=='none' and face=='bottom':
        # User decision 2026-11-05: the bottom paper tail is lit together with
        # the frame metal. No paper/metal boundary is searched, so low-contrast
        # silver frames are no longer rejected for an unresolved paper end.
        paper=np.zeros((h,w),bool)
        paper_proof=dict(method='bottom_paper_lit_with_frame_metal',protected_pixels=0)
        # A rough location only keeps bright paper out of the metal reference
        # samples; it is never an edit boundary and needs no closed contour.
        try:hint,_=paper_mask(image,face,resolve_end=False)
        except ValueError:hint=np.zeros((h,w),bool)
        bottom_paper_hint=hint&visible
        bottom_fit_exclusion=ndimage.binary_dilation(hint,iterations=4) if hint.any() else hint
        paper_proof['fit_exclusion_hint_pixels']=int(hint.sum())
    elif protection_policy == 'none':
        label_fit, label_fit_proof = paper_mask(image, face, resolve_end=False)
        paper = np.zeros((h, w), bool)
        paper_proof = dict(method='no_pixel_protection_zones', protected_pixels=0)
    else:paper,paper_proof=paper_mask(image,face)
    if protection_policy!='none' and face in ('back','bottom') and not paper.any():
        raise ValueError('This QC studio profile requires a resolved printed paper label on back/bottom')
    paper &= visible
    paper_path=save_mask(folder/'paper.png',paper)
    remaining=visible&~paper
    materials=[]
    proof={'paper':paper_proof}
    fit_masks={}
    if face=='front':
        remaining,rim=front_metal(image)
        remaining &= ~paper
        proof['front_rim']=rim
    if face in ('left','right'):
        if landmarks is not None:
            cfg=landmarks[face]
            if cfg['source_sha256']!=digest(source):raise ValueError('Material landmarks belong to another source')
            lines=np.asarray(cfg['source_lines'])[cfg['antenna_indices']]
            rows=np.median(lines[:,int(w*.4):int(w*.6)],axis=1)
            # Revalidate with independently detected source seeds. Feeding the
            # already-smoothed curves back as new seeds can select a neighboring
            # peak and falsely reject this detector's own frozen proposal.
            detection=image
            if cfg.get('antenna_source_evidence'):
                from .source_antenna_evidence import load
                detection=load(cfg['antenna_source_evidence'],source,face)
            from .auto_structure import frozen_source_rows
            source_rows=frozen_source_rows(detection,[int(w*.4),int(w*.6)],cfg)
            supported,boundary_proof=per_column_boundaries(detection,source_rows,return_proof=True)
            if np.max(np.abs(lines-supported))>2.5:
                raise ValueError('Frozen antenna boundaries disagree with paired source material edges; regenerate geometry landmarks')
            antenna_proof=dict(cfg['source_detection'],shared_geometry_landmarks=True,boundary_detection=boundary_proof)
        else:
            rows,signs,antenna_proof=antenna_rows(image,[int(w*.4),int(w*.6)],require_full_span=True)
            lines,boundary_proof=per_column_boundaries(image,rows,return_proof=True)
            antenna_proof=dict(antenna_proof,boundary_detection=boundary_proof)
        yy=np.arange(h)[:,None]
        for i in range(2):
            region=(yy>=lines[2*i])&(yy<lines[2*i+1])&remaining
            materials.append(('antenna_'+str(i),region,[max(6,(rows[2*i+1]-rows[2*i])*.30),max(8,w*.20)]))
            remaining &= ~region
        buttons,boxes=hardware_ranges(image,optional=True)
        proof.update(antenna=antenna_proof,hardware_boxes=boxes)
        # Structural locking boxes intentionally include weak edge fragments;
        # they must never be used as material labels or independent color islands.
        from .side_material import lighting_hardware
        components,notice=lighting_hardware(image,face)
        if notice:
            proof['button_lighting_notice']=notice
        hw=np.zeros((h,w),bool)
        proof['hardware_materials']=[]
        for index,(region,component_proof) in enumerate(components):
            if np.any(region&~remaining):
                notice='按键候选跨入天线或贴纸，沿用实拍位置及边框光照'
                proof['button_lighting_notice']=notice
                continue
            name=f'hardware_{index}'
            hw |= region
            materials.append((name,region,[max(6,h*.012),max(2,w*.08)]))
            # Fit each component from its own interior; a groove or a separate
            # dark control cannot determine another button's illumination.
            depth=ndimage.distance_transform_edt(region)
            fit_masks[name]=region&(depth>max(3.,w*.045))
            proof['hardware_materials'].append(dict(name=name,**component_proof))
        remaining &= ~hw
        fit_masks['main_surface']=remaining&~ndimage.binary_dilation(hw,iterations=max(2,int(w*.025)))
        if notice and len(proof['hardware_materials']) != (4 if face=='left' else 2):
            # Without a complete component set, omit the central key spine
            # from fitting. Keep two nearby metal rails for local light support.
            xx=np.arange(w)[None,:]
            fit_masks['main_surface'] &= abs(xx-(w-1)/2)>min(w*.07,8)

    if face=='back':
        # Camera glass/flash components are distinct from aluminum and do not
        # enter metal fitting. Shape + position are required, not darkness alone.
        glass,glass_proof=rear_camera_glass(a,remaining)
        remaining &= ~glass
        proof['camera_glass_pixels']=int(glass.sum())
        proof['camera_glass_source_separation']=glass_proof
        body_contour,body_proof=rear_body_contour(image)
        body_path=save_mask(folder/'body-contour.png',body_contour)
        proof['rear_body_contour']=body_proof
        distance=ndimage.distance_transform_edt(np.pad(a[...,3]>=128,1))[1:-1,1:-1]
        rim=remaining&(distance<=max(8,w*.035))
        # Rear plastic antenna bars must never enter the aluminum illumination
        # field. Reuse complete frozen source evidence when available; otherwise
        # classify from this rear image's existing three-window consensus.
        # This material-only path does not certify a side antenna or alignment.
        complete_landmarks=landmarks is not None and all(side in landmarks for side in ('left','right'))
        if complete_landmarks and companions is None:
            raise ValueError('Current same-SKU geometry companions required for rear material classification')
        middle=a[int(h*.25):int(h*.75),:,3]>=128
        left=int(np.median(np.argmax(middle,axis=1)))
        right=int(np.median(w-1-np.argmax(middle[:,::-1],axis=1)))
        rear_proof={}
        yy=np.arange(h)[:,None]
        xx=np.arange(w)[None,:]
        for side in ('left','right'):
            if complete_landmarks:
                side_image=Image.open(companions[side]).convert('RGBA')
                sw=side_image.width
                side_cfg=landmarks[side]
                if side_cfg['source_sha256']!=digest(companions[side]):raise ValueError('Rear companion landmarks belong to another side source')
                detection=side_image
                if side_cfg.get('antenna_source_evidence'):
                    from .source_antenna_evidence import load
                    detection=load(side_cfg['antenna_source_evidence'],companions[side],side)
                from .auto_structure import frozen_source_rows
                source_rows=frozen_source_rows(detection,[int(sw*.4),int(sw*.6)],side_cfg)
                supported,_=per_column_boundaries(detection,source_rows,return_proof=True)
                frozen=np.asarray(side_cfg['source_lines'])[side_cfg['antenna_indices']]
                if np.max(np.abs(frozen-supported))>2.5:
                    raise ValueError('Rear companion frozen boundaries disagree with source evidence')
                ref=side_cfg['back']
                if ref['sha256']!=digest(source):raise ValueError('Rear material landmarks belong to another source')
                br,xr,brproof=ref['antenna_rows'],ref['x_range'],dict(ref['source_detection'],shared_geometry_landmarks=True)
            else:
                br,xr,brproof=_independent_rear_material_reference(
                    image,side,right if side=='left' else left,source)
            side_columns=(xx>w/2) if side=='left' else (xx<w/2)
            for i in range(2):
                region=rim&side_columns&(yy>=br[2*i])&(yy<br[2*i+1])
                if np.count_nonzero(region&(a[...,3]>=240))<20:raise ValueError('Rear plastic strip has insufficient independent material samples')
                materials.append((f'rear_antenna_{side}_{i}',region,[max(6,(br[2*i+1]-br[2*i])*.5),max(8,w*.006)]))
                remaining &= ~region
                rim &= ~region
            rear_proof[side]=dict(antenna_rows=br,signal_columns=xr,measurement=brproof,
                rear_source_sha256=digest(source),shared_geometry_landmarks=complete_landmarks)
            if complete_landmarks:
                rear_proof[side]['side_geometry_sha256']=digest(companions[side])
        proof['rear_plastic_materials']=rear_proof
        try:
            panel,panel_proof=rear_panel(image)
        except ValueError as error:
            if str(error)=='Rear panel corner lacks source seam support':
                # Body contour and plastic antenna bands have already been
                # measured on this crop. The unconfirmed panel corner must not
                # block mild lighting of the independently identified rim.
                verified_rim = rim & body_contour & ~label_fit
                if np.count_nonzero(verified_rim & (a[...,3]>=240))>=100:
                    save_mask(folder/'rear_perimeter-provisional.png',verified_rim)
            raise
        # Any thin aluminum gap below the inset rear glass panel belongs to the
        # bottom rear_perimeter frame, not to the upper camera_surround plateau.
        bottom_gap=remaining&~rim&~panel&(yy>panel_proof['bounds'][3])
        if bottom_gap.any():
            rim=rim|bottom_gap
        if rim.sum()>=30:
            materials.append(('rear_perimeter',rim,[max(6,h*.012),max(2,w*.004)]))
            remaining &= ~rim
        proof['rear_panel']=panel_proof
        from .rear_lighting_features import dark_rear_mark
        mark,mark_proof=dark_rear_mark(a,panel&~label_fit)
        proof['rear_mark_fit_exclusion']=mark_proof
        if mark.any():
            fit_masks['main_surface']=panel&remaining&~mark
            mark_path=save_mask(folder/'rear-mark-fit-exclusion.png',mark)
        camera=remaining&~panel
        if camera.sum()>=30:
            materials.append(('camera_surround',camera,[max(6,h*.015),max(6,w*.02)]))
            remaining &= ~camera
    if remaining.sum()>=30 and face=='bottom' and protection_policy=='none':
        fit=remaining&~bottom_fit_exclusion
        if np.count_nonzero(fit&(a[...,3]>=240))>=20:fit_masks['main_surface']=fit
    if remaining.sum()>=30:
        materials.append(('main_surface',remaining,[max(3,h*.018),max(3,w*.12)] if face in ('left','right','top','bottom') else [max(8,h*.015),max(8,w*.025)]))
    label_components=[]
    if protection_policy=='none' and label_fit.any():
        from .lighting import engine
        render=engine('aluminum')
        revised=[]
        for name,region,sigma in materials:
            source_fit=fit_masks.get(name,region)&~label_fit&(a[...,3]>=240)
            label_part=region&label_fit
            # Previously protected paper can be a thin continuation of a
            # Gaussian material field with no local metal fit. Give only such
            # source-label parts their own source-sampled illumination domain;
            # do not lower support or insert a median/nearest-pixel field.
            unsupported=region&(render.gaussian(source_fit.astype(float),sigma)<.008)
            if (name!='rear_perimeter' and np.any(unsupported&label_part)
                    and np.count_nonzero(label_part&(a[...,3]>=240))>=20):
                key='label_component_'+str(len(label_components))
                revised.append((name,region&~label_part,sigma))
                label_components.append((key,label_part,sigma))
                fit_masks[key]=label_part
                if name in fit_masks:fit_masks[name]&=~label_part
            else:revised.append((name,region,sigma))
        materials=[item for item in revised if item[1].any()]+label_components
    domains=[]
    allowed=np.zeros((h,w),bool)
    for name,region,sigma in materials:
        if np.count_nonzero(region&(a[...,3]>=240))<20:raise ValueError('Material region has no reliable fit samples: '+name)
        reference_region=fit_masks.get(name,region)
        if protection_policy=='none' and not name.startswith('label_component_'):
            reference_region=reference_region&~label_fit
            fit_masks[name]=reference_region
        ref=reference_box(a,reference_region)
        mp=save_mask(folder/(name+'.png'),region)
        allowed|=region
        domains.append(dict(name=name,mask=mp,reference_boxes=[ref],sigma=sigma,
            strength=[.72,0,0],feather=0,correction_smooth=1.5))
        if name in fit_masks:
            domains[-1]['fit_mask']=save_mask(folder/(name+'-fit.png'),fit_masks[name])
        if face in ('left','right') and name=='main_surface':
            # The downward-facing long rail has a much narrower illumination
            # scale than the full strip. A broad normal fit leaves a dark rail
            # beside a bright halo. Fit along the rail over a longer span and
            # across it over >=6 pixels; only the additive L field is changed.
            # The normal floor retains independently tested fine scratches,
            # while the larger lift budget can recover deep source shadows.
            domains[-1].update(sigma=[max(36,h*.03),max(6,w*.05)],
                strength=[.9,0,0],max_lab_shift=[60,0,0],
                gamut_continuity_follow_field=True,
                gamut_continuity_follow_source_edges=True,
                gamut_continuity_source_edge_guard=max(12,w*.1))
        if face in ('left','right') and name.startswith('antenna_'):
            # The same narrow cast shadow crosses the plastic strip. Fit its
            # own material/reference at the rail's normal scale too; leaving
            # a broad fit here can reverse a valid source endpoint contrast
            # once adjacent aluminum is correctly illuminated.
            domains[-1].update(sigma=[sigma[0],max(6,w*.05)],
                               max_lab_shift=[60,0,0])
        if face in ('left','right','top','bottom') and (name=='main_surface' or name.startswith('hardware_')):
            # Final gamut clipping can flatten bright texture on every frame
            # face. Propagate actual gamut caps through the correction field,
            # never smooth source RGB or let paper seed the metal correction.
            from .runtime_config import get_active_config
            lcfg = get_active_config()['lighting']
            domains[-1].update(
                gamut_continuity_step_L=(.2 if face in ('top','bottom') else .6),
                gamut_continuity_opaque_seeds=True,
            )
            if name == 'main_surface':
                # Only exclude isolated bright metal scuffs/chips on main_surface;
                # hardware_* (e.g. sapphire Camera Control button) has genuine glass
                # specular highlights whose continuity must stay smooth under strict
                # 1.25 L/px hardware_*_length checks.
                domains[-1].update(
                    gamut_continuity_exclude_bright_chips=bool(lcfg['bright_chip_halo_guard_enabled']),
                    gamut_continuity_bright_chip_contrast_L=float(lcfg['bright_chip_contrast_L']),
                )
            if face in ('top', 'bottom') and name == 'main_surface':
                # Top/bottom rails use a gentle 0.2 L/px propagation step where
                # a single 2-4 px white scuff/ding can otherwise stamp a 40 px
                # dark diamond halo. Left/right already use follow_source_edges
                # and require exact per-pixel antenna-bevel highlight continuity.
                domains[-1].update(
                    gamut_continuity_seed_quantile=float(lcfg['gamut_seed_quantile']),
                    gamut_continuity_seed_window=int(lcfg['gamut_seed_window']),
                )
            if (face == 'bottom' and protection_policy == 'none' and name == 'main_surface'
                    and bool(lcfg['bright_chip_halo_guard_enabled']) and bottom_paper_hint.any()):
                # Under protection_policy='none', the white bottom paper tail is
                # lit in the same domain. When the sticker is sharply brighter
                # than the surrounding metal (dark-anodized bodies), isolate
                # gamut-cap propagation across the paper/metal interface so white
                # paper keeps printed text crisp inside the sticker without
                # bleeding a 0.2 L/px dark shadow into adjacent metal; skip on
                # bright silver/orange frames where low-contrast hint edges do
                # not form a sharp paper/metal contrast boundary.
                from .lighting import engine as _lighting_engine
                _src_L = _lighting_engine('aluminum').rgb_to_lab(a[..., :3])[..., 0]
                _opaque_hint = bottom_paper_hint & (a[..., 3] >= 240)
                _metal_ring = (ndimage.binary_dilation(bottom_paper_hint, iterations=8)
                               & ~ndimage.binary_dilation(bottom_paper_hint, iterations=2)
                               & (a[..., 3] >= 240))
                if (_opaque_hint.any() and _metal_ring.any()
                        and float(np.median(_src_L[_opaque_hint]) - np.median(_src_L[_metal_ring]))
                        >= float(lcfg['bright_chip_contrast_L'])):
                    domains[-1]['gamut_continuity_barrier_mask'] = save_mask(
                        folder / 'bottom-gamut-barrier.png', bottom_paper_hint)
        if face=='back' and name in ('camera_surround','main_surface'):
            # Saturated source highlights can make the final per-pixel gamut
            # limiter discontinuous well away from a material-domain seam.
            # Use an edge-preserving local quantile so 1-6 px metallic grain
            # glints never stamp dark pox-mark craters into shadowed metal.
            from .runtime_config import get_active_config
            lcfg = get_active_config()['lighting']
            domains[-1].update(
                gamut_continuity_step_L=REAR_GAMUT_CONTINUITY_STEP_L,
                gamut_continuity_seed_quantile=float(lcfg['gamut_seed_quantile']),
                gamut_continuity_seed_window=int(lcfg['gamut_seed_window']),
                gamut_continuity_exclude_bright_chips=bool(lcfg['bright_chip_halo_guard_enabled']),
                gamut_continuity_bright_chip_contrast_L=float(lcfg['bright_chip_contrast_L']),
            )
        if face=='back' and name=='main_surface' and mark.any():
            domains[-1].update(field='feature_excluded_gaussian',feature_mask=mark_path)
        if name=='rear_perimeter' or (face=='front' and name=='main_surface'):
            domains[-1].update(field='contour',sigma=[max(18,h*.012),max(5,w*.006)])
        if name=='rear_perimeter':domains[-1].update(reference_profile='contour_depth_lift',strength=[.92,0,0],max_lab_shift=[48,0,0],contour_alpha_mask=body_path,source_body_contour=body_proof,
            correction_smoothing='source_fit_coverage')
        if face=='front':
            reliable=region&(a[...,3]>=240)
            distances=ndimage.distance_transform_edt(~reliable)[region&(a[...,3]>=128)]
            shoulder=float(distances.max())
            shoulder_limit=max(8,w*.045)
            # 2026-11-09: a stand contact can thin the rim to a few soft pixels
            # far from opaque metal. Tolerate the same isolated count used for
            # unsupported contour pixels; a real missing rim stays rejected.
            stray=int((distances>shoulder_limit).sum())
            if stray>32:raise ValueError('Front rim lacks nearby opaque material support')
            if stray:
                proof['front_shoulder_stray_pixels']=stray
                shoulder=float(distances[distances<=shoulder_limit].max())
            domains[-1].update(reference_profile='contour_depth',contour_source_inset_limit=max(8.,w*.045),
                sigma=[max(18,h*.012),2.])
            proof['front_opaque_shoulder_px']=shoulder
    if not domains:raise ValueError('No reliable material domains')
    required_pixels=allowed.copy()
    if face=='back':
        # Independent source silhouette coverage must not inherit holes from
        # the material classifier being checked. Both metal and plastic at the
        # outer rim are editable; only actual paper is protected.
        required_pixels |= visible&~paper&(distance<=max(8,w*.035))
    required=save_mask(folder/'required-editable.png',required_pixels)
    view=dict(name=face,source=str(Path(source).resolve()),source_sha256=digest(source),
        protection_policy=protection_policy,sticker_mask=paper_path,protected_mask=paper_path,
        required_editable_mask=required,reference_boxes=domains[0]['reference_boxes'],domains=domains)
    if protection_policy=='none':
        label_path=save_mask(folder/'source-label-fit-exclusion.png',label_fit)
        view['source_label_fit_exclusion_mask']=label_path
        proof['protection_policy']='none'
        proof['protected_zone_pixels']=0
        proof['source_label_fit_exclusion']=dict(path=label_path,pixels=int(label_fit.sum()),source_analysis=label_fit_proof,
            editable_label_pixels=int((label_fit&allowed).sum()),hard_pixel_protection=False)
        if label_hint is not None:
            view['source_label_location_hint_mask']=save_mask(folder/'source-label-location-hint.png',label_hint)
            view['source_label_material_evidence']=label_fit_proof
            proof['released_label_hint_metal_pixels']=int((label_hint&~label_fit).sum())
    if face=='back':
        from .runtime_config import get_active_config
        lcfg = get_active_config()['lighting']
        view['correction_blends']=[dict(
            domains=['rear_perimeter','camera_surround','main_surface'],
            boundary_domain='rear_perimeter',
            sigma=max(3.,w*.008),
            bright_chip_halo_guard_enabled=bool(lcfg['bright_chip_halo_guard_enabled']),
            bright_chip_contrast_L=float(lcfg['bright_chip_contrast_L']),
        )]
    if face in ('left','right'):
        # Source photo edges contain mixed-material sensor pixels. Blend only
        # their additive fields, keeping both materials' independent targets
        # and every original RGB detail; do not blur the resulting photograph.
        view['correction_blends']=[dict(domains=[name,'main_surface'],
            boundary_domain=name,sigma=1.25,kind='source_material_transition')
            for name in ('antenna_0','antenna_1')]
        view['antenna_boundary_bands']=[0,1]
    if label_components:
        masks={d['name']:np.array(Image.open(d['mask']).convert('L'))>0 for d in domains}
        for key,region,_ in label_components:
            for other,other_mask in masks.items():
                if other==key or other.startswith('label_component_'):continue
                if np.any(ndimage.binary_dilation(region)&other_mask):
                    view.setdefault('correction_blends',[]).append(dict(domains=[key,other],boundary_domain=key,sigma=1.25,kind='source_material_transition'))
        proof['independent_label_illumination_components']=[dict(name=name,pixels=int(region.sum()),source_fit_support_threshold=.008,hard_pixel_protection=False) for name,region,_ in label_components]
    if face=='back':
        perimeter=next(d for d in domains if d['name']=='rear_perimeter')
        contour=perimeter.get('source_body_contour',{})
        region=np.zeros((h,w),bool)
        metal=np.array(Image.open(perimeter['mask']).convert('L'))>0
        for side,entry in contour.get('sides',{}).items():
            for lo,hi in entry.get('protrusion_rows',[]):
                witness=metal&(a[...,3]>=240)
                padding=max(20,int(h*.015))
                witness[:max(0,lo-padding)]=False
                witness[min(h,hi+padding):]=False
                if side=='left':witness[:,w//2:]=False
                else:witness[:,:w//2]=False
                region|=witness
        if region.any():
            view['quantization_continuity']=[dict(mask=save_mask(folder/'source-button-quantization.png',region),max_added_step_L=1.25,
                basis='Current source protrusions and opaque rear metal; adjacent RGB code values only; fitted field unchanged')]
    job=dict(color_mode='source_lightness',defaults=dict(max_lab_shift=[35,0,0],feather=0),views=[view])
    proof.update(materials=[dict(name=d['name'],reference_boxes=d['reference_boxes'],mask=d['mask']) for d in domains],source_sha256=digest(source),source=str(source))
    return job,proof,allowed,paper


def lighting_scope(source,face,job,folder):
    """Freeze source-relative perimeter/local effect witnesses before correction."""
    from .lighting_review import ZONES,lightness,validate_spec
    image=Image.open(source).convert('RGBA')
    a=np.array(image)
    h,w=a.shape[:2]
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    view=job['views'][0]
    domains={d['name']:d for d in view['domains']}
    spec=dict(source_sha256=digest(source),action='aluminum',reason='Fresh source-derived aluminum QC studio profile',
        mode='perimeter' if face in ('front','back') else 'regional',protection_policy=view.get('protection_policy','sticker_only'),sticker_mask=view['sticker_mask'],local_checks={})
    label_fit=(np.array(Image.open(view['source_label_fit_exclusion_mask']).convert('L'))>0 if view.get('source_label_fit_exclusion_mask') else np.zeros((h,w),bool))
    def domain_mask(name):
        result=np.array(Image.open(domains[name]['mask']).convert('L'))>0
        return result&~label_fit if view.get('protection_policy')=='none' else result
    def target(name):
        # A conservative rendering proposal cannot weaken its independently
        # source-bound acceptance target (for example the V2 rear perimeter).
        boxes=domains[name].get('acceptance_reference_boxes',domains[name]['reference_boxes'])
        values=[]
        for x0,y0,x1,y1 in boxes:values.append(float(np.median(lightness(a[y0:y1,x0:x1,:3]))))
        return float(np.median(values))
    normal_target=None
    profile_name='main_surface' if face=='front' else 'rear_perimeter'
    if face in ('front','back') and domains[profile_name].get('reference_profile')=='contour_depth':
        from .lighting import engine
        module=engine('aluminum')
        metal=domain_mask(profile_name)
        normal_target,profile_info=module.contour_depth_reference(module.rgb_to_lab(a[...,:3]),metal&(a[...,3]>=240),a[...,3])
        spec['source_normal_reference_profile']=profile_info
    def point_witness(material,x,y,name,minimum):
        candidates=material&(a[...,3]>=240)
        # Choose a complete local population, not the single nearest opaque
        # speck at an antialiased corner. The source-only search preserves the
        # existing sample gate and cannot inspect corrected pixel values.
        populations=ndimage.uniform_filter(candidates.astype(float),size=11,mode='constant')*121
        yy,xx=np.nonzero(candidates&(populations>=20-1e-6))
        if not len(xx):raise ValueError('Effect witness has no opaque source material')
        idx=int(np.argmin((xx-x)**2+(yy-y)**2))
        cx,cy=int(xx[idx]),int(yy[idx])
        rr=np.zeros((h,w),bool)
        rr[max(0,cy-5):min(h,cy+6),max(0,cx-5):min(w,cx+6)]=True
        rr &= candidates
        if rr.sum()<20:raise ValueError('Too few independent source effect pixels')
        if normal_target is not None:minimum=float(np.median(normal_target[rr]))
        source_values=lightness(a[...,:3])[rr]
        source_L=float(np.median(source_values))
        if face=='back' and domains['rear_perimeter'].get('reference_profile')=='contour_depth_lift':
            # Freeze an actual shadow-reduction requirement, not just a wide
            # corruption guard that accepts the original dark border.
            source_dark=float(np.percentile(source_values,10))
            path=save_mask(folder/(name+'.png'),rr)
            spec['local_checks']['rear_shadow_'+name]=dict(mask=path,percentile=10,
                min_L=source_dark+.50*max(0.,minimum-source_dark),max_L=min(100.,max(minimum,source_L)+20.),
                source_before_L=source_dark,source_reference_L=minimum,
                bounds_basis='Recover at least half the source shadow deficit to same-face metal reference')
            return dict(mask=path,min_L=max(.01,source_L+.55*max(0.,minimum-source_L)),
                max_L=min(100.,max(minimum,source_L)+20.),source_before_L=source_L,source_reference_L=minimum,
                bounds_basis='Recover at least 55% of source median shadow deficit; preserve source detail')
        # A source-relative damage guard cannot label real dark wear or a
        # polished facet defective merely for differing from a global target.
        # Both measured source and source-profile reference are frozen before
        # correction; desired appearance still requires visual acceptance.
        return dict(mask=save_mask(folder/(name+'.png'),rr),min_L=max(0.,min(minimum,source_L)*.55),
            max_L=min(100.,max(minimum,source_L)+25.),source_before_L=source_L,source_reference_L=minimum,
            bounds_basis='source-relative corruption guard; does not certify removal of black borders')
    if face in ('front','back'):
        name='rear_perimeter' if face=='back' else 'main_surface'
        metal=domain_mask(name)
        spec.update(required_metal_mask=save_mask(folder/'required-metal.png',metal),
            reference_basis='Current source material patches; L bounds relative to this face, no shared color/SKU threshold',zones={})
        visible=a[...,3]>0
        yy,xx=np.nonzero(visible)
        x0,x1,y0,y1=int(xx.min()),int(xx.max()),int(yy.min()),int(yy.max())
        points={'left':(x0+3,(y0+y1)/2),'right':(x1-3,(y0+y1)/2),
            'top':((x0+x1)/2,y0+3),'bottom':((x0+x1)/2,y1-3),
            'top_left':(x0+6,y0+6),'top_right':(x1-6,y0+6),
            'bottom_left':(x0+6,y1-6),'bottom_right':(x1-6,y1-6)}
        for zone in ZONES:spec['zones'][zone]=point_witness(metal,*points[zone],zone,target(name))
    if face=='back' and domains['rear_perimeter'].get('source_body_contour'):
        metal=domain_mask('rear_perimeter')
        opaque=metal&(a[...,3]>=240)
        for side,entry in domains['rear_perimeter']['source_body_contour']['sides'].items():
            for index,(lo,hi) in enumerate(entry['protrusion_rows']):
                witness=opaque.copy()
                padding=max(20,int(h*.015))
                witness[:max(0,lo-padding)]=False
                witness[min(h,hi+padding):]=False
                if side=='left':witness[:,w//2:]=False
                else:witness[:,:w//2]=False
                key=f'rear_button_{side}_{index}'
                if witness.sum()<20:
                    spec.setdefault('button_effect_notes',[]).append(key)
                    continue
                spec['local_checks'][key]=dict(mask=save_mask(folder/(key+'.png'),witness),
                    min_L=0,max_L=100,percentile=10,max_added_step_L=1.25,step_axis=0,
                    bounds_basis='Continuous added illumination around source-detected protrusion; no button protection')
    if face=='back':
        # Independent witnesses across the old artificial split, excluding
        # actual material boundaries, paper and lens openings. Erosion limits
        # the test samples only; it never freezes processing pixels.
        interior=np.zeros((h,w),bool)
        for name in ('camera_surround','main_surface'):
            interior |= ndimage.binary_erosion(domain_mask(name),iterations=4)
        interior &= a[...,3]>=240
        y=int(h*.30)
        half=max(12,int(h*.008))
        from .runtime_config import get_active_config as _get_active_cfg
        upper_join_max_step = float(_get_active_cfg()['lighting']['rear_upper_join_max_step_L'])
        for name,lo,hi in [('rear_upper_join_left',.06,.22),('rear_upper_join_center',.30,.70),('rear_upper_join_right',.78,.94)]:
            witness=np.zeros((h,w),bool)
            witness[max(0,y-half):min(h,y+half+1),int(w*lo):int(w*hi)]=True
            witness &= interior
            if (witness[1:]&witness[:-1]).sum()<20:
                raise ValueError('Rear junction lacks source continuity samples')
            spec['local_checks'][name]=dict(mask=save_mask(folder/(name+'.png'),witness),
                min_L=0,max_L=100,percentile=10,max_added_step_L=upper_join_max_step,step_axis=0,
                bounds_basis='Added lightness step across same-source-material pixels; real texture subtracted')
    if face == 'back' and view.get('correction_blends'):
        from .lighting import engine
        from .runtime_config import get_active_config
        lcfg = get_active_config()['lighting']
        alum = engine('aluminum')
        metal = domain_mask('rear_perimeter') & (a[..., 3] >= 240)
        peers = (domain_mask('camera_surround') | domain_mask('main_surface')) & (a[..., 3] >= 240)
        # Source-only exclusion of compact exposed-metal white chips/scuffs on dark
        # bodies so physically saturated defects do not block inner-boundary continuity.
        if bool(lcfg['bright_chip_halo_guard_enabled']):
            src_chips = alum.isolated_bright_chips(
                alum.rgb_to_lab(a[..., :3])[..., 0], metal | peers,
                contrast_L=float(lcfg['bright_chip_contrast_L']),
            )
        else:
            src_chips = np.zeros((h, w), bool)
        metal_clean = metal & ~src_chips
        peers_clean = peers & ~src_chips
        edge_clean = metal_clean & ndimage.binary_dilation(peers_clean)
        edge_raw = metal & ndimage.binary_dilation(peers)
        yy, xx = np.indices((h, w))
        nearest = np.argmin(np.stack([xx, w - 1 - xx, yy, h - 1 - yy]), axis=0)
        use_clean = all(int((edge_clean & (nearest == i)).sum()) >= 20 for i in range(4))
        edge = edge_clean if use_clean else edge_raw
        peer_mask = peers_clean if use_clean else peers
        peer_path = save_mask(folder / 'rear-transition-peers.png', peer_mask)
        for side, index in [('left', 0), ('right', 1), ('top', 2), ('bottom', 3)]:
            key = 'rear_inner_boundary_' + side
            spec['local_checks'][key] = dict(
                mask=save_mask(folder / (key + '.png'), edge & (nearest == index)),
                boundary_peer_mask=peer_path, min_L=0, max_L=100, percentile=10, max_boundary_step_L=2.,
                bounds_basis='99th percentile of added L step across source-defined metal-domain interfaces; both axes, peak <= 3 L')
    if face=='bottom' and view.get('source_label_location_hint_mask'):
        # A full-height label locator must not leave a rectangular low-lift
        # material region on the source-confirmed metal beneath actual paper.
        # Freeze witnesses from source masks, before inspecting output RGB.
        hint=np.array(Image.open(view['source_label_location_hint_mask']).convert('L'))>0
        material_evidence=view.get('source_label_material_evidence',{})
        spec['source_paper_material_boundary']=material_evidence
        if material_evidence.get('material_boundary_resolution') in ('original_source_closure','source_aligned_metal_window','source_contour_frame_domain'):
            from .resolved_bottom_material import validate
            from .normal_review_state import CONTEXT_POLICY
            spec['normal_material_binding']=validate(view,material_evidence)
            spec['normal_coverage_policy']=CONTEXT_POLICY
            spec['source_material_view']=dict(view)
            # Retain the existing independent source-closed validator contract.
            spec['source_contour_material_view']=dict(view)
        metal=domain_mask('main_surface')&(a[...,3]>=240)
        # sigma=.8 source-edge detection has four-pixel support. Exclude only
        # that actual paper sensor transition, not the old guessed strip edge.
        pure_distance=ndimage.distance_transform_edt(~label_fit)
        witness=ndimage.binary_dilation(hint,iterations=12)&metal&(pure_distance>4)
        path=save_mask(folder/'bottom-paper-surround-metal.png',witness)
        spec['local_checks']['bottom_paper_metal_horizontal']=dict(mask=path,
            min_L=0,max_L=100,percentile=10,step_axis=1,max_added_step_L=1.25,
            bounds_basis='Tangential added L continuity across source-confirmed metal beside and below paper; source texture subtracted, actual sensor transition excluded',
            source_material_boundary_resolution=material_evidence.get('material_boundary_resolution'))
        # The cap's normal direction contains the real bright bevel/dark rail.
        # Compare its added gradient with source-selected metal on the SAME
        # rows, not with a flat-field requirement that rejects real lighting.
        # Compact source contours conservatively remove apertures, screws and
        # ports from peer evidence only; they are not pixel protection masks.
        gray=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2GRAY)
        # Source texture is not hardware. Estimate contours on a one-pixel
        # source analysis blur and require a compact aperture-scale shape;
        # the source/candidate image itself is never smoothed.
        edges=cv2.Canny(cv2.GaussianBlur(gray,(0,0),1.),30,60)
        edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        features=np.zeros((h,w),np.uint8)
        for contour in contours:
            x,y,cw,ch=cv2.boundingRect(contour)
            area=cv2.contourArea(contour)
            if (max(3,h*.07)<=cw<w*.22 and max(3,h*.07)<=ch<h*.65
                    and .45<cw/ch<6 and area>=max(12,cw*ch*.45)):
                cv2.drawContours(features,[contour],-1,1,cv2.FILLED)
        feature_mask=ndimage.binary_dilation(features>0,iterations=3)
        nearby=ndimage.binary_dilation(hint,iterations=60)&~ndimage.binary_dilation(hint,iterations=16)
        candidates=nearby&metal&~feature_mask
        # Normal peers concern the newly released paper-tail metal. The
        # upper cap bevel beside the printed paper is a different location,
        # already covered by the tangential surround check above.
        normal_witness=witness&hint
        normal_path=save_mask(folder/'bottom-paper-tail-normal-metal.png',normal_witness)
        peers=np.zeros((h,w),bool)
        source_rows=[]
        for y in range(h):
            # A source-only RGB envelope supplements the material/contour
            # evidence. It cannot choose peers based on corrected pixels.
            values=a[y,normal_witness[y],:3].astype(float)
            if len(values)<10:continue
            center=np.median(values,axis=0)
            radius=max(1.,float(np.percentile(np.linalg.norm(values-center,axis=1),99)))
            # Continuity is a property of the source metal region, not of
            # quantized RGB noise. Apply the source colour envelope *within*
            # continuous metal runs; do not fragment a valid metal run when
            # a grain pixel falls just outside that envelope. The local check
            # still demands at least ten matched, same-column normal pairs.
            matches=np.linalg.norm(a[y,:,:3].astype(float)-center,axis=1)<=radius
            labels,count=ndimage.label(candidates[y])
            for index in range(1,count+1):
                run=labels==index
                if run.sum()>=10:peers[y]|=run&matches
            source_rows.append(dict(row=y,source_rgb_radius=radius,peer_pixels=int(peers[y].sum())))
        peer_path=save_mask(folder/'bottom-paper-normal-metal-peers.png',peers)
        feature_path=save_mask(folder/'bottom-paper-peer-source-features.png',feature_mask)
        spec['local_checks']['bottom_paper_metal_normal']=dict(mask=normal_path,
            normal_peer_mask=peer_path,min_L=0,max_L=100,percentile=10,max_normal_peer_step_L=1.25,
            bounds_basis='Normal added L gradient relative to same-row source-matched metal; compact source hardware contours excluded, no output-derived peers',
            source_peer_rows=source_rows,
            source_sampling=dict(method='existing_bottom_paper_normal_v1',axis=0,
                alpha_minimum=240,legacy_distance_to_paper_px=4,
                physical_sensor_transition_width_verified=False,
                legacy_hint_ring_iterations=[16,60],source_minimum_run=10,
                feature_exclusion_mask=feature_path,
                feature_exclusion_is_material_certification=False,
                hint_mask=view['source_label_location_hint_mask'],
                mask_pixels=int(normal_witness.sum()),peer_pixels=int(peers.sum()),
                ring_metal_pixels=int((nearby&metal).sum()),
                ring_pixels_excluded_by_features=int((nearby&metal&feature_mask).sum()),
                original_normal_masks_unchanged=True))
    if face in ('left','right'):
        from .local_effect_review import POLICY as PIXEL_REVIEW_POLICY
        spec['local_review_policy']=PIXEL_REVIEW_POLICY
        # True material transitions may change the added field rapidly. Check
        # every pixel in the adjoining pure metal, excluding exactly the
        # declared source transition support rather than a guessed wider box.
        metal=domain_mask('main_surface')
        from .runtime_config import get_active_config
        _lcfg_scope = get_active_config()['lighting']
        _side_chips = np.zeros((h, w), dtype=bool)
        if bool(_lcfg_scope['bright_chip_halo_guard_enabled']):
            from .lighting import engine as _lighting_engine
            _eng_scope = _lighting_engine('aluminum')
            _side_chips = _eng_scope.isolated_bright_chips(
                _eng_scope.rgb_to_lab(a[..., :3])[..., 0],
                metal & (a[..., 3] >= 240),
                contrast_L=float(_lcfg_scope['bright_chip_contrast_L']),
            )
            if _side_chips.any():
                _side_chips = ndimage.binary_dilation(_side_chips, iterations=1)
        for band in view.get('antenna_boundary_bands',[]):
            name=f'antenna_{band}'
            material=domain_mask(name)
            config=next(c for c in view['correction_blends'] if c['boundary_domain']==name)
            seam=(material&ndimage.binary_dilation(metal))|(metal&ndimage.binary_dilation(material))
            transition=ndimage.distance_transform_edt(~seam)<3*config['sigma']
            transition_path=save_mask(folder/(name+'-source-transition.png'),transition&(material|metal))
            yy=np.arange(h)[:,None]
            band_y=np.nonzero(material)[0]
            for edge,columns in [('left',np.arange(w)<w*.22),('right',np.arange(w)>=w*.78)]:
                witness=metal&(a[...,3]>=240)&~transition&columns[None,:]
                witness &= (yy>=int(band_y.min())-18)&(yy<=int(band_y.max())+18)
                if _side_chips.any() and int((witness & ~_side_chips).sum()) >= 20:
                    witness = witness & ~_side_chips
                key=name+'_'+edge+'_metal'
                spec['local_checks'][key]=dict(mask=save_mask(folder/(key+'.png'),witness),
                    min_L=0,max_L=100,max_added_step_L=1.25,max_pixel_added_step_L=1.25,
                    step_axis=0,percentile=10,source_transition_mask=transition_path,
                    bounds_basis='Paired source antenna endpoint pure metal; actual mixed-material field support excluded, every remaining pair checked')
        for name in ('antenna_0','antenna_1'):
            material=domain_mask(name)
            yy,xx=np.nonzero(material&(a[...,3]>=240))
            middle=float(np.median(yy))
            for end,x in [('left',w*.12),('right',w*.88)]:
                key=name+'_'+end
                spec['local_checks'][key]=point_witness(material,x,middle,key,target(name))
        # Full components, including both caps and rails, must be checked in
        # both directions. A clean surrounding strip cannot certify a button.
        for name in domains:
            if not name.startswith('hardware_'):continue
            material=domain_mask(name)&(a[...,3]>=240)
            path=save_mask(folder/(name+'-complete.png'),material)
            for axis,direction in ((0,'length'),(1,'width')):
                key=name+'_'+direction
                spec['local_checks'][key]=dict(mask=path,min_L=0,max_L=100,
                    percentile=10,max_added_step_L=1.25,max_pixel_added_step_L=1.25,step_axis=axis,
                    bounds_basis='Complete source-supported hardware component; added L continuity with source texture subtracted')
            fit=np.asarray(Image.open(domains[name]['fit_mask']).convert('L'))>0
            fit &= material
            source_median=float(np.median(lightness(a[...,:3])[fit]))
            reference=target(name)
            spec['local_checks'][name+'_reference']=dict(mask=save_mask(folder/(name+'-reference.png'),fit),
                percentile=50,min_L=max(0.,min(source_median,reference)-5.),
                max_L=min(100.,max(source_median,reference)+5.),
                source_before_L=source_median,source_reference_L=reference,
                bounds_basis='Independent component interior source/reference envelope plus 5 L quantization/field tolerance; never a shared hardware target')
        # Source-only witnesses for the old false hardware rectangles. Every
        # component is checked separately; a whole-side median hides small blocks.
        from .auto_structure import hardware_ranges
        _,boxes=hardware_ranges(image,optional=True)
        fragments=np.zeros((h,w),bool)
        for x0,y0,x1,y1 in boxes:fragments[y0:y1,x0:x1]=True
        metal=domain_mask('main_surface')&(a[...,3]>=240)
        fragments &= metal
        labels,count=ndimage.label(fragments)
        for label in range(1,count+1):
            sample=labels==label
            # Inspect each fragment's horizontal ends in the tangent direction.
            # A steep but smooth normal correction across the narrow metal rim
            # is legitimate and must not be confused with a rectangular jump.
            sample=ndimage.binary_dilation(sample,structure=np.ones((5,7),bool))&metal
            pairs=sample[1:]&sample[:-1]
            if pairs.sum()<20 or not np.any(pairs.sum(axis=1)>=10):continue
            key=f'side_metal_fragment_{label:02d}'
            spec['local_checks'][key]=dict(mask=save_mask(folder/(key+'.png'),sample),
                min_L=0,max_L=100,percentile=10,max_added_step_L=1.25,step_axis=0,
                bounds_basis='Source edge fragment is ordinary metal; tangent added L step at each artificial rectangle end, source texture subtracted')
    validate_spec(spec,source)
    return spec
