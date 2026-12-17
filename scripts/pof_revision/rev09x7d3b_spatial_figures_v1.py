#!/usr/bin/env python3
"""Read-only spatial figure preparation. NumPy + Matplotlib; no model or solver.
Raw arrays are locally recorded and checked against fingerprinted archived metrics;
no claim of independent byte-level validation of previously unuploaded raw arrays.
"""
from pathlib import Path
import argparse,csv,hashlib,json,ast,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('results/pof_revision')
MODELS=['bathy_cfo','geo_cfo','wb_geo_cfo','tc_geo_cfo']
LABELS=['PyClaw','Bathy-CFO','Geo-CFO','WB-Geo-CFO','TC-Geo-CFO']
CASES=[('REV09X6C6E2_ID','id_00','ID'),('REV09X6C6E3_E5','prospective_01','E5'),('REV09X6C6E4_C5','ood_03','C5'),('REV09X6C6E5_Paired','hill_center','Paired')]
FINE='E1_center_gaussian'
FINE_RUNS=['REV06A2_direct256_full_v1','REV09X7B2_canonical256_v1']
HASHES = {'results/pof_revision/REV09X6C6E2_ID_bathy_cfo_v1/vector_field_metrics.csv': 'f077fc67f46d22fef05e08938fa9760dd8adda09c6ca3f94bc56cccd9528ceff', 'results/pof_revision/REV09X6C6E2_ID_bathy_cfo_v1/configuration.json': 'cb979cd70dee8251e6c0dcdc64cbb6d000c513ea5b48635bb7d131a7e015386c', 'results/pof_revision/REV09X6C6E2_ID_bathy_cfo_v1/rollout_metrics.csv': '47ba625c77ac16851385a758da516a87ad6cd99317d60fe4447b67ecd0e92f6b', 'results/pof_revision/REV09X6C6E2_ID_geo_cfo_v1/vector_field_metrics.csv': '1d9eb8f73f7f76c81f0432d8696cc6c478eefea4676f2fd94675abfb846b0cba', 'results/pof_revision/REV09X6C6E2_ID_geo_cfo_v1/configuration.json': '294a83e007195e97271c5cd3c71257dec68351060cd93c3105112f993630c224', 'results/pof_revision/REV09X6C6E2_ID_geo_cfo_v1/rollout_metrics.csv': '49fc90008c65245cb5da603d0e06e94d41ed03a8e20bded2870ca350e981fe97', 'results/pof_revision/REV09X6C6E2_ID_tc_geo_cfo_v1/vector_field_metrics.csv': '87182b4c5213bc3d67f4a581173db2ff11ed3bdf6f1ab7017e048a93604ccad5', 'results/pof_revision/REV09X6C6E2_ID_tc_geo_cfo_v1/configuration.json': '56fa1357297d72a6a663d20bae58b52d35bec37df8bcd2b083c4270f94d59f68', 'results/pof_revision/REV09X6C6E2_ID_tc_geo_cfo_v1/rollout_metrics.csv': 'fcb69d17bc2b3f4227b2228283eba6c26c44051bdd623ff357ffd08513fc7065', 'results/pof_revision/REV09X6C6E2_ID_wb_geo_cfo_v1/vector_field_metrics.csv': '00c2897fe6ec9368794258ca7dca1170d902eb42452826e5ba3f13e7dc56fe5e', 'results/pof_revision/REV09X6C6E2_ID_wb_geo_cfo_v1/configuration.json': 'f51f5f87be20c748e5191dd2adff040b08262395e06e7c4cf5c024e2a2ad1437', 'results/pof_revision/REV09X6C6E2_ID_wb_geo_cfo_v1/rollout_metrics.csv': '65aff21ca3652afb3fa311467f40d2106ee27a303a2833840f34b6112d54e518', 'results/pof_revision/REV09X6C6E3_E5_bathy_cfo_v1/vector_field_metrics.csv': '72f896a61de95fc6a0bf37414f48e1f4f3c9ee7b64f35fab438c57e94d19bf4a', 'results/pof_revision/REV09X6C6E3_E5_bathy_cfo_v1/configuration.json': '8411217badba5f78d9dc94c26c98a80232ae3e3a03223ed904080c9144fe5667', 'results/pof_revision/REV09X6C6E3_E5_bathy_cfo_v1/rollout_metrics.csv': 'f6e0a092d3db94a44165743ab580823887caf3fe7911e0840c746dcb52bf0308', 'results/pof_revision/REV09X6C6E3_E5_geo_cfo_v1/vector_field_metrics.csv': '423754fa8fabc0500ecba4259b4078c22b5855e08b5f45c0a16722aa96b33923', 'results/pof_revision/REV09X6C6E3_E5_geo_cfo_v1/configuration.json': 'c3dac3c4b7745d44fb31646dcb5b9ae8fdd70a891e188b385f540496f6d4c72d', 'results/pof_revision/REV09X6C6E3_E5_geo_cfo_v1/rollout_metrics.csv': 'a91a430a2c8eb560ce2ba95772d01cfdb0e79209617e9c529e0f1ef58e6816e2', 'results/pof_revision/REV09X6C6E3_E5_tc_geo_cfo_v1/vector_field_metrics.csv': 'f5ebf8aadc10bdc757ef7ee21753bb3fdd7942bf04668da039039699e8943cc8', 'results/pof_revision/REV09X6C6E3_E5_tc_geo_cfo_v1/configuration.json': 'a7e4b0ac2f72a0bafee2094097b7702a19d6272ec9f365f4a09eb2c805c4d3ee', 'results/pof_revision/REV09X6C6E3_E5_tc_geo_cfo_v1/rollout_metrics.csv': '4176f391fbb2d11e51b5ff28080382f5f66b1d8e9ac3f4b2b44a79a8111b47c9', 'results/pof_revision/REV09X6C6E3_E5_wb_geo_cfo_v1/vector_field_metrics.csv': '1f9a1cbf9937644c121b10ccc52a2284b104568ad474e2b98e96b6b97a7d4e9d', 'results/pof_revision/REV09X6C6E3_E5_wb_geo_cfo_v1/configuration.json': 'd15263515a8207f2672a844f33736aea930dceac5c78e2238309899cabf4ad2c', 'results/pof_revision/REV09X6C6E3_E5_wb_geo_cfo_v1/rollout_metrics.csv': '9bb548eb64ef3b6ea9bc68c58348a3dd00a6b8f7ba083439587d0d8dbbfd1b5e', 'results/pof_revision/REV09X6C6E4_C5_bathy_cfo_v1/vector_field_metrics.csv': 'e46d14cd8b45de14bf4d4bc597f0ebc5002537fec7d22eab276d55796234cd0e', 'results/pof_revision/REV09X6C6E4_C5_bathy_cfo_v1/configuration.json': '0db7405538653b79a86d882da963816a7893f9a2d7a23a1ae082f728f8c8aa0b', 'results/pof_revision/REV09X6C6E4_C5_bathy_cfo_v1/rollout_metrics.csv': '6fba2b275357f9e795f89486fd8550a2aa3253cb01a4c043cf6f2a7b890c932e', 'results/pof_revision/REV09X6C6E4_C5_geo_cfo_v1/vector_field_metrics.csv': 'bbdac709a75e6d042769e413eece936e8c123cc9aba49609115c05ed02cfb8b0', 'results/pof_revision/REV09X6C6E4_C5_geo_cfo_v1/configuration.json': 'a842baa20cae7eeacce7bbac7c9163fb047a34b8275ba824672299ff796bbea0', 'results/pof_revision/REV09X6C6E4_C5_geo_cfo_v1/rollout_metrics.csv': '974e85255aa06d882585ac3c252210fd7bb83babd08b15e2c7e5b78cb1f61a2a', 'results/pof_revision/REV09X6C6E4_C5_tc_geo_cfo_v1/vector_field_metrics.csv': '22ef7dcb03ce23d3807d6804997749808d9e06e4234a7a42df604dd175904eb0', 'results/pof_revision/REV09X6C6E4_C5_tc_geo_cfo_v1/configuration.json': '1d0e3d0f609ce9cd6922cced3a1d33ad7310b10a3182aa22939fe13383390ae8', 'results/pof_revision/REV09X6C6E4_C5_tc_geo_cfo_v1/rollout_metrics.csv': '34569946020ae7066b96cf3c8d5d00db71208d50d5084e62b2ac51b4615a8218', 'results/pof_revision/REV09X6C6E4_C5_wb_geo_cfo_v1/vector_field_metrics.csv': 'd881c30fb37fca16ac894f6a7fc248db5b86a4db117e1a8c7a85d3fe76729c99', 'results/pof_revision/REV09X6C6E4_C5_wb_geo_cfo_v1/configuration.json': 'a007692c57ed79a7040cf6dc18b8d6026b03c1269991d1a7bf9f20b9beb58a6a', 'results/pof_revision/REV09X6C6E4_C5_wb_geo_cfo_v1/rollout_metrics.csv': 'e7a12d69184ef5083b3f4de55235846e6015b23fd4244d956516eab993799c9a', 'results/pof_revision/REV09X6C6E5_Paired_bathy_cfo_v1/vector_field_metrics.csv': 'f13ca19062482a4fa644757ac4781b13cec44623548abb3c7ce553c5527350e5', 'results/pof_revision/REV09X6C6E5_Paired_bathy_cfo_v1/configuration.json': '49f440e7a1e88859864fe19605528545a92a0673881c6dd12899ede3fe18ab02', 'results/pof_revision/REV09X6C6E5_Paired_bathy_cfo_v1/rollout_metrics.csv': '1a3ac6ae9051ee969ac93b4b1820b21ac4eae412a67919d79c3c6b6a040761d9', 'results/pof_revision/REV09X6C6E5_Paired_geo_cfo_v1/vector_field_metrics.csv': 'dfccc9fd218f4b0ccbb97bb70ad7635d04a6f23c43026b0c7ce753de69cf1806', 'results/pof_revision/REV09X6C6E5_Paired_geo_cfo_v1/configuration.json': 'fb9832940d884daac0294ed44fa6bb4d4dbc6862a64efb8ab793502d396fd00b', 'results/pof_revision/REV09X6C6E5_Paired_geo_cfo_v1/rollout_metrics.csv': '1836a9d30fce67bbddac27f4c95bebd8f6ae60f54d871015611b85de7fcd8f3f', 'results/pof_revision/REV09X6C6E5_Paired_tc_geo_cfo_v1/vector_field_metrics.csv': 'e73c12a7f17dbce83ea773789065158495713f7e5681d821ac024b1113d6fc27', 'results/pof_revision/REV09X6C6E5_Paired_tc_geo_cfo_v1/configuration.json': '112ac5be2b459a8a2417a89eae8642f4c42f55c043f91d2a87c1af35e7abdbfb', 'results/pof_revision/REV09X6C6E5_Paired_tc_geo_cfo_v1/rollout_metrics.csv': 'fe86f5507dc4338dd671fdcf8b6fec47b15dbe1470b5c481fd54fed1d1522041', 'results/pof_revision/REV09X6C6E5_Paired_wb_geo_cfo_v1/vector_field_metrics.csv': 'bc8435c1f167844d5393a691ca38891e3733df96539b50b234efbb3a092b4f1b', 'results/pof_revision/REV09X6C6E5_Paired_wb_geo_cfo_v1/configuration.json': '80f516928553c5a2aab581e6ee71235655cd81959afee839391ffd4233b6b838', 'results/pof_revision/REV09X6C6E5_Paired_wb_geo_cfo_v1/rollout_metrics.csv': '332401fd890e882607ffc817820088bd53640223d55918c3ac430dd17a6f6e82', 'results/pof_revision/REV09X7A3_E5_v1/gradient_metrics.csv': '2079ba2c487dd209acb804a9ee054dc9c2131e9a2cd8e14ab23910fa9d3d3279', 'results/pof_revision/REV09X7B2_canonical256_v1/summary.json': '6d263a544e3349dd0c7f8cca2a12876f1b4cea30bab5a72c9b1b23ec4f556bff', 'results/pof_revision/REV09X7B2_canonical256_v1/metrics.csv': 'ccf3078b1e066c5bab90f3792ce9d982174121b6124076abbb1592c61b9f583a', 'results/pof_revision/REV06A2_direct256_full_v1/summary.json': '2481560ba8a89932043102a84b799cd70adafc6034f295d3156e27aa9ed509fd', 'results/pof_revision/REV06A2_direct256_full_v1/metrics.csv': '62e3b3ae0adfff9076cd95aec246acab880bbc5c6a2eececb86513368d37163a'}
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(2**20),b''):h.update(c)
    return h.hexdigest()
def norm(a):return float(np.linalg.norm(np.asarray(a,np.float64).ravel()))
def rel(a,b):
    d=norm(b)
    return norm(np.asarray(a,np.float64)-b)/d if d>1e-12 else None

def prolong(a,n):
    # Exact cell-centred linear interpolation from REV07C, outer-centre extension.
    a=np.asarray(a);m=a.shape[0]; assert a.shape[:2]==(m,m) and n%m==0
    x=np.clip((np.arange(n)+.5)/(n//m)-.5,0,m-1);i=np.floor(x).astype(int);j=np.minimum(i+1,m-1);w=x-i
    z=a[i]*(1-w[:,None,None])+a[j]*w[:,None,None]
    return z[:,i]*(1-w[None,:,None])+z[:,j]*w[None,:,None]
def detail(a):
    n=a.shape[0]; k=n//64
    return a-np.repeat(np.repeat(a.reshape(64,k,64,k,3).mean((1,3)),k,0),k,1)
def writecsv(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

class Audit:
    def __init__(self,repo,out):self.repo=repo;self.out=out;self.files={};self.checks=[];self.figures=[]
    def file(self,p):
        p=str(p);f=self.repo/p
        if p not in self.files:
            if not f.is_file():raise FileNotFoundError(p)
            got=sha(f);exp=HASHES.get(p)
            if exp and got!=exp:raise ValueError('Archived fingerprint mismatch: '+p)
            self.files[p]=dict(path=p,sha256=got,archived_sha256=exp or '',status='ARCHIVE_MATCH' if exp else 'LOCAL_HASH_RECORDED')
        return f
    def load(self,p):
        with np.load(self.file(p),allow_pickle=False) as z:return {k:z[k] for k in z.files}
    def rows(self,p):
        with self.file(p).open(newline='') as f:return list(csv.DictReader(f))
    def row(self,p,**kw):
        r=[r for r in self.rows(p) if all(r.get(k)==str(v) for k,v in kw.items())]
        if len(r)!=1:raise ValueError(f'{p}: expected unique row {kw}; got {len(r)}')
        return r[0]
    def equal(self,a,b,label):
        if not np.array_equal(a,b):raise ValueError('Array mismatch: '+label)
    def check(self,value,expected,label):
        e=float(expected)
        ok=value is not None and math.isclose(value,e,rel_tol=2e-5,abs_tol=2e-8)
        self.checks.append(dict(check=label,recalculated=value,archived=e,status='PASS' if ok else 'FAIL'))
        if not ok:raise ValueError(f'{label}: {value} vs {e}')
    def save(self,fig,stem,caption):
        for ext in ('pdf','png','svg'):fig.savefig(self.out/f'{stem}.{ext}',dpi=300)
        plt.close(fig);self.figures.append(dict(figure=stem,caption=caption))
    def flush(self,completed,error=None):
        writecsv(self.out/'source_manifest.csv',list(self.files.values()));writecsv(self.out/'array_metric_checks.csv',self.checks)
        (self.out/'figure_inventory.json').write_text(json.dumps(self.figures,indent=2)+'\n')
        (self.out/'captions.txt').write_text('\n\n'.join(r['figure']+'\n'+r['caption'] for r in self.figures)+'\n')
        (self.out/'summary.json').write_text(json.dumps(dict(completed=completed,figures=len(self.figures),archive_fingerprints_verified=sum(r['status']=='ARCHIVE_MATCH' for r in self.files.values()),raw_or_other_local_hashes=sum(r['status']=='LOCAL_HASH_RECORDED' for r in self.files.values()),metric_checks=len(self.checks),failed_checks=sum(r['status']=='FAIL' for r in self.checks),error=error,note='Raw array hashes newly recorded; scalar agreement and common references checked, not independent reruns.'),indent=2)+'\n')

def validate(a,shape,label):
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid array '+label+': '+str(a.shape))
def gridplot(a,stem,title,labels,rowdata,caption):
    """Each row uses ONE shared scale over all methods; error rows use a separate scale."""
    nr=len(rowdata);nc=len(labels)
    fig,axs=plt.subplots(nr,nc,figsize=(7.6,1.36*nr+.65),layout='constrained',squeeze=False)
    for i,(ylabel,fields,mode) in enumerate(rowdata):
        vals=[f for f in fields if f is not None]
        if mode=='signed':m=max(1e-12,max(float(np.max(np.abs(f))) for f in vals));lo,hi,cmap=-m,m,'RdBu_r'
        elif mode=='positive':lo,hi,cmap=0,max(1e-12,max(float(np.max(f)) for f in vals)),'magma'
        else:
            lo=min(float(np.min(f)) for f in vals);hi=max(float(np.max(f)) for f in vals);hi=max(hi,lo+1e-12);cmap='viridis'
        for j,f in enumerate(fields):
            ax=axs[i,j]
            if f is None:ax.axis('off');continue
            im=ax.imshow(f.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),vmin=lo,vmax=hi,cmap=cmap,interpolation='nearest',aspect='equal')
            ax.set_xticks([-2,0,2]);ax.set_yticks([-2,0,2]);ax.tick_params(length=2,pad=1)
            if j==0:ax.set_ylabel(ylabel+'\n$y$')
            else:ax.tick_params(labelleft=False)
            if i==nr-1:ax.set_xlabel('$x$')
            else:ax.tick_params(labelbottom=False)
            if i==0:ax.set_title(labels[j])
        cb=fig.colorbar(im,ax=list(axs[i]),shrink=.82,pad=.015,aspect=18);cb.ax.tick_params(labelsize=7,length=2)
    fig.suptitle(title,fontsize=10)
    a.save(fig,stem,caption)

def triplet(z):return [(r'Water depth $h$',[v[...,0] for v in z],'range'),(r'$hu$',[v[...,1] for v in z],'signed'),(r'$hv$',[v[...,2] for v in z],'signed')]
def c6e(a,prefix,case,label):
    paired=label=='Paired'; items=[];vector=[]; refs=[]; bed=None;t=None;flatref=None;refhash=None
    for model in MODELS:
        d=ROOT/f'{prefix}_{model}_v1'; conf=json.loads(a.file(d/'configuration.json').read_text()); r=a.row(d/'rollout_metrics.csv',case=case,model=model)
        if conf['model']!=model or r['status']!='completed':raise ValueError('Wrong configuration or incomplete case '+str(d))
        hashes=ast.literal_eval(r['reference_hashes'])
        if refhash is None:refhash=hashes
        elif hashes!=refhash:raise ValueError('Reference provenance mismatch '+case)
        if 'parameter_tree_sha256' in r and r['parameter_tree_sha256']!=conf['parameter_tree_sha256']:raise ValueError('Checkpoint metadata mismatch')
        z=a.load(d/case/'fields.npz'); v=a.load(d/case/'vector_fields.npz')
        q=z['terrain_reference' if paired else 'reference'];p=z['terrain_prediction' if paired else 'prediction']; b=z['bathymetry'];tt=z['time']
        for k,x,shape in [('q',q,(51,64,64,3)),('p',p,(51,64,64,3)),('b',b,(64,64)),('time',tt,(51,))]:validate(x,shape,case+' '+k)
        if not np.allclose(tt,np.linspace(0,1,51),rtol=0,atol=1e-7) or np.min(q[...,0])<=0 or np.min(p[...,0])<=0:raise ValueError('Invalid time or depth')
        if bed is None:bed=b;t=tt;ref=q
        else:a.equal(b,bed,case+' bed');a.equal(t,tt,case+' time');a.equal(q,ref,case+' reference')
        a.check(rel(p,q),r['full_rel_l2'],f'{case}/{model}/rollout')
        if paired:
            f=z['flat_reference'];fp=z['flat_prediction'];validate(f,q.shape,'flat ref');validate(fp,q.shape,'flat pred')
            if flatref is None:flatref=f
            else:a.equal(f,flatref,case+' flat reference')
            a.check(rel(p-fp,q-f),r['terrain_effect_rel_l2'],f'{case}/{model}/terrain effect')
            items.append(p[-1]-fp[-1])
        else:items.append(p[-1])
        # Check all five saved teacher-forced fields against archived scalar diagnostics.
        for k in (5,15,25,35,45):
            key=f't{k:02d}_'; dt=(q[k-2]-8*q[k-1]+8*q[k+1]-q[k+2])/(12*.02)
            a.equal(v[key+'reference_dt4'],dt,case+' temporal stencil')
            for suffix in ('prediction','bed_response','bed_reference'):validate(v[key+suffix],(64,64,3),case+suffix)
            rs=a.rows(d/'vector_field_metrics.csv')
            def match(diag,ch,region):
                rr=[x for x in rs if x['case']==case and abs(float(x['time'])-float(tt[k]))<1e-7 and x['diagnostic']==diag and x['channel']==ch and x['region']==region]
                if len(rr)!=1:raise ValueError('Missing vector metric')
                return rr[0]['rel_l2']
            a.check(rel(v[key+'prediction'],dt),match('reference_dt4','all','full'),f'{case}/{model}/dt4/{k}')
            br=v[key+'bed_reference'];delta=v[key+'bed_response'];bx,by=np.gradient(b,5/64,5/64,edge_order=2); source=np.stack((np.zeros_like(b),-q[k,...,0]*bx,-q[k,...,0]*by),-1)
            a.equal(br,source,case+' bed source')
            e=match('bed_response','momentum','interior')
            if e!='':a.check(rel(delta[2:-2,2:-2,1:],br[2:-2,2:-2,1:]),e,f'{case}/{model}/bed/{k}')
        vector.append((v['t25_prediction'],v['t25_bed_response']));refs.append((v['t25_reference_dt4'],v['t25_bed_reference']))
    for r in refs[1:]:
        a.equal(r[0],refs[0][0],case+' dt4 ref');a.equal(r[1],refs[0][1],case+' bed ref')
    return dict(case=case,label=label,b=bed,q0=ref[0],state=[ref[-1]-(flatref[-1] if paired else 0)]+items,vector=[refs[0][0]]+[v[0] for v in vector],bedresponse=[refs[0][1]]+[v[1] for v in vector])

def gradients(a):
    d=ROOT/'REV09X7A3_E5_v1'; case='prospective_01';z=a.load(d/case/'fields.npz');g=z['analytic_gradient'];validate(g,(64,64,2),'analytic gradient')
    gs=[z['native_fd_gradient'],z['spline_gradient']]
    for name,x in zip(('native_fd','spline'),gs):
        validate(x,g.shape,name);r=a.row(d/'gradient_metrics.csv',case=case,variant=name,reference='analytic_cell_average',region='interior')
        a.check(rel(x.astype(np.float32).astype(np.float64)[2:-2,2:-2],g[2:-2,2:-2]),r['rel_l2'],'gradient/'+name)
    return g,gs

def fine(a):
    d=ROOT/'REV03DE_reference_full_v1'/FINE; cp=ROOT/'REV03DE_MPS_full_v1'/FINE/'fields.npz'
    p=d/'native_n256.npz';z=a.load(p);r=z['reference'];t=z['time'];b=z['bathymetry'];coarse=a.load(cp)['original'];validate(r,(51,256,256,3),'fine reference');validate(coarse,(51,64,64,3),'coarse prediction');validate(b,(256,256),'fine bed')
    pred=[]
    for name,variant in zip(FINE_RUNS,['direct','canonical']):
        d=ROOT/name; s=json.loads(a.file(d/'summary.json').read_text()); row=a.row(d/'metrics.csv',case=FINE,method='direct_'+variant)
        if s['checkpoint_sha256']!='f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213' or s['reference_hashes'][FINE]['n256']!=sha(a.repo/p) or s['resolution']!=256 or s['variant']!=variant or s['input']!='native' or s['substeps']!=4 or row['status']!='completed':raise ValueError('Fine-grid provenance mismatch '+name)
        y=a.load(d/FINE/'prediction.npz');q=y['prediction'];validate(q,r.shape,'fine prediction');a.equal(y['time'],t,'fine time');a.equal(y['bathymetry'],b,'fine bed');a.equal(y['initial'],z['initial'],'fine initial');
        if not np.allclose(q[0],y['initial'],rtol=0,atol=1e-6):raise ValueError('Fine prediction initial mismatch')
        a.check(rel(q,r),row['rel_l2'],name+'/full error');pred.append(q[-1].copy())
        del y,q
    # Verify interpolation over the entire trajectory against original metric, frame-wise.
    en=rn=0.
    for c,rr in zip(coarse,r):
        u=prolong(c,256);en+=np.sum((u-rr.astype(np.float64))**2);rn+=np.sum(rr.astype(np.float64)**2)
    row=a.row(ROOT/FINE_RUNS[0]/'metrics.csv',case=FINE,method='cfo64_linear');a.check(float(np.sqrt(en/rn)),row['rel_l2'],'fine/coarse interpolation')
    return [r[-1],*pred,prolong(coarse[-1],256)]

def required():
    paths=set(HASHES)
    for prefix,case,label in CASES:
        for m in MODELS:
            for f in ('fields.npz','vector_fields.npz'):paths.add(str(ROOT/f'{prefix}_{m}_v1'/case/f))
    paths.add(str(ROOT/'REV09X7A3_E5_v1/prospective_01/fields.npz'))
    paths.add(str(ROOT/'REV03DE_reference_full_v1'/FINE/'native_n256.npz'))
    paths.add(str(ROOT/'REV03DE_MPS_full_v1'/FINE/'fields.npz'))
    for name in FINE_RUNS:paths.add(str(ROOT/name/FINE/'prediction.npz'))
    return sorted(paths)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);p.add_argument('--inventory-only',action='store_true');args=p.parse_args();repo=args.repo.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);a=Audit(repo,out)
    missing=[x for x in required() if not (repo/x).is_file()];writecsv(out/'input_inventory.csv',[dict(path=x,status='MISSING' if x in missing else 'PRESENT') for x in required()]);print('Expected inputs:',len(required()),'missing:',len(missing))
    if missing or args.inventory_only:
        a.flush(False,'Missing inputs' if missing else 'Inventory only');print('\n'.join(missing));return 2 if missing else 0
    try:
        c=[c6e(a,*x) for x in CASES];g,gs=gradients(a);f=fine(a)
        # Selection fixed by case identity, not best error. C5 case is moving ellipse.
        gridplot(a,'10_initial_configurations','Selected physical configurations',[x['label']+'\n'+x['case'] for x in c],[(r'Bathymetry $b$',[x['b'] for x in c],'range'),(r'Initial $h$',[x['q0'][...,0] for x in c],'range'),(r'Initial momentum magnitude',[np.linalg.norm(x['q0'][...,1:],axis=-1) for x in c],'positive')],'ID id_00; E5 prospective_01; C5 ood_03 (moving ellipse); paired hill_center. Common scale per quantity. Selected illustrations, not ensemble statistics.')
        for i,x in enumerate(c[:3],11):
            gridplot(a,f'{i:02d}_{x["label"].lower()}_final_state',x['label']+' / '+x['case']+' at t=1',LABELS,triplet(x['state']),f'{x["case"]}, t=1. ID native64 PyClaw; E5/C5 reference restricted from PyClaw256. Shared color scale per channel across reference and all four predictions.')
        x=c[1];r=x['state'][0];gridplot(a,'14_e5_absolute_error','E5 / prospective_01: absolute errors at t=1',LABELS[1:],[(r'$|h- h_{ref}|$',[np.abs(v[...,0]-r[...,0]) for v in x['state'][1:]],'positive'),(r'Momentum error magnitude',[np.linalg.norm(v[...,1:]-r[...,1:],axis=-1) for v in x['state'][1:]],'positive')],'Absolute errors (not relative errors). Common nonnegative scale within each quantity.')
        gridplot(a,'15_e5_vector_field','E5 / prospective_01: instantaneous field at t=0.5',['Snapshot derivative']+LABELS[1:],[(lab,[v[...,j] for v in x['vector']],'signed') for j,lab in enumerate([r'$\partial_t h$',r'$\partial_t(hu)$',r'$\partial_t(hv)$'])],'Teacher-forced evaluation at the same state and time; reference is fourth-order temporal difference of saved numerical snapshots, not exact RHS.')
        gridplot(a,'16_e5_bed_response','E5 / prospective_01: fixed-state bed response at t=0.5',['Physical source']+LABELS[1:],[(lab,[v[...,j] for v in x['bedresponse']],'signed') for j,lab in [(1,r'$\Delta \partial_t(hu)$'),(2,r'$\Delta \partial_t(hv)$')]],'Bed-minus-flat response at identical state and time. Reference is the negative bed-slope momentum source calculated from sampled bed derivatives; not a trajectory difference.')
        x=c[3];gridplot(a,'17_paired_terrain_effect','Paired hill_center: terrain minus flat at t=1',LABELS,[(lab,[v[...,j] for v in x['state']],'signed') for j,lab in enumerate([r'$\Delta h$',r'$\Delta(hu)$',r'$\Delta(hv)$'])],'Trajectory terrain-minus-flat difference using the archived paired initial conditions, which are not identical. Distinct from fixed-state bed response.')
        gridplot(a,'18_bed_gradient_fields','E5 / prospective_01: geometry gradients',['Analytic','Finite diff.','Spline'],[(lab,[v[...,j] for v in [g,*gs]],'signed') for j,lab in enumerate([r'$b_x$',r'$b_y$'])]+[('Gradient error magnitude',[None,*[np.linalg.norm(v-g,axis=-1) for v in gs]],'positive')],'Analytic cell-average gradient versus FD and spline. Error row has a shared nonnegative scale; full field displayed, quantitative interior metric excludes two boundary cells.')
        gridplot(a,'19_fine_grid_reconstruction','E1_center_gaussian / 256² at t=1',['PyClaw 256²','Direct CFO','Canonical CFO','Interpolated CFO'],[(r'$h$',[v[...,0] for v in f],'range'),(r'$hu$',[v[...,1] for v in f],'signed'),(r'Subcell detail of $h$',[detail(v)[...,0] for v in f],'signed')],'Original submitted checkpoint X7B, not X7C7. Interpolated prediction uses coarse initial conditions. Subcell detail subtracts piecewise-constant prolongation of the 64² cell averages; common signed scale. Native 256² numerical reference is not an exact solution.')
        a.flush(True);print('COMPLETE:',len(a.figures),'figures;',len(a.checks),'metric checks')
    except Exception as exc:
        a.flush(False,str(exc));raise
    return 0
if __name__=='__main__':raise SystemExit(main())
