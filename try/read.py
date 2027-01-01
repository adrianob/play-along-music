"""read.py <part> <of>: reads practice pages and scanned systems with homr, keeps the system pictures and symbols in out/"""
import sys,os,json,pickle,tempfile,time,glob,subprocess; HERE=os.getcwd(); H=HERE+'/homr'; os.chdir(H); sys.path.insert(0,H)
import cv2,pypdfium2 as p
from homr import main as M
from homr.transformer import staff2score as S2
from homr.transformer.configs import Config
from homr.staff_parsing import add_image_into_tr_omr_canvas
part,of=int(sys.argv[1]),int(sys.argv[2]); J=json.load(open(HERE+'/try/jobs.json')); OUT=HERE+'/out/'; os.makedirs(OUT,exist_ok=True); K=[]; was=S2.Staff2Score.predict; T0=time.time()
def sym(r): return [(q.rhythm,q.pitch,q.lift,q.position,q.articulation,q.slur) for q in r]
def predict(self,image):
    r=was(self,image); K.append((cv2.imencode('.png',image)[1].tobytes(),sym(r))); return r
for f,u,done,most in J['pdfs'][part::of]:
    for t in range(3):
        if subprocess.run(['curl','-sfL','-m','240','-o','/tmp/x.pdf',u]).returncode==0: break
        time.sleep(10)
    else: print(f,'not downloaded'); continue
    try: d=p.PdfDocument('/tmp/x.pdf')
    except Exception as e: print(f,repr(e)[:80]); continue
    a=list(range(1,len(d)))
    if len(a)>most: a=[a[int((i+.5)*len(a)/most)] for i in range(most)]
    empty=0
    for k in a:
        if k in done or time.time()-T0>150*60: continue
        if most<50 and empty>=4: break   # handwritten, or no music
        t=tempfile.mkdtemp(); K.clear(); s=time.time(); e='ok'; S2.Staff2Score.predict=predict
        try:
            g=d[k]; z=min(300/72,2600/g.get_width(),3600/g.get_height()); g.render(scale=z).to_pil().convert('RGB').save(t+'/p.png')
            M.run_homr([t+'/p.png'],M.ProcessingConfig(False,False,False,False,-1,False,False,False,False),M.XmlGeneratorArguments(False,None,None))
        except M.NoStaffDetectedError: e='no music'
        except Exception as x: e=repr(x)[:150]
        if K: pickle.dump(list(K),open(f'{OUT}{f}@{k}.pkl','wb')); empty=0
        else: empty+=1
        print('@',f,k,e,len(K),f'{time.time()-s:.0f} s',flush=True)
    d.close()
S2.Staff2Score.predict=was; c=Config(); c.use_gpu_inference=False; m=S2.Staff2Score(c); n=0
for f in sorted(glob.glob(HERE+'/oli/*/samples/*/*.png'))[part::of]:
    i=add_image_into_tr_omr_canvas(cv2.imread(f,0)); r=m.predict(i); o='oli_'+f.split('/')[-2]+'_'+f.split('/')[-1][:-4]; pickle.dump((cv2.imencode('.png',i)[1].tobytes(),sym(r)),open(f'{OUT}{o}.pkl','wb')); n+=1
print('olimpic',n,f'{time.time()-T0:.0f} s in all')
