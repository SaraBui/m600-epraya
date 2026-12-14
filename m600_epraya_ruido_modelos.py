# %% Datos y línea base
from pathlib import Path
import sys
if Path("epraya_deps").is_dir():
    sys.path.insert(0, str(Path("epraya_deps").resolve()))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import nnls
from unittest.mock import patch
from joblib import Parallel
import epraya as epr
import epraya.base_powd as polvo
from importlib.metadata import version
print("EPRaya", version("epraya"), flush=True)

archivo = "M600_85K_ 18mW.dat"
ruta = next(p for p in [Path(archivo), Path("m600_originales") / archivo] if p.is_file())
raw = np.loadtxt(ruta, usecols=(2, 3), max_rows=4096)
B, y = raw[:, 0]/10, raw[:, 1]*1e6
assert len(B)==4096 and np.all(np.diff(B)>0)
fondo = ((B>=105)&(B<=125)) | ((B>=460)&(B<=554.9))
y -= np.polyval(np.polyfit(B[fondo], y[fondo], 1), B)
regiones = {"Completo": np.ones(len(B), bool), "Bajo campo": (B>=145)&(B<=175),
            "Cuarteto": (B>=255)&(B<=308), "Dominante": (B>=312)&(B<=331),
            "Campo alto": (B>=375)&(B<=554.9)}

# %% Simular cada centro con el motor de EPRaya
def perfil(s, g, ancho, malla, a=None, d=None):
    ham, exp, _ = epr.Start()
    ham.S = s
    ham.g = np.array(g)
    ham.Hpp = [0, ancho]
    if a is not None:
        ham.I = 1.5
        ham.A = np.array(a)
    if d is not None:
        ham.D = np.array(d)  # D y E en MHz
    exp.Freq, exp.Temperature = 9.430, 85
    exp.Frange, exp.Points = [B[0], B[-1]], len(B)
    with patch.object(polvo, "Parallel", lambda *args, **kwargs: Parallel(n_jobs=1)):
        eje, curva = epr.Powder(ham, exp, M=malla, graph=False)
    z = np.interp(B, eje, curva)
    if not np.all(np.isfinite(z)) or np.ptp(z)==0:
        return None
    # Misma fase de detección para ambos centros. Las amplitudes se estiman aparte.
    return z / np.ptp(z)

# %% Fondo: estimar correlación antes de simular
from scipy.stats import median_abs_deviation
extremos = [(105,125),(460,554.9)]
z = []
for lo,hi in extremos:
    m=(B>=lo)&(B<=hi)
    v=y[m]-np.polyval(np.polyfit(B[m],y[m],1),B[m])
    z.append(v)
    print("Fondo",lo,hi,"MAD",median_abs_deviation(v,scale="normal"),
          "r1",np.corrcoef(v[:-1],v[1:])[0,1],flush=True)
rho=sum(v[:-1]@v[1:] for v in z)/sum(v[:-1]@v[:-1] for v in z)
print("AR(1) exploratorio:",rho,flush=True)

# %% Comparar modelos con la misma contribución candidata de Fe(III)
def filtrar(x,r):
    return np.concatenate((np.sqrt(1-r*r)*x[:1],x[1:]-r*x[:-1]),axis=0)

def estimar(formas,datos,r):
    X=np.column_stack(formas)
    a=nnls(filtrar(X,r),filtrar(datos,r))[0]
    res=datos-X@a
    return np.sqrt(np.mean(filtrar(res,r)**2)),res,a

def banco(malla):
    fe=perfil(2.5,[2.,2.,2.],9.,malla,d=[40000.,40000./3])
    modelos={}
    specs={
      "Isotrópico":[([g]*3,[a]*3,w) for g,a,w in [(2.08457,0,6.276),(2.08457,375,4.26),(2.13,360,4.26),(2.2,370,4.26),(2.08457,60,4.26)]],
      "Axial":[([2.0765]*2+[g],[3.15]*2+[a],4.2614) for g,a in [(2.4125,395.49),(2.4215,386.49),(2.4155,390),(2.4185,395.49)]],
      "Rómbico":[([2.0765-d,2.0765+d,g],[3.15]*2+[a],4.2614) for d,g,a in [(.002,2.4125,395.49),(.004,2.4125,395.49),(.008,2.4125,395.49),(.002,2.4215,386.49),(.004,2.4215,386.49),(.002,2.4155,390)]],
    }
    ref=perfil(.5,*[specs["Axial"][0][0],4.2614,malla],a=specs["Axial"][0][1])
    fase=np.sign(ref[regiones["Dominante"]]@y[regiones["Dominante"]])
    for familia,lista in specs.items():
        modelos[familia]=[]
        for g,a,w in lista:
            forma=perfil(.5,g,w,malla,a=a)
            modelos[familia].append(((g,a,w),(fase*forma,fase*fe)))
    return modelos

# %% Selección con malla inicial y comprobación de todos los candidatos en malla fina
bancos={m:banco(m) for m in (12,24)}
def mejores(b,datos,r):
    return {familia:min(lista,key=lambda q: estimar(q[1],datos,r)[0])
            for familia,lista in b.items()}

for m,b in bancos.items():
    for r in (0.,rho):
        print("Malla",m,"rho",round(r,3),flush=True)
        for k,(p,formas) in mejores(b,y,r).items():
            score,res,_=estimar(formas,y,r)
            rmse={n:round(float(np.sqrt(np.mean(res[s]**2))),5) for n,s in regiones.items()}
            print(k,p,"objetivo",round(score,5),rmse,flush=True)

# %% Sensibilidad a la selección de fondo y figura del barrido y sus residuos
y_original = raw[:,1]*1e6
for ventanas in [[(105,120),(490,554.9)],[(105,130),(440,554.9)]]:
    mask=np.logical_or.reduce([(B>=l)&(B<=r) for l,r in ventanas])
    alt=y_original-np.polyval(np.polyfit(B[mask],y_original[mask],1),B)
    print("Fondo alternativo",ventanas,[(k,round(estimar(f,alt,rho)[0],6))
          for k,(_,f) in mejores(bancos[24],alt,rho).items()],flush=True)

fig,axs=plt.subplots(4,1,figsize=(9,9),sharex=True,layout="constrained")
axs[0].plot(B,y,color="#222222",label="Medida corregida",lw=.9)
for (k,(_,f)),color,ax in zip(mejores(bancos[24],y,rho).items(),
                              ["#767676","#426b86","#9b3957"],axs[1:]):
    _,res,_=estimar(f,y,rho)
    axs[0].plot(B,y-res,color=color,label=k,lw=.9)
    ax.plot(B,res,color=color,lw=.85,label="Residuo "+k.lower())
    ax.axhline(0,color="#555555",lw=.6)
    ax.set_ylabel("Residuo")
for ax in axs:
    ax.legend(loc="lower right")
    ax.grid(alpha=.16)
axs[0].set_ylabel("Señal escalada")
axs[-1].set_xlabel("Campo magnético (mT)")
fig.savefig("M600_EPRaya_modelos_y_ruido.pdf")


