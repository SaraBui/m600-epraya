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
    ham.Hpp = [ancho[1], ancho[0]] if isinstance(ancho, list) else [0, ancho]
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

# %% Ajuste exploratorio del ensanchamiento y el acoplamiento del cobre
from scipy.optimize import nnls
malla = 24
fe = perfil(2.5,[2.,2.,2.],9.,malla,d=[40000.,40000./3])
def sim(p):
    gp,gz,az,lor,gau=p
    return perfil(.5,[gp,gp,gz],[lor,gau],malla,a=[3.15,3.15,az])

p0=(2.0765,2.4215,386.49,4.2614,0.)
cu=sim(p0)
fase=np.sign(cu[regiones["Dominante"]] @ y[regiones["Dominante"]])
def medir(curva):
    X=fase*np.column_stack((curva,fe))
    pred=X@nnls(X,y)[0]
    res=y-pred
    return {k:float(np.sqrt(np.mean(res[m]**2))) for k,m in regiones.items()},pred

ref=medir(cu)
banco={p0:ref}
punto=p0
# Cada paso elige el menor RMSE global entre perfiles que no deterioran el cuarteto.
for idx, values in [(4,[.7,1.3,2.0]),(3,[4.05,4.16,4.37]),(2,[381.5,391.5]),(1,[2.417,2.426]),(0,[2.076,2.077])]:
    for val in values:
        cand=list(punto)
        cand[idx]=val
        cand=tuple(cand)
        if cand not in banco:
            banco[cand]=medir(sim(cand))
        print(cand,banco[cand][0],flush=True)
    punto=min((p for p,r in banco.items() if r[0]["Cuarteto"]<=ref[0]["Cuarteto"]),
               key=lambda p:banco[p][0]["Completo"])
final=banco[punto]
print("REFERENCIA",p0,ref[0],flush=True)
print("ELEGIDO",punto,final[0],flush=True)

# %% Comparar visualmente la curva elegida y sus residuos
fig,axs=plt.subplots(2,1,figsize=(9,6),sharex=True,layout="constrained")
axs[0].plot(B,y,color="#222222",lw=.8,label="M600 experimental")
for nombre,r,color in [("Axial previo",ref,"#426b86"),("Axial refinado",final,"#9b3957")]:
    axs[0].plot(B,r[1],color=color,lw=.9,label=nombre)
    axs[1].plot(B,y-r[1],color=color,lw=.85,label=nombre)
axs[1].axhline(0,color="#777777",lw=.6)
axs[0].set_ylabel("Señal escalada")
axs[1].set(xlabel="Campo (mT)",ylabel="Residuo")
for ax in axs:
    ax.legend()
    ax.grid(alpha=.18)
fig.savefig("M600_EPRaya_refinamiento_linea.pdf")


