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

def cobre(gp, ancho, m):
    return perfil(.5, [gp,gp,2.4125], ancho, m, a=[3.15,3.15,395.49])

def ajuste(*perfiles):
    X = np.column_stack(perfiles)
    pesos = nnls(X, y)[0]
    pred = X @ pesos
    return np.sqrt(np.mean((y-pred)**2)), pred, pesos

# %% Búsqueda pequeña con malla común, amplitudes no negativas
# Valores exploratorios de Fe(III) alto espín, de rombicidad cercana a 1/3.
cu_original = cobre(2.0765,4.2614,12)
fase = np.sign(cu_original[regiones["Dominante"]] @ y[regiones["Dominante"]])
cu_original *= fase
hierros = {}
for D, frac in [(10000,.30),(20000,.30),(40000,.30),(40000,1/3),(80000,1/3)]:
    par=(D, D*frac, 9.0)
    z=perfil(2.5,[2.,2.,2.],par[2],12,d=par[:2])
    if z is not None:
        hierros[par]=fase*z
        print("Fe", par, "RMSE", ajuste(cu_original, fase*z)[0], flush=True)
fe_par=min(hierros,key=lambda p: ajuste(cu_original,hierros[p])[0])
fe=hierros[fe_par]
pares=[(2.0765,4.2614),(2.0735,4.2614),(2.0795,4.2614),
       (2.0765,3.95),(2.0765,4.57),(2.0735,4.57),(2.0795,3.95)]
cobres={pares[0]:cu_original}
for par in pares[1:]:
    cobres[par]=fase*cobre(*par,12)
ganador=min(cobres,key=lambda p: ajuste(cobres[p],fe)[0])
print("Parámetros de la búsqueda:",ganador,fe_par,flush=True)

# %% Comprobación en malla más fina, con las mismas condiciones para todos
cu_ref=fase*cobre(*pares[0],24)
cu_fin=cu_ref if ganador==pares[0] else fase*cobre(*ganador,24)
fe_fin=fase*perfil(2.5,[2.,2.,2.],fe_par[2],24,d=fe_par[:2])
modelos={"Cu original": ajuste(cu_ref), "Cu original + Fe": ajuste(cu_ref,fe_fin),
         "Cu explorado + Fe": ajuste(cu_fin,fe_fin)}
for nombre, (rmse, pred, coef) in modelos.items():
    print(nombre, "amplitudes", coef, flush=True)
    print({k:round(float(np.sqrt(np.mean((y[m]-pred[m])**2))),5) for k,m in regiones.items()},flush=True)

# %% Figura de la comparación y sus residuos
fig, ax=plt.subplots(2,1,figsize=(9,6),sharex=True,layout="constrained")
ax[0].plot(B,y,color="#222222",lw=1,label="Medida corregida")
for (nom, (_, pred, _)), color in zip(modelos.items(), ["#777777","#486c85","#9b3957"]):
    ax[0].plot(B,pred,color=color,lw=.9,label=nom)
    ax[1].plot(B,y-pred,color=color,lw=.85,label=nom)
for a in ax:
    a.grid(alpha=.2)
    a.legend()
ax[1].axhline(0,color="#444444",lw=.6)
ax[0].set_ylabel("Señal escalada (u. a.)")
ax[1].set_ylabel("Residuo (u. a.)")
ax[1].set_xlabel("Campo (mT)")
fig.savefig("M600_comparacion_EPRaya.pdf")

