# %% 1. Cargar el primer barrido y marcar regiones de fondo
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation

nombre = "M600_85K_ 18mW.dat"
candidatos = [Path(nombre), Path("m600_originales") / nombre]
archivo = next((p for p in candidatos if p.is_file()), None)
if archivo is None:
    raise FileNotFoundError(f"Coloca {nombre} junto a este cuaderno.")
datos = np.loadtxt(archivo, usecols=(2, 3), max_rows=4096)
campo = datos[:, 0] / 10  # G a mT
senal = datos[:, 1] * 1e6  # Solo cambia la escala de presentación.
assert len(campo) == 4096 and np.all(np.diff(campo) > 0)
paso = np.median(np.diff(campo))
ventanas = [(105, 125), (460, 554.9)]
mascaras = [(campo >= a) & (campo <= b) for a, b in ventanas]
paleta = ["#426b86", "#9b3957"]
fondo = mascaras[0] | mascaras[1]
base = np.polyval(np.polyfit(campo[fondo], senal[fondo], 1), campo)

# %% 2. Ampliar ambos extremos y medir la correlación
# Cada tendencia local se resta solo para estimar fluctuaciones.
# Para corregir el espectro se conserva la recta global calculada arriba.
fig, ax = plt.subplot_mosaic([["barrido", "barrido"], ["izq", "der"], ["acf", "acf"]],
                             figsize=(10, 8.1), layout="constrained")
ax["barrido"].plot(campo, senal, color="#222222", lw=.85, label="Señal experimental")
ax["barrido"].plot(campo, base, color="#666666", ls="--", lw=1.25, label="Recta de fondo")
ax["barrido"].set(title="M600 · Barrido original y ventanas de diagnóstico", ylabel="Señal escalada")
ax["barrido"].legend(loc="lower right")
resultados = []
for clave, (lo, hi), m, color in zip(("izq", "der"), ventanas, mascaras, paleta):
    ax["barrido"].axvspan(lo, hi, color=color, alpha=.22)
    B = campo[m]
    s = senal[m]
    z = s - np.polyval(np.polyfit(B, s, 1), B)
    sigma = median_abs_deviation(z, scale="normal")
    diferencias = median_abs_deviation(np.diff(z), scale="normal") / np.sqrt(2)
    saltos = np.arange(1, 51)
    autocor = np.array([np.corrcoef(z[:-k], z[k:])[0, 1] for k in saltos])
    ax[clave].plot(B, z, color=color, lw=.8)
    ax[clave].axhspan(-sigma, sigma, color=color, alpha=.14)
    # Misma escala vertical en ambos paneles para comparar amplitudes.
    ax[clave].set(title=f"{lo:g}–{hi:g} mT · {len(B)} puntos",
                  xlabel="Campo (mT)", ylabel="Fluctuación residual", ylim=(-.26, .26))
    ax["acf"].plot(saltos * paso, autocor, color=color, label=f"{lo:g}–{hi:g} mT")
    ax["acf"].scatter([paso], [autocor[0]], color=color)
    resultados.append((lo, hi, len(B), sigma, diferencias, autocor[0]))
    print(f"{lo:g}–{hi:g} mT | N={len(B)} | MAD escalada={sigma:.5f} | "
          f"MAD de diferencias / √2={diferencias:.5f} | r(1)={autocor[0]:.3f}")
ax["acf"].set(title="Autocorrelación de las fluctuaciones", xlabel="Separación de campo (mT)",
              ylabel="Correlación")
ax["acf"].legend()
for panel in ax.values():
    panel.grid(alpha=.18)
for clave in ("izq", "der", "acf"):
    ax[clave].axhline(0, color="#777777", lw=.6)
fig.savefig("M600_diagnostico_grafico_ruido.pdf", bbox_inches="tight")
fig.savefig("M600_diagnostico_grafico_ruido.png", dpi=170, bbox_inches="tight")

# %% 3. Comprobar cuánto depende la corrección de las ventanas elegidas
fig2, a = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
alternativas = {
    "Original": ventanas,
    "Más estrechas": [(105, 120), (490, 554.9)],
    "Más amplias": [(105, 130), (440, 554.9)],
}
for etiqueta, rangos in alternativas.items():
    m = np.logical_or.reduce([(campo >= l) & (campo <= r) for l, r in rangos])
    alternativa = np.polyval(np.polyfit(campo[m], senal[m], 1), campo)
    a[0].plot(campo, alternativa - base, label=etiqueta)
    vista = (campo >= 350) & (campo <= 554.9)
    a[1].plot(campo[vista], (senal - alternativa)[vista], label=etiqueta, lw=.9)
a[0].set(title="Cuánto cambia la recta de fondo", ylabel="Diferencia frente a la original")
a[1].set(title="Campo alto después de corregir la línea base", ylabel="Señal corregida")
for panel in a:
    panel.set_xlabel("Campo (mT)")
    panel.axhline(0, color="#777777", lw=.6)
    panel.grid(alpha=.18)
    panel.legend()
fig2.savefig("M600_prueba_linea_base.pdf", bbox_inches="tight")
plt.show()

