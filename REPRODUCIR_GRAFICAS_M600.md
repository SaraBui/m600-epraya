# Reproducir las gráficas de M600

Coloca el archivo DAT original y los guiones en la raíz del repositorio. Instala las dependencias con `python -m pip install -r requirements.txt`. Cada guion se puede ejecutar desde esa carpeta con `python nombre_del_guion.py`.

| Guion | Gráfica o resultado |
| --- | --- |
| `m600_ruido_diagnostico.py` | Diagnóstico del ruido, autocorrelación y sensibilidad a la línea base |
| `m600_epraya_ajuste_global.py` | Comparación inicial de los perfiles de Cu(II) y Fe(III) en todo el barrido |
| `m600_epraya_ruido_modelos.py` | Comparación isotrópica, axial y rómbica sobre el barrido completo |
| `m600_epraya_refinamiento_linea.py` | Búsqueda del refinamiento axial y comparación de residuos |
| `m600_robustez_resultados.py` | Figura 9 y RMSE para tres mallas y tres correcciones de fondo |
| `m600_malla48_comparacion.py` | Figura 8 y tabla de candidatos sobre la malla 48 |

Las figuras 8 y 9 usan los 4096 puntos del primer barrido. La figura 9 incluye acercamientos de la misma simulación global. El cuaderno `M600_robustez_resultados_comentado.ipynb` incluye los resultados de robustez ya ejecutados.
