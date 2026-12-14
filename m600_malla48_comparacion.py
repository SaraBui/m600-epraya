from pathlib import Path
s=Path('m600_epraya_refinamiento_linea.py').read_text(encoding='utf-8-sig')
exec(s.split('# %% Ajuste exploratorio')[0])
M=48
fe=perfil(2.5,[2.,2.,2.],9.,M,d=[40000.,40000./3])
def calc(p):
    gz,az,hg=p
    cu=perfil(.5,[2.0765,2.0765,gz],[4.2614,hg],M,a=[3.15,3.15,az])
    f=np.sign(cu[regiones['Dominante']]@y[regiones['Dominante']])
    X=f*np.column_stack((cu,fe))
    pred=X@nnls(X,y)[0]
    return np.array([np.sqrt(np.mean((y[m]-pred[m])**2)) for m in regiones.values()]),pred
p0=(2.417,381.5,.7)
opts=[p0,(2.4215,386.49,0),(2.417,381.5,.4),(2.417,381.5,.9),(2.417,377,.7),(2.417,384,.7),(2.414,381.5,.7),(2.420,381.5,.7)]
results=[]
for p in opts:
    e,pred=calc(p);results.append((p,e,pred))
    print(p,e,flush=True)
ref=results[0]
best=min((r for r in results if np.all(r[1][2:4]<=ref[1][2:4])),key=lambda r:r[1][0])
print('ELEGIDO',best[:2],flush=True)
import csv
with open('M600_malla48_comparacion.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['g paralelo','A paralelo MHz','Ancho gaussiano mT',*regiones])
    for p,e,_ in results:w.writerow([*p,*e])
fig,axs=plt.subplots(2,1,figsize=(7,4.5),sharex=True,layout='constrained')
axs[0].plot(B,y,c='#202020',lw=.85,label='M600 experimental')
axs[0].plot(B,best[2],c='#9b3957',lw=.95,ls='--',label='EPRaya: Cu(II) axial + Fe(III)')
axs[1].plot(B,y-best[2],c='#9b3957',lw=.85)
axs[1].axhline(0,c='#666666',lw=.6)
axs[0].set(ylabel='Señal escalada (u. a.)',title='Ajuste de todo el barrido (4096 puntos)')
axs[1].set(xlabel='Campo magnético (mT)',ylabel='Residuo (u. a.)')
for a in axs:a.grid(alpha=.17)
axs[0].legend()
fig.savefig('M600_ajuste_global_figura.pdf')
