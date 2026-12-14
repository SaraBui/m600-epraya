from pathlib import Path
s=Path('m600_epraya_refinamiento_linea.py').read_text(encoding='utf-8-sig')
exec(s.split('# %% Ajuste exploratorio')[0])
import csv
casos={'Axial previo':(2.4215,386.49,0.),'Axial refinado':(2.417,381.5,.7)}
bases={'Original':((105,125),(460,554.9)),'Estrecha':((105,120),(490,554.9)),'Amplia':((105,130),(440,554.9))}
resultados=[]
curvas={}
for M in (24,36,48):
    fe=perfil(2.5,[2.,2.,2.],9.,M,d=[40000.,40000./3])
    for nombre,(gz,az,hg) in casos.items():
        cu=perfil(.5,[2.0765,2.0765,gz],[4.2614,hg],M,a=[3.15,3.15,az])
        fase=np.sign(cu[regiones['Dominante']]@y[regiones['Dominante']])
        X=fase*np.column_stack((cu,fe))
        for bn,ws in bases.items():
            rawy=raw[:,1]*1e6
            mask=np.logical_or.reduce([(B>=a)&(B<=b) for a,b in ws])
            dato=rawy-np.polyval(np.polyfit(B[mask],rawy[mask],1),B)
            pred=X@nnls(X,dato)[0]
            r=dato-pred
            fila=[M,bn,nombre,*[float(np.sqrt(np.mean(r[m]**2))) for m in regiones.values()]]
            resultados.append(fila)
            print(fila,flush=True)
            if bn=='Original':
                curvas[M,nombre]=dato,pred,r
with open('M600_robustez_resultados.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['Malla','Linea base','Modelo',*regiones])
    w.writerows(resultados)
fig,ax=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
dato,_,_=curvas[48,'Axial previo']
for a,lim,title in zip(ax.flat,[None,(255,308),(312,331),(104,555)],['Barrido completo','Cuarteto','Rasgo dominante','Residuo del barrido']):
    if a is not ax[1,1]:
        a.plot(B,dato,color='#202020',lw=.9,label='M600 experimental')
    for nombre,color,estilo in [('Axial previo','#426b86','--'),('Axial refinado','#9b3957','-')]:
        _,p,r=curvas[48,nombre]
        a.plot(B,r if a is ax[1,1] else p,color=color,ls=estilo,lw=.9,label=nombre)
    if lim:
        a.set_xlim(*lim)
        if a is not ax[1,1]:
            m=(B>=lim[0])&(B<=lim[1])
            v=np.concatenate([dato[m],*[curvas[48,n][1][m] for n in casos]])
            p=.08*np.ptp(v)
            a.set_ylim(v.min()-p,v.max()+p)
    a.set(title=title,xlabel='Campo magnético (mT)',ylabel='Señal escalada (u. a.)')
    a.grid(alpha=.2)
ax[0,0].legend(fontsize=8)
ax[1,1].axhline(0,color='#555555',lw=.6)
fig.suptitle('M600 · Comparación en EPRaya, malla angular 48')
fig.savefig('M600_robustez_resultados.pdf')

