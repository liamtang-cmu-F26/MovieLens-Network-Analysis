"""Animate one actual weighted node2vec walk; no model fitting or evaluation."""
from pathlib import Path
import io
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'presentation/assets'
BG='#0C1724';FG='#F4F1E9';GOLD='#EDB96B'
PALETTE=['#65D6C4','#EDB96B','#8DB7E8','#D68FCB','#FF956F','#A4C884','#9696DF','#DFD2B3']


def main():
    base=ROOT/'outputs/milestone2/communities/validation'
    nodes=pd.read_csv(base/'movie_graph_nodes.csv').set_index('movie_id')
    edges=pd.read_csv(base/'movie_graph_edges.csv')
    graph=nx.from_pandas_edgelist(edges,'source','target',edge_attr='weight')
    rng=np.random.default_rng(755)
    walk=[1]
    for _ in range(7):
        current=walk[-1];previous=walk[-2] if len(walk)>1 else None
        neighbors=sorted(graph[current])
        mass=np.array([graph[current][x]['weight']*(1 if previous is None or x==previous or graph.has_edge(previous,x) else .5) for x in neighbors])
        walk.append(int(rng.choice(neighbors,p=mass/mass.sum())))
    # Real local context only; a visual excerpt, not the complete training graph.
    shown=set(walk)
    for v in walk:
        shown.update(sorted(graph[v],key=lambda x:(-graph[v][x]['weight'],x))[:5])
    sub=graph.subgraph(sorted(shown)).copy()
    pos=nx.spring_layout(sub,seed=755,k=.4,iterations=100,weight='weight')
    frames=[];durations=[]
    for k in range(len(walk)-1):
        for f in range(12):
            fig,ax=plt.subplots(figsize=(8,6.2),facecolor=BG)
            ax.set_facecolor(BG);ax.axis('off')
            nx.draw_networkx_edges(sub,pos,ax=ax,edge_color='#63839C',alpha=.2,width=.8)
            nx.draw_networkx_nodes(sub,pos,ax=ax,node_color=[PALETTE[int(nodes.loc[v,'community_id'])] for v in sub],node_size=45,linewidths=0,alpha=.8)
            for j in range(k):
                a,b=pos[walk[j]],pos[walk[j+1]]
                ax.plot([a[0],b[0]],[a[1],b[1]],color=GOLD,lw=2,alpha=.55)
            a,b=pos[walk[k]],pos[walk[k+1]];t=f/11
            pt=(1-t)*a+t*b
            ax.scatter(*pt,s=650,color=GOLD,alpha=.12,zorder=8)
            ax.scatter(*pt,s=150,color=GOLD,edgecolor=FG,linewidth=1,zorder=9)
            for v in set(walk):
                x,y=pos[v];ax.text(x,y+.05,str(v),color=FG,fontsize=9,ha='center')
            movie=walk[k+1] if f==11 else walk[k]
            title=nodes.loc[movie,'title']
            title=title if len(title)<44 else title[:41]+'...'
            fig.text(.08,.94,'One walk through real movie links',color=FG,fontsize=16,weight='bold')
            fig.text(.08,.07,f'Step {k+1}/7 · {title}',color=GOLD,fontsize=12)
            fig.text(.08,.025,'p=1 · q=2 · cosine edge weights · reference graph excerpt',color='#A3B6C8',fontsize=10)
            fig.subplots_adjust(left=.04,right=.96,bottom=.13,top=.9)
            buf=io.BytesIO();fig.savefig(buf,format='png',dpi=105,facecolor=BG);plt.close(fig)
            frames.append(Image.open(buf).convert('RGB'));durations.append(75 if f<11 else 550)
    frames[0].save(OUT/'node2vec-real-walk.gif',save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False)
    frames[-1].save(OUT/'node2vec-walk-final.png')
    pd.DataFrame([{'step':i,'movie_id':v,'title':nodes.loc[v,'title']} for i,v in enumerate(walk)]).to_csv(OUT/'node2vec_walk.csv',index=False)
    print('Saved real node2vec walk GIF:',walk)


if __name__=='__main__':main()
