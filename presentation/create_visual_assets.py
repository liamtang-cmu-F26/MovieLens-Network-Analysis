"""Presentation-only visualizations of real reference ratings and graph exports.

No recommendation fitting or evaluation is rerun. The diffusion GIF normalizes
inside a small displayed excerpt and is explicitly an explanatory example.
"""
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
BG='#0C1724';FG='#F4F1E9';TEAL='#65D6C4';GOLD='#EDB96B';CORAL='#FF956F'
PALETTE=['#65D6C4','#EDB96B','#8DB7E8','#D68FCB','#FF956F','#A4C884','#9696DF','#DFD2B3']


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':FG,'axes.facecolor':BG,'figure.facecolor':BG})
    base=ROOT/'outputs/milestone2/communities/validation'
    nodes=pd.read_csv(base/'movie_graph_nodes.csv')
    edges=pd.read_csv(base/'movie_graph_edges.csv')
    # Equal samples of well-connected movies make all eight communities visible.
    selected=nodes.loc[nodes.community_id.ge(0)].sort_values(['community_id','graph_strength','movie_id'],ascending=[True,False,True]).groupby('community_id').head(60)
    ids=set(selected.movie_id)
    sub=edges.loc[edges.source.isin(ids)&edges.target.isin(ids)]
    graph=nx.from_pandas_edgelist(sub,'source','target',edge_attr='weight')
    graph.add_nodes_from(sorted(ids))
    pos=nx.spring_layout(graph,seed=755,iterations=80,weight='weight',k=.17)
    lookup=selected.set_index('movie_id')
    fig,ax=plt.subplots(figsize=(9,7))
    nx.draw_networkx_edges(graph,pos,ax=ax,edge_color='#A8C1D5',alpha=.07,width=.5)
    nx.draw_networkx_nodes(graph,pos,ax=ax,node_color=[PALETTE[int(lookup.loc[n,'community_id'])] for n in graph],node_size=[10+2*np.sqrt(lookup.loc[n,'graph_strength']) for n in graph],linewidths=0,alpha=.95)
    ax.axis('off');fig.subplots_adjust(0,0,1,1)
    fig.savefig(OUT/'reference-communities.png',dpi=180,facecolor=BG);plt.close(fig)
    selected[['movie_id','community_id','graph_strength']].to_csv(OUT/'community_visualization_nodes.csv',index=False)
    # The seed and visible movie titles are real MovieLens catalog entries.
    r=pd.read_csv(ROOT/'ml-1m/ratings.dat',sep='::',engine='python',names=['user_id','movie_id','rating','timestamp'])
    all_users=np.sort(r.user_id.unique()); perm=np.random.default_rng(755).permutation(all_users)
    target_ids=set(perm[int(.7*len(all_users)):])
    cutoff=int(pd.Timestamp('2000-12-02 14:52:18',tz='UTC').timestamp())
    from matplotlib.colors import ListedColormap
    observed=r.loc[~r.user_id.isin(target_ids)&r.timestamp.lt(cutoff)]
    shown_users=sorted(observed.user_id.unique())[:70]
    shown_movies=sorted(observed.movie_id.unique())[:110]
    matrix=observed.loc[observed.user_id.isin(shown_users)&observed.movie_id.isin(shown_movies)].pivot(index='user_id',columns='movie_id',values='rating').reindex(index=shown_users,columns=shown_movies).fillna(0)
    fig,ax=plt.subplots(figsize=(9,6))
    ax.imshow(matrix,aspect='auto',interpolation='nearest',cmap=ListedColormap([BG,'#4D4165','#6B648D','#8DB7E8',TEAL,GOLD]),vmin=0,vmax=5)
    ax.set(xticks=[],yticks=[]);ax.set_xlabel('110 movie IDs',color=FG,fontsize=15);ax.set_ylabel('70 reference users',color=FG,fontsize=15)
    for spine in ax.spines.values():spine.set_visible(False)
    fig.tight_layout();fig.savefig(OUT/'real-ratings-matrix.png',dpi=150,facecolor=BG,bbox_inches='tight');plt.close(fig)
    movie_ids=[1,260,1196,2571,589]
    titles=['Toy Story','Star Wars IV','Empire Strikes Back','The Matrix','Terminator 2']
    ref=r.loc[~r.user_id.isin(target_ids)&r.timestamp.lt(cutoff)&r.rating.ge(4)&r.movie_id.isin(movie_ids)]
    possible=set(ref.loc[ref.movie_id.eq(1),'user_id'])
    counts=ref.loc[ref.user_id.isin(possible)].groupby('user_id').size().sort_values(ascending=False,kind='stable')
    users=[]
    patterns=set()
    for uid in counts.loc[counts.between(2,4)].index:
        pattern=tuple(sorted(ref.loc[ref.user_id.eq(uid),'movie_id']))
        if pattern not in patterns:
            users.append(int(uid));patterns.add(pattern)
        if len(users)==3:break
    users=sorted(users)
    B=np.array([[int(((ref.user_id==u)&(ref.movie_id==m)).any()) for m in movie_ids] for u in users],float)
    user_resource=B[:,0]/B[:,0].sum()
    final=B.T@(user_resource/B.sum(axis=1))
    positions={'seed':(.08,.52)}|{f'u{i}':(.46,y) for i,y in enumerate([.8,.52,.24])}|{f'm{j}':(.86,y) for j,y in enumerate([.85,.63,.41,.19],1)}
    frames=[]
    stages=['A liked film supplies resource','Resource reaches shared viewers','Viewers spread resource to other films']
    for stage in range(3):
        for step in range(18):
            fig,ax=plt.subplots(figsize=(10,5.6));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
            ax.text(.03,.98,stages[stage],fontsize=17,weight='bold',va='top')
            t=step/17
            for i,u in enumerate(users):
                start,end=positions['seed'],positions[f'u{i}']
                ax.plot([start[0],end[0]],[start[1],end[1]],color='#34485A',lw=1.6)
                if stage==1:
                    pt=np.array(start)*(1-t)+np.array(end)*t
                    ax.scatter(*pt,s=80,color=GOLD,zorder=5)
                for j in range(1,5):
                    if B[i,j]:
                        a,b=positions[f'u{i}'],positions[f'm{j}']
                        ax.plot([a[0],b[0]],[a[1],b[1]],color='#34485A',lw=1.2)
                        if stage==2:
                            pt=np.array(a)*(1-t)+np.array(b)*t
                            ax.scatter(*pt,s=45,color=TEAL,zorder=5)
            for key,(x,y) in positions.items():
                is_seed=key=='seed';is_user=key.startswith('u')
                ax.scatter(x,y,s=650 if is_seed else 450,color=GOLD if is_seed else TEAL if is_user else '#8DB7E8',edgecolors=BG,linewidths=2,zorder=6)
                label='Toy Story' if is_seed else f'Reference U{users[int(key[1:])]}' if is_user else titles[int(key[1:])]
                ax.text(x,y-.085,label,fontsize=11,ha='center',va='top')
                if stage==2 and not is_seed and not is_user:
                    ax.text(x,y+.075,f'score {final[int(key[1:])]:.2f}',fontsize=11,ha='center',color=TEAL)
            ax.text(.03,.035,'Real 4–5-star rating links · normalized within this excerpt',fontsize=11,color='#A3B6C8')
            buf=io.BytesIO();fig.savefig(buf,format='png',dpi=110,facecolor=BG);plt.close(fig)
            frames.append(Image.open(buf).convert('RGB'))
    durations=[90]*len(frames)
    for i in [17,35,53]:durations[i]=1100
    frames[0].save(OUT/'diffusion-real-ratings.gif',save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False)
    frames[-1].save(OUT/'diffusion-final-frame.png')
    # A static overview for the research-question slide uses the same real links.
    frames[-1].save(OUT/'ratings-network-excerpt.png')
    ref.loc[ref.user_id.isin(users)].to_csv(OUT/'diffusion_excerpt_ratings.csv',index=False)
    print('Created community visualization and 54-frame real-ratings diffusion animation.')


if __name__=='__main__':main()
