import fs from 'node:fs';
// Apply to the existing 14-slide final deck through Artifact Session.
const NAVY='#0C1724',PAPER='#F7F4EE',WHITE='#F4F1E9',INK='#192E40',TEAL='#65D6C4',GOLD='#EDB96B';
const PALETTE=['#65D6C4','#EDB96B','#8DB7E8','#D68FCB','#FF956F','#A4C884','#9696DF','#DFD2B3'];
function box(s,x,y,w,h,v,size,color=WHITE,bold=false){const t=s.shapes.add({geometry:'textbox',fill:'none',line:{fill:'none',width:0},position:{left:x,top:y,width:w,height:h}});t.text=v;t.text.style={fontFamily:'Arial',fontSize:size,color,bold};return t;}
function edit(t,position,size,color,bold){t.position=position;t.text.style={fontFamily:'Arial',fontSize:size,color,...(bold===undefined?{}:{bold})};}
function image(s,root,name,position,alt){return s.images.add({blob:new Uint8Array(fs.readFileSync(root+'/presentation/assets/'+name)),contentType:name.endsWith('.gif')?'image/gif':'image/png',position,fit:'contain',alt});}

export async function redesign({presentation:p,input}){
 const root=input.root;
 const dark=new Set([0,1,3,4,7,8,11]);
 for(let i=input.start;i<=input.end;i++){
  const s=p.slides.getItem(i),isDark=dark.has(i),bg=isDark?NAVY:PAPER,fg=isDark?WHITE:INK;
  s.background.fill=bg;
  for(const [j,t] of s.shapes.items.entries()){
   t.text.style={fontFamily:'Arial',color:fg};
   if(j===0)t.text.style={fontSize:42,bold:true};
   else if(j===s.shapes.items.length-1)t.text.style={color:isDark?TEAL:'#087D79'};
  }
  for(const c of s.charts.items){
   c.chartFill=bg;c.plotAreaFill=bg;
   c.xAxis={textStyle:{fill:fg,fontSize:17},line:{fill:isDark?'#385168':'#B9C6CD',width:1}};
   c.yAxis={textStyle:{fill:fg,fontSize:17},majorGridlines:{fill:isDark?'#26394B':'#D9DFDF',width:1}};
   c.legend={textStyle:{fill:fg,fontSize:17}};
  }
  box(s,1180,676,52,24,String(i+1).padStart(2,'0'),15,isDark?'#8EA4B7':'#6B7D89');
 }
 if(input.start===0){
  let s=p.slides.getItem(0);
  s.images.add({blob:new Uint8Array(fs.readFileSync(root+'/presentation/assets/cinema-hero.png')),contentType:'image/png',position:{left:0,top:0,width:1280,height:720},fit:'cover',alt:'Decorative cinema projector and film reel; not research evidence'});
  const t=s.shapes.items[0],sub=s.shapes.items[1];
  t.text='Network-Aware\nMovie Recommendation';edit(t,{left:68,top:170,width:760,height:200},58,WHITE,true);
  sub.text='MovieLens 1M\nLiam Tang & Karthik Sridhar\n18-755 · Team 11 · December 2, 2026';edit(sub,{left:72,top:440,width:690,height:135},24,'#D7E7E8');
  t.bringToFront();sub.bringToFront();
  box(s,72,85,620,35,'FINAL PROJECT  /  NETWORKS IN THE REAL WORLD',16,GOLD,true);
  s.speakerNotes.append('\nVisual: decorative cinema artwork generated with the built-in Image Generation tool; not MovieLens data. Prompt and provenance: presentation/assets/README.md.');
  s=p.slides.getItem(1);
  s.shapes.items[0].text='Learning taste from a few ratings';
  edit(s.shapes.items[1],{left:68,top:170,width:430,height:160},31,WHITE,true);
  s.shapes.items[1].text='Can shared audience\npatterns improve\ntop-10 recommendations?';
  s.shapes.items[2].text='Item filtering compares films.\nDiffusion follows rating links.\nnode2vec learns graph context.';
  edit(s.shapes.items[2],{left:68,top:370,width:445,height:155},25,'#C0D0DE');
  edit(s.shapes.items[3],{left:68,top:595,width:1110,height:70},23,TEAL,true);
  image(s,root,'real-ratings-matrix.png',{left:540,top:150,width:670,height:405},'Real ratings for 70 reference users and 110 movie IDs, before validation cutoff');
  box(s,600,565,600,40,'REAL RATINGS EXCERPT · dark cells are unobserved',17,GOLD);
  s.speakerNotes.append('\nVisual: actual reference-user ratings strictly before the validation cutoff. First 70 reference-user IDs and 110 reference-catalog movie IDs. Dark cells are unobserved; this excerpt is not a global-density estimate.');
  s=p.slides.getItem(2);
  s.shapes.items[0].text='A time boundary keeps the evaluation honest';
  edit(s.shapes.items[0],{left:64,top:45,width:1150,height:90},40,INK,true);
  s.shapes.items[1].text='MovieLens 1M\n6,040 users · 3,706 rated films\n1,000,209 timestamped ratings';
  edit(s.shapes.items[1],{left:68,top:160,width:565,height:150},30,INK,true);
  edit(s.shapes.items[2],{left:68,top:365,width:1130,height:200},27,INK);
  edit(s.shapes.items[3],{left:68,top:600,width:1120,height:65},23,'#087D79',true);
  const rows=[['Reference user','Movie ID','Stars'],...input.excerpt.slice(0,4).map(r=>[String(r.user_id),String(r.movie_id),String(r.rating)])];
  const tab=s.tables.add({rows:5,columns:3,left:700,top:155,width:490,height:175,values:rows,columnWidths:[200,160,130]});
  tab.cells.block({row:0,column:0,rowCount:5,columnCount:3}).assign({fill:'#FFFFFF',textStyle:{fontSize:19,color:INK},margins:{left:12,right:8,top:5,bottom:5}});
  tab.cells.block({row:0,column:0,rowCount:1,columnCount:3}).assign({fill:INK,textStyle:{fontSize:19,color:WHITE,bold:true}});
  tab.borders.assign({fill:'#D9DFDF',width:1});
  s=p.slides.getItem(3);
  s.shapes.items[0].text='How recommendations move through the graph';
  edit(s.shapes.items[0],{left:64,top:45,width:1155,height:90},40,WHITE,true);
  s.shapes.items[1].text='Popularity — count likes\n\nItem cosine — compare films\n\nDiffusion\nBinary / weighted seeds\nWeighted seeds + transitions\n4★ = 1 · 5★ = 2 (weighted)\n\nnode2vec — learn movie vectors';
  edit(s.shapes.items[1],{left:68,top:160,width:410,height:415},23,WHITE);
  s.shapes.items[2].text='';
  image(s,root,'diffusion-real-ratings.gif',{left:480,top:170,width:740,height:415},'Animated resource flow from Toy Story to real shared reference viewers and other films; normalized within the excerpt');
  edit(s.shapes.items[3],{left:68,top:610,width:1130,height:65},22,TEAL,true);
  s.speakerNotes.append('\nAnimation: actual reference-user 4–5-star links in a small five-film excerpt. Diffusion is normalized within that displayed excerpt for explanation; these scores are not the full recommender output. Seed resource reaches users, then films; the seen seed is excluded from recommendations. The GIF loops; static previews may show one frame.');
  s=p.slides.getItem(4);
  image(s,root,'reference-communities.png',{left:40,top:145,width:650,height:430},'Actual induced reference graph of 480 well-connected films, 60 sampled from each of eight communities; colors are community labels');
  s.charts.items[0].position={left:715,top:155,width:510,height:285};
  s.charts.items[0].series.getItemAt(0).apply({name:'Movies',points:PALETTE.map((fill,idx)=>({idx,fill}))});
  s.charts.items[0].dataLabels={textStyle:{fill:WHITE,fontSize:17}};
  edit(s.shapes.items[1],{left:760,top:465,width:450,height:130},23,WHITE);
  s.shapes.items[1].text='C4 · 74% horror\nC5 · 64% children’s\nC6 · 53% action / 51% sci-fi';
  edit(s.shapes.items[2],{left:68,top:625,width:1130,height:60},20,TEAL,true);
  box(s,95,580,600,30,'GRAPH EXCERPT · 60 well-connected films per community',16,GOLD);
  s.speakerNotes.append('\nVisual: induced validation reference subgraph, 60 highest-strength movies per community, 480 total. Seeded spring layout is for illustration only. The bar chart retains full-community sizes. Sampling and layout do not change the reported modularity or memberships.');
 }
 if(input.start===5){
  p.slides.getItem(10).shapes.items[0].text='Coverage and recommendation popularity';
  for(const c of p.slides.getItem(10).charts.items){c.xAxis={textStyle:{fontSize:14,fill:INK}};}
  let s=p.slides.getItem(7);
  s.shapes.items[0].text='What the network adds';
  s.shapes.items[1].text='Interpretable audience communities\nA strong item-similarity baseline';
  edit(s.shapes.items[1],{left:68,top:155,width:1120,height:115},34,WHITE,true);
  box(s,68,285,480,100,'−17.18 pp',68,'#FF956F',true);
  box(s,600,295,580,95,'node2vec vs item cosine\n95% paired-user interval [−19.62, −14.86] pp',25,'#C0D0DE');
  edit(s.shapes.items[2],{left:68,top:440,width:1120,height:100},24,'#C0D0DE');
  edit(s.shapes.items[3],{left:68,top:585,width:1120,height:90},25,TEAL,true);
  s=p.slides.getItem(8);
  s.images.add({blob:new Uint8Array(fs.readFileSync(root+'/presentation/assets/cinema-hero.png')),contentType:'image/png',position:{left:0,top:0,width:1280,height:720},fit:'cover',alt:'Cinema background reused to close the presentation'});
  for(const shape of s.shapes.items)shape.bringToFront();
  edit(s.shapes.items[0],{left:64,top:45,width:1100,height:90},42,WHITE,true);
  edit(s.shapes.items[1],{left:68,top:175,width:740,height:285},25,WHITE);
  s.shapes.items[1].text='Liam Tang\nData protocol, reference network and communities\n\nKarthik Sridhar\nRecommenders, embeddings and evaluation';
  edit(s.shapes.items[2],{left:68,top:495,width:745,height:150},26,TEAL,true);
  s.shapes.items[2].text='Lessons learned\nDefine the split and seen-item rule clearly.\nInterpretability and accuracy are separate outcomes.';
 }
 if(!input.local)await p.render({slide:Array.from({length:input.end-input.start+1},(_,j)=>input.start+j)});
 return {restyled:[input.start+1,input.end+1],slides:p.slides.items.length};
}

// Final theme pass: every slide, including quantitative charts and backup tables.
export function applyDarkTheme(p){
 const colors={'Popularity':'#A7B7C8','Item cosine':TEAL,'Binary':'#8DB7E8','Binary diffusion':'#8DB7E8','Seed weights':GOLD,'Edge weights':'#D68FCB','node2vec':'#FF956F'};
 for(const [i,s] of p.slides.items.entries()){
  s.background.fill=NAVY;
  for(const [j,t] of s.shapes.items.entries()){
   const content=t.text.toString();
   let color=WHITE;
   if(content.startsWith('FINAL PROJECT'))color=GOLD;
   else if(/^\d{2}$/.test(content))color='#91A8BC';
   else if(content.startsWith('GRAPH EXCERPT')||content.startsWith('REAL RATINGS'))color=GOLD;
   else if(content==='−17.18 pp')color='#FF956F';
   else if(j>0&&(/^(Full-history|Full history|Same 321|Shared popularity|142 validation|Validation graph|Next:|Pruning changes|321 users|We test|Lessons learned)/.test(content)))color=TEAL;
   t.text.style={color};
  }
  for(const c of s.charts.items){
   c.chartFill=NAVY;c.plotAreaFill=NAVY;
   c.xAxis={textStyle:{fill:WHITE,fontSize:i===10?14:17},line:{fill:'#40566B',width:1}};
   c.yAxis={textStyle:{fill:WHITE,fontSize:17},majorGridlines:{fill:'#2B4054',width:1},line:{fill:'#40566B',width:1}};
   c.legend={textStyle:{fill:WHITE,fontSize:17}};
   c.dataLabels={textStyle:{fill:WHITE,fontSize:17}};
   for(const series of c.series.items){
    const color=colors[series.name];
    if(color){series.line={fill:color,width:3};series.fill=color;}
    else if(i===10)series.fill=TEAL;
   }
  }
  const rowCount=i===2?5:i===12?7:0;
  if(rowCount)for(const table of s.tables.items){
   for(let r=0;r<rowCount;r++)table.cells.block({row:r,column:0,rowCount:1,columnCount:3}).assign({fill:r===0?'#263D52':r%2?'#122333':'#192E40',textStyle:{color:WHITE,bold:r===0}});
   table.borders.assign({fill:'#354D62',width:1,style:'solid'});
  }
 }
}

export function addWalkAnimation(p,root){
 const s=p.slides.getItem(11);
 s.shapes.items[0].text='How node2vec learns graph context';
 edit(s.shapes.items[0],{left:64,top:45,width:1150,height:85},42,WHITE,true);
 s.shapes.items[1].text='Walk contexts → movie vectors\n\np=1 · q=2 (chosen on validation)\n32 dimensions · window 5\n10 walks/movie × 40 steps\n5 epochs · one worker\nSeeds 755, 756, 757';
 edit(s.shapes.items[1],{left:68,top:155,width:550,height:300},25,WHITE);
 s.shapes.items[2].text='Test graph\n3,606 films · 50,040 edges\n3,115 embedded films · 491 isolates';
 edit(s.shapes.items[2],{left:68,top:475,width:560,height:115},26,WHITE,true);
 image(s,root,'node2vec-real-walk.gif',{left:650,top:155,width:560,height:440},'Animated actual weighted node2vec walk on the validation reference movie graph, p=1 q=2; one illustrative walk, not a learned embedding');
 s.speakerNotes.append('\nAnimation: one actual weighted second-order walk on the validation reference graph, p=1, q=2 and seed 755. Gold movement shows the current step; node colors identify movie communities for display only. Community labels never enter walk training. The small displayed neighborhood is an induced excerpt; transition probabilities use the full reference graph. This is an explanation of walk sampling, not an embedding fit or an accuracy result. Source: presentation/assets/node2vec_walk.csv and create_walk_animation.py.');
}
