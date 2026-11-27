from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

VERSION = '0.1.0'
STRATEGIES = ('Random walk', 'Odor gradient', 'Gradient + memory', 'BFS oracle')
COLORS = {'bg':'#080d15','panel':'#101923','line':'#263544','text':'#e5edf5',
          'muted':'#91a7bb','accent':'#4ce6c5','gold':'#ffc96b','wall':'#273747'}
DIRS = ((1,0),(0,1),(-1,0),(0,-1))
SIZES = {'Small': (21,15), 'Medium': (31,21), 'Large': (41,25)}


def neighbors(p):
    x,y = p
    return [(x+dx,y+dy) for dx,dy in DIRS]


class Maze:
    def __init__(self, width=31, height=21, seed=24, loops=0.12):
        if width < 7 or height < 7 or width % 2 == 0 or height % 2 == 0:
            raise ValueError('Maze dimensions must be odd and at least 7')
        if not 0 <= loops <= 1:
            raise ValueError('loops must be in [0,1]')
        self.width, self.height, self.seed, self.loops = width,height,seed,loops
        self.start, self.goal = (1,1), (width-2,height-2)
        rng = random.Random(seed)
        self.cells = {self.start}
        stack = [self.start]
        while stack:
            x,y = stack[-1]
            choices = [(x+2*dx,y+2*dy) for dx,dy in DIRS
                       if 0 < x+2*dx < width-1 and 0 < y+2*dy < height-1
                       and (x+2*dx,y+2*dy) not in self.cells]
            if not choices:
                stack.pop(); continue
            q = rng.choice(choices)
            self.cells.update((q,((x+q[0])//2,(y+q[1])//2)))
            stack.append(q)
        candidates = []
        for y in range(1,height-1):
            for x in range(1,width-1):
                if (x,y) in self.cells: continue
                if ((x-1,y) in self.cells and (x+1,y) in self.cells) or ((x,y-1) in self.cells and (x,y+1) in self.cells):
                    candidates.append((x,y))
        rng.shuffle(candidates)
        self.cells.update(candidates[:round(len(candidates)*loops)])
        self.adj = {p:tuple(q for q in neighbors(p) if q in self.cells) for p in sorted(self.cells)}
        self.distance = {self.goal:0}
        queue = deque([self.goal])
        while queue:
            p = queue.popleft()
            for q in self.adj[p]:
                if q not in self.distance:
                    self.distance[q] = self.distance[p]+1; queue.append(q)
        self.shortest = self.distance[self.start]


class OdorField:
    def __init__(self, maze, retention=0.94, iterations=1600, tolerance=1e-7):
        if not 0 < retention < 1:
            raise ValueError('retention must be between zero and one')
        self.retention = retention
        values = {p:math.exp(-0.4*maze.distance[p]) for p in maze.cells}
        values[maze.goal] = 1.0
        order = sorted(maze.cells, key=lambda p:(maze.distance[p],p))
        residual = float('inf')
        for i in range(iterations):
            residual = 0.0
            for p in order:
                if p == maze.goal: continue
                old = values[p]
                new = retention * sum(values[q] for q in maze.adj[p]) / len(maze.adj[p])
                values[p] = new
                residual = max(residual,abs(new-old)/max(new,old,1e-300))
            if residual < tolerance: break
        self.values = values
        self.iterations = i+1
        self.residual = residual
        self.log = {p:math.log(max(v,1e-300)) for p,v in values.items()}
        self.min_log = min(self.log.values())

    def level(self,p):
        return (self.log[p]-self.min_log)/max(1e-12,-self.min_log)


@dataclass(frozen=True)
class Result:
    strategy: str
    maze_seed: int
    trial_seed: int
    width: int
    height: int
    noise: float
    memory: float
    retention: float
    loops: float
    success: bool
    steps: int
    unique: int
    revisits: int
    dead_ends: int
    shortest: int
    efficiency: float
    step_limit: int


class Agent:
    def __init__(self, maze, field, strategy='Gradient + memory', seed=24,
                 noise=0.22, memory=0.75, limit=2000):
        if strategy not in STRATEGIES: raise ValueError('Unknown strategy')
        if noise < 0 or memory < 0 or limit < 1: raise ValueError('Invalid parameters')
        self.maze,self.field,self.strategy,self.seed = maze,field,strategy,seed
        self.noise,self.memory,self.limit = noise,memory,limit
        self.rng = random.Random(seed)
        self.pos = maze.start
        self.path = [self.pos]
        self.visits = Counter({self.pos:1})
        self.odor_history = [field.log[self.pos]]
        self.dead_ends = 0

    @property
    def steps(self): return len(self.path)-1
    @property
    def success(self): return self.pos == self.maze.goal
    @property
    def done(self): return self.success or self.steps >= self.limit

    def step(self):
        if self.done: return
        opts = self.maze.adj[self.pos]
        if self.strategy == 'Random walk':
            q = self.rng.choice(opts)
        elif self.strategy == 'BFS oracle':
            q = min(opts,key=self.maze.distance.__getitem__)
        else:
            def score(p):
                value = self.field.log[p] + self.rng.gauss(0,self.noise)
                if self.strategy == 'Gradient + memory':
                    value -= self.memory * math.log1p(self.visits[p])
                return value
            q = max(opts,key=score)
        self.pos = q
        self.path.append(q)
        self.visits[q] += 1
        self.odor_history.append(self.field.log[q])
        if len(self.maze.adj[q]) == 1 and q != self.maze.goal:
            self.dead_ends += 1

    def run(self):
        while not self.done: self.step()
        return self.result()

    def result(self):
        return Result(self.strategy,self.maze.seed,self.seed,self.maze.width,self.maze.height,
                      self.noise,self.memory,self.field.retention,self.maze.loops,self.success,self.steps,len(self.visits),
                      len(self.path)-len(self.visits),self.dead_ends,self.maze.shortest,
                      self.maze.shortest/max(1,self.steps) if self.success else 0.0,self.limit)


def summarize(results):
    rows = []
    for strategy in STRATEGIES:
        group = [r for r in results if r.strategy == strategy]
        if not group: continue
        successful = [r for r in group if r.success]
        rows.append((strategy,len(group),100*len(successful)/len(group),
                     statistics.mean(r.steps for r in successful) if successful else None,
                     statistics.mean(r.revisits for r in group),
                     100*statistics.mean(r.efficiency for r in group)))
    return rows


def blend(a,b,t):
    t = min(1,max(0,t))
    return '#'+''.join(f'{round(int(a[i:i+2],16)*(1-t)+int(b[i:i+2],16)*t):02x}' for i in (1,3,5))


def heat(t):
    if t < .58: return blend('#122333','#13776e',t/.58)
    return blend('#13776e','#f4bd60',(t-.58)/.42)


class Lab(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('NESTIMS • Drosophila Maze | NS-024')
        self.geometry('1320x870'); self.minsize(1000,720)
        self.configure(bg=COLORS['bg'])
        self.running=False; self.batch_running=False; self.results=[]; self.recorded=False
        self.strategy=tk.StringVar(value=STRATEGIES[2]); self.size=tk.StringVar(value='Medium')
        self.seed=tk.StringVar(value='24'); self.trial=tk.StringVar(value='24')
        self.speed=tk.DoubleVar(value=18); self.noise=tk.DoubleVar(value=.20)
        self.memory=tk.DoubleVar(value=.75); self.show_heat=tk.BooleanVar(value=True)
        self.show_trail=tk.BooleanVar(value=True); self.show_oracle=tk.BooleanVar(value=False)
        self.status=tk.StringVar(value='READY'); self.detail=tk.StringVar(value='Local odor sensing • memory enabled')
        self._setup_style(); self._build(); self.new_maze()
        self.bind('<space>',lambda e:self.toggle() if not isinstance(e.widget,(tk.Entry,ttk.Entry,ttk.Combobox)) else None)
        self.bind('<Escape>',lambda e:self.pause())
        self._tick()

    def _setup_style(self):
        s=ttk.Style(self); s.theme_use('clam')
        s.configure('TCombobox',fieldbackground='#152331',background='#263544',foreground=COLORS['text'],arrowcolor=COLORS['text'],bordercolor=COLORS['line'],padding=5)
        s.map('TCombobox',fieldbackground=[('readonly','#152331')],foreground=[('readonly',COLORS['text'])],selectbackground=[('readonly','#152331')],selectforeground=[('readonly',COLORS['text'])])
        s.configure('Treeview',background=COLORS['panel'],fieldbackground=COLORS['panel'],foreground=COLORS['text'],borderwidth=0,rowheight=26,font=('Segoe UI',9))
        s.configure('Treeview.Heading',background='#203040',foreground=COLORS['muted'],relief='flat',font=('Segoe UI',9,'bold'))
        s.map('Treeview',background=[('selected','#26575a')])

    def label(self,parent,text='',size=10,fg=None,bold=False,bg=None,**kw):
        return tk.Label(parent,text=text,font=('Segoe UI',size,'bold' if bold else 'normal'),fg=fg or COLORS['text'],bg=bg or COLORS['panel'],anchor='w',**kw)

    def button(self,parent,text,command,primary=False):
        b=tk.Button(parent,text=text,command=command,bg=COLORS['accent'] if primary else '#1c2b39',fg='#061411' if primary else COLORS['text'],activebackground='#8bf6df' if primary else '#34495c',activeforeground='#061411' if primary else COLORS['text'],relief='flat',bd=0,padx=10,pady=8,font=('Segoe UI',10,'bold'),cursor='hand2')
        return b

    def section(self,parent,text):
        self.label(parent,text.upper(),9,COLORS['accent'],True).pack(fill='x',pady=(12,5))

    def _build(self):
        header=tk.Frame(self,bg=COLORS['bg']);header.pack(fill='x',padx=24,pady=(18,12))
        self.label(header,'NESTIMS  /  INFOTECH  /  NS-024',10,COLORS['accent'],True,COLORS['bg']).pack(anchor='w')
        line=tk.Frame(header,bg=COLORS['bg']);line.pack(fill='x')
        self.label(line,'DROSOPHILA  /  MAZE',26,bold=True,bg=COLORS['bg']).pack(side='left')
        self.label(line,'RESEARCH PHASE III   •   v'+VERSION,10,COLORS['muted'],bg=COLORS['bg']).pack(side='right')
        self.label(header,'BIO-INSPIRED NAVIGATION LAB  ·  ODOR / MEMORY / EXPLORATION',10,COLORS['muted'],bg=COLORS['bg']).pack(anchor='w')
        body=tk.Frame(self,bg=COLORS['bg']);body.pack(fill='both',expand=True,padx=24,pady=(0,12));body.columnconfigure(0,weight=1);body.rowconfigure(0,weight=1)
        left=tk.Frame(body,bg=COLORS['panel'],highlightthickness=1,highlightbackground=COLORS['line']);left.grid(row=0,column=0,sticky='nsew',padx=(0,12));left.rowconfigure(1,weight=1);left.columnconfigure(0,weight=1)
        top=tk.Frame(left,bg=COLORS['panel']);top.grid(row=0,column=0,sticky='ew',padx=14,pady=10)
        self.label(top,'01   /   SIMULATION FIELD',11,bold=True).pack(side='left');self.label(top,textvariable=self.status,fg=COLORS['accent'],bold=True).pack(side='right')
        self.board=tk.Canvas(left,bg='#0a111b',highlightthickness=0);self.board.grid(row=1,column=0,sticky='nsew',padx=12)
        self.board.bind('<Configure>',lambda e:self.draw_board());self.board.bind('<Motion>',self.hover)
        self.legend=tk.Canvas(left,bg=COLORS['panel'],height=42,highlightthickness=0);self.legend.grid(row=2,column=0,sticky='ew',padx=14);self.legend.bind('<Configure>',lambda e:self.draw_legend())
        self.label(left,textvariable=self.detail,fg=COLORS['muted']).grid(row=3,column=0,sticky='ew',padx=14,pady=(0,8))
        bottom=tk.Frame(left,bg=COLORS['panel']);bottom.grid(row=4,column=0,sticky='ew',padx=14,pady=(3,12))
        self.metrics={}
        for i,name in enumerate(('STEPS','UNIQUE','REVISITS','SHORTEST','EFFICIENCY')):
            box=tk.Frame(bottom,bg='#152331');box.pack(side='left',fill='both',expand=True,padx=(0 if i==0 else 4,0));self.label(box,name,8,COLORS['muted'],True,'#152331').pack(anchor='w',padx=9,pady=(6,0));v=self.label(box,'–',20,COLORS['text'],True,'#152331');v.pack(anchor='w',padx=9,pady=(0,6));self.metrics[name]=v
        right=tk.Frame(body,bg=COLORS['panel'],width=320,highlightthickness=1,highlightbackground=COLORS['line']);right.grid(row=0,column=1,sticky='ns');right.grid_propagate(False);right.pack_propagate(False)
        scroll=tk.Canvas(right,bg=COLORS['panel'],highlightthickness=0,width=300);scroll.pack(side='left',fill='both',expand=True)
        bar=ttk.Scrollbar(right,orient='vertical',command=scroll.yview);bar.pack(side='right',fill='y');scroll.configure(yscrollcommand=bar.set)
        controls=tk.Frame(scroll,bg=COLORS['panel']);win=scroll.create_window((0,0),window=controls,anchor='nw');controls.bind('<Configure>',lambda e:scroll.configure(scrollregion=scroll.bbox('all')));scroll.bind('<Configure>',lambda e:scroll.itemconfigure(win,width=e.width))
        p=tk.Frame(controls,bg=COLORS['panel']);p.pack(fill='both',padx=14,pady=8)
        self.section(p,'02 / Agent')
        combo=ttk.Combobox(p,textvariable=self.strategy,values=STRATEGIES,state='readonly');combo.pack(fill='x');combo.bind('<<ComboboxSelected>>',lambda e:self.reset_agent())
        self.section(p,'03 / Run control')
        row=tk.Frame(p,bg=COLORS['panel']);row.pack(fill='x');self.play=self.button(row,'Start',self.toggle,True);self.play.pack(side='left',fill='x',expand=True);self.button(row,'Step',self.single_step).pack(side='left',fill='x',expand=True,padx=5);self.button(row,'Reset',self.reset_agent).pack(side='left',fill='x',expand=True)
        self.section(p,'04 / Research')
        self.button(p,'Compare 4 strategies × 20 trials',self.batch).pack(fill='x');self.button(p,'Export experiment data',self.export).pack(fill='x',pady=5)
        self.section(p,'05 / Parameters')
        for name,var,lo,hi,res in [('Speed (steps/s)',self.speed,1,100,1),('Sensor noise (log scale)',self.noise,0,1.5,.05),('Memory penalty',self.memory,0,2,.05)]:
            self.label(p,name,9,COLORS['muted']).pack(fill='x');scale=tk.Scale(p,variable=var,from_=lo,to=hi,resolution=res,orient='horizontal',bg=COLORS['panel'],fg=COLORS['text'],troughcolor='#293b4d',highlightthickness=0,activebackground=COLORS['accent'],sliderrelief='flat',length=200);scale.pack(fill='x')
            if var is not self.speed: scale.bind('<ButtonRelease-1>',lambda e:self.reset_agent())
        self.section(p,'06 / Environment')
        row=tk.Frame(p,bg=COLORS['panel']);row.pack(fill='x');ttk.Combobox(row,textvariable=self.size,values=list(SIZES),state='readonly',width=9).pack(side='left',fill='x',expand=True)
        for title,var in [('Maze seed',self.seed),('Trial seed',self.trial)]:
            r=tk.Frame(p,bg=COLORS['panel']);r.pack(fill='x',pady=(5,0));self.label(r,title,9,COLORS['muted']).pack(side='left');tk.Entry(r,textvariable=var,bg='#152331',fg=COLORS['text'],insertbackground=COLORS['text'],relief='flat',width=12).pack(side='right',ipady=4)
        row=tk.Frame(p,bg=COLORS['panel']);row.pack(fill='x',pady=7);self.button(row,'Generate',self.new_maze).pack(side='left',fill='x',expand=True);self.button(row,'Random seed',self.random_maze).pack(side='left',fill='x',expand=True,padx=(5,0))
        for title,var in [('Odor heatmap',self.show_heat),('Agent trail',self.show_trail),('Shortest path (oracle)',self.show_oracle)]:
            tk.Checkbutton(p,text=title,variable=var,command=self.draw_board,bg=COLORS['panel'],fg=COLORS['text'],selectcolor='#152331',activebackground=COLORS['panel'],activeforeground=COLORS['text'],highlightthickness=0,anchor='w').pack(fill='x')
        self.label(p,'Log-odor history (last 160 steps)',9,COLORS['muted']).pack(fill='x',pady=(5,2));self.plot=tk.Canvas(p,bg='#0a111b',height=84,highlightthickness=0);self.plot.pack(fill='x');self.plot.bind('<Configure>',lambda e:self.draw_plot())
        def wheel(e):
            if isinstance(e.widget,(tk.Scale,ttk.Combobox)):return
            if str(e.widget).startswith(str(right)):
                delta=-1 if getattr(e,'num',0)==4 else 1 if getattr(e,'num',0)==5 else -int(e.delta/120)
                scroll.yview_scroll(delta*3,'units')
        self.bind_all('<MouseWheel>',wheel);self.bind_all('<Button-4>',wheel);self.bind_all('<Button-5>',wheel)
        foot=tk.Frame(self,bg=COLORS['bg']);foot.pack(fill='x',padx=24,pady=(0,12));self.label(foot,'SPACE  start / pause     ESC  pause     •     Local model, not a biological brain simulation',9,COLORS['muted'],bg=COLORS['bg']).pack(side='left');self.label(foot,'NESTIMS  /  EST. 2025',9,COLORS['muted'],bold=True,bg=COLORS['bg']).pack(side='right')

    def new_maze(self):
        if self.batch_running:return
        try: seed=int(self.seed.get());trial=int(self.trial.get())
        except ValueError: messagebox.showerror('Invalid seed','Seeds must be integers.',parent=self);return
        self.pause();self.maze=Maze(*SIZES[self.size.get()],seed);self.field=OdorField(self.maze)
        self.reset_agent()

    def random_maze(self):
        if self.batch_running:return
        self.seed.set(str(random.randrange(1,10**9)));self.new_maze()

    def reset_agent(self):
        if self.batch_running or not hasattr(self,'maze'):return
        try: seed=int(self.trial.get())
        except ValueError: messagebox.showerror('Invalid trial seed','Enter an integer.',parent=self);return
        self.pause();self.agent=Agent(self.maze,self.field,self.strategy.get(),seed,self.noise.get(),self.memory.get());self.recorded=False;self.status.set('READY');self.detail.set(f'Seed {self.maze.seed}  /  {self.maze.width}×{self.maze.height}  /  diffusion residual {self.field.residual:.1e}');self.refresh()

    def pause(self):
        self.running=False
        if hasattr(self,'play'): self.play.configure(text='Start')
        if hasattr(self,'agent') and not self.agent.done and not self.batch_running:self.status.set('PAUSED')

    def toggle(self):
        if self.batch_running:return
        if self.running:self.pause();return
        if self.agent.done:self.reset_agent()
        if self.agent.done:return
        self.running=True;self.next_step=time.monotonic();self.status.set('RUNNING');self.play.configure(text='Pause')

    def single_step(self):
        if self.batch_running:return
        self.pause();self.agent.step();self.refresh();self.finish_if_done()

    def finish_if_done(self):
        if self.agent.done:
            self.pause();self.status.set('SOURCE FOUND' if self.agent.success else 'STEP LIMIT REACHED')
            if not self.recorded:self.results.append(self.agent.result());self.recorded=True

    def _tick(self):
        if self.running:
            now=time.monotonic();count=0
            while now>=self.next_step and not self.agent.done and count<10:
                self.agent.step();self.next_step+=1/max(1,self.speed.get());count+=1
            if count:self.refresh();self.finish_if_done()
        self.after(16,self._tick)

    def refresh(self):
        self.draw_board();self.draw_plot();a=self.agent;r=a.result()
        for key,value in [('STEPS',r.steps),('UNIQUE',r.unique),('REVISITS',r.revisits),('SHORTEST',r.shortest),('EFFICIENCY',f'{r.efficiency*100:.0f}%' if r.success else '—')]: self.metrics[key].configure(text=str(value))

    def draw_board(self):
        if not hasattr(self,'agent'):return
        c=self.board;c.delete('all');w,h=c.winfo_width(),c.winfo_height();m=self.maze
        if w<10 or h<10:return
        s=min((w-24)/m.width,(h-24)/m.height);ox=(w-s*m.width)/2;oy=(h-s*m.height)/2;self.transform=(ox,oy,s)
        def center(p):return ox+(p[0]+.5)*s,oy+(p[1]+.5)*s
        for y in range(m.height):
            for x in range(m.width):
                p=(x,y);x0=ox+x*s;y0=oy+y*s
                color=heat(self.field.level(p)) if self.show_heat.get() and p in m.cells else '#142332' if p in m.cells else COLORS['wall']
                c.create_rectangle(x0,y0,x0+s,y0+s,fill=color,outline='#0e1924',width=1)
        if self.show_oracle.get():
            p=m.start;path=[p]
            while p!=m.goal:p=min(m.adj[p],key=m.distance.__getitem__);path.append(p)
            c.create_line(*[v for p in path for v in center(p)],fill='#edf2fb',dash=(3,4),width=1.5)
        if self.show_trail.get() and len(self.agent.path)>1:
            trail=self.agent.path[-600:];c.create_line(*[v for p in trail for v in center(p)],fill='#7df9dc',width=max(1,s*.11),joinstyle='round')
        for p,color in [(m.start,'#8fa6c3'),(m.goal,'#ffe095')]:
            x,y=center(p);r=s*.28;c.create_oval(x-r,y-r,x+r,y+r,outline=color,width=2);c.create_oval(x-r*.4,y-r*.4,x+r*.4,y+r*.4,fill=color,outline='')
        x,y=center(self.agent.pos);r=s*.30;c.create_oval(x-r*1.35,y-r*1.35,x+r*1.35,y+r*1.35,outline='#eefefa',width=1);c.create_oval(x-r,y-r,x+r,y+r,fill='#52f5cb',outline='#e3fff5',width=1)
        if len(self.agent.path)>1:
            prev=self.agent.path[-2];dx=self.agent.pos[0]-prev[0];dy=self.agent.pos[1]-prev[1];c.create_line(x,y,x+dx*r*.85,y+dy*r*.85,fill='#ffffff',width=2,arrow='last',arrowshape=(3,4,2))
        c.create_rectangle(ox-1,oy-1,ox+s*m.width+1,oy+s*m.height+1,outline='#526778')

    def draw_legend(self):
        c=self.legend;c.delete('all');w=c.winfo_width();x=8;y=12;length=max(80,min(190,w*.27));
        for i in range(80):c.create_rectangle(x+i*length/80,y,x+(i+1)*length/80+1,y+9,fill=heat(i/79),outline='')
        c.create_text(x,y+21,text='LOW ODOR',anchor='w',fill=COLORS['muted'],font=('Segoe UI',8));c.create_text(x+length,y+21,text='HIGH',anchor='e',fill=COLORS['muted'],font=('Segoe UI',8));c.create_text(w-8,20,text='● Agent     ◎ Source     – Trail',anchor='e',fill=COLORS['text'],font=('Segoe UI',9))

    def hover(self,e):
        if not hasattr(self,'transform'):return
        ox,oy,s=self.transform;p=(math.floor((e.x-ox)/s),math.floor((e.y-oy)/s))
        if p in self.maze.cells:self.detail.set(f'Cell {p}   /   C = {self.field.values[p]:.3e}   /   visits = {self.agent.visits[p]}')

    def draw_plot(self):
        if not hasattr(self,'agent'):return
        c=self.plot;c.delete('all');w,h=c.winfo_width(),c.winfo_height()
        if w<10:return
        vals=self.agent.odor_history[-160:];lo=self.field.min_log;hi=0
        for k in range(1,4):c.create_line(5,k*h/4,w-5,k*h/4,fill='#203040')
        if len(vals)>1:
            pts=[]
            for i,v in enumerate(vals):pts.extend((6+i*(w-12)/max(1,len(vals)-1),h-7-(v-lo)/max(1e-12,hi-lo)*(h-14)))
            c.create_line(*pts,fill=COLORS['accent'],width=2)
        else:c.create_text(w/2,h/2,text='Awaiting samples',fill=COLORS['muted'],font=('Segoe UI',9))

    def batch(self):
        if self.batch_running:return
        self.pause();self.batch_running=True;self.status.set('BATCH 0 / 80')
        maze,field=self.maze,self.field;noise,memory=self.noise.get(),self.memory.get()
        try:seed=int(self.trial.get())
        except ValueError:self.batch_running=False;messagebox.showerror('Invalid trial seed','Enter an integer.',parent=self);return
        tasks=deque((s,seed+i) for i in range(20) for s in STRATEGIES);out=[]
        def work():
            if not self.batch_running:return
            for _ in range(4):
                if not tasks:break
                strategy,trial=tasks.popleft();out.append(Agent(maze,field,strategy,trial,noise,memory).run())
            self.status.set(f'BATCH {len(out)} / 80')
            if tasks:self.after(10,work)
            else:self.batch_running=False;self.results.extend(out);self.status.set('BATCH COMPLETE');self.show_results(out)
        self.after(10,work)

    def show_results(self,results):
        win=tk.Toplevel(self);win.title('NS-024 / Experiment results');win.configure(bg=COLORS['panel']);win.geometry('850x390');win.minsize(720,350)
        self.label(win,'NAVIGATION BENCHMARK',20,bold=True).pack(anchor='w',padx=18,pady=(15,5));self.label(win,f'Fixed maze seed {results[0].maze_seed} · 20 paired trial seeds per strategy · step limit {results[0].step_limit}',10,COLORS['muted']).pack(anchor='w',padx=18)
        cols=('strategy','trials','success','steps','revisits','eff')
        tree=ttk.Treeview(win,columns=cols,show='headings',height=4)
        for col,title,width in zip(cols,('Strategy','Trials','Success %','Mean steps*','Mean revisits','Efficiency %'),(180,65,95,115,115,110)):tree.heading(col,text=title);tree.column(col,width=width,anchor='w' if col=='strategy' else 'center')
        for s,n,success,steps,revisits,eff in summarize(results):tree.insert('', 'end',values=(s,n,f'{success:.0f}',f'{steps:.1f}' if steps is not None else '–',f'{revisits:.1f}',f'{eff:.1f}'))
        tree.pack(fill='x',padx=18,pady=15);self.label(win,'* Mean steps among successful runs only. Efficiency includes failures as zero.',9,COLORS['muted'],wraplength=730).pack(anchor='w',padx=18);self.label(win,'BFS oracle has global map access; it is a reference, not a local-sensing agent.',9,COLORS['muted'],wraplength=730).pack(anchor='w',padx=18,pady=5);self.button(win,'Export these 80 trials',lambda:self.export(results),True).pack(anchor='w',padx=18,pady=12)

    def export(self,results=None):
        from dataclasses import asdict
        results=self.results if results is None else results
        if not results:messagebox.showinfo('No completed trials','Finish a run or compare strategies first.',parent=self);return
        filename=filedialog.asksaveasfilename(parent=self,defaultextension='.csv',filetypes=[('CSV','*.csv'),('JSON','*.json')],initialfile='ns024_experiment')
        if not filename:return
        rows=[asdict(r) for r in results]
        try:
            if Path(filename).suffix.lower()=='.json':Path(filename).write_text(json.dumps({'version':VERSION,'trials':rows},indent=2),encoding='utf-8')
            else:
                with open(filename,'w',encoding='utf-8',newline='') as f:writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        except OSError as e:messagebox.showerror('Export failed',str(e),parent=self);return
        messagebox.showinfo('Export complete',f'Saved {len(rows)} trials.',parent=self)


if __name__ == '__main__':
    Lab().mainloop()
