# Program 12: NumPy vanilla RNN, BPTT, numerical gradient check, hidden states and MFCC spoken digits
# Run basic checks: python 12_numpy_rnn_bptt_mfcc.py
# Classify prepared MFCC: python 12_numpy_rnn_bptt_mfcc.py --mfcc_npz prepared_mfcc.npz
# NPZ must contain X_train,y_train,X_test,y_test. X arrays: (samples,time_steps,mfcc_features).
import argparse, numpy as np, matplotlib.pyplot as plt

def softmax(z):
    e=np.exp(z-np.max(z)); return e/e.sum()

class RNN:
    def __init__(self,nx,nh,ny,seed=42):
        r=np.random.default_rng(seed)
        self.p={"Wxh":r.normal(0,.1,(nh,nx)),"Whh":r.normal(0,.1,(nh,nh)),
                "Why":r.normal(0,.1,(ny,nh)),"bh":np.zeros((nh,1)),"by":np.zeros((ny,1))}
    def forward(self,x):
        h=np.zeros((self.p["Whh"].shape[0],1)); states=[h.copy()]
        for xt in x: h=np.tanh(self.p["Wxh"]@xt.reshape(-1,1)+self.p["Whh"]@h+self.p["bh"]); states.append(h.copy())
        probs=softmax(self.p["Why"]@h+self.p["by"])
        return probs,states
    def loss_grad(self,x,y):
        probs,hs=self.forward(x); loss=-np.log(probs[y,0]+1e-12)
        dz=probs.copy(); dz[y,0]-=1
        g={k:np.zeros_like(v) for k,v in self.p.items()}
        g["Why"]=dz@hs[-1].T; g["by"]=dz
        dh=self.p["Why"].T@dz
        for t in reversed(range(len(x))):
            h,prev=hs[t+1],hs[t]; da=dh*(1-h*h); xt=x[t].reshape(-1,1)
            g["bh"]+=da; g["Wxh"]+=da@xt.T; g["Whh"]+=da@prev.T
            dh=self.p["Whh"].T@da
        return float(loss),g
    def predict(self,x): return int(np.argmax(self.forward(x)[0]))

def numerical_check():
    m=RNN(3,4,2); x=np.random.default_rng(7).normal(size=(5,3)); y=1
    loss,g=m.loss_grad(x,y); print("\\nGradient check; loss =",round(loss,6))
    for key,idx in [("Wxh",(0,0)),("Whh",(1,2)),("Why",(0,1)),("bh",(2,0)),("by",(1,0))]:
        v=m.p[key]; old=v[idx]; eps=1e-5
        v[idx]=old+eps; lp=m.loss_grad(x,y)[0]
        v[idx]=old-eps; lm=m.loss_grad(x,y)[0]; v[idx]=old
        num=(lp-lm)/(2*eps); ana=g[key][idx]
        rel=abs(num-ana)/max(1e-8,abs(num)+abs(ana))
        print(f"{key}{idx}: analytic={ana:.8f}, numerical={num:.8f}, relative_error={rel:.2e}")

def hidden_plot():
    m=RNN(6,12,10); x=np.random.default_rng(10).normal(size=(30,6))
    _,states=m.forward(x); h=np.concatenate(states[1:],axis=1)
    plt.figure(figsize=(10,5)); plt.imshow(h,aspect="auto",interpolation="nearest")
    plt.colorbar(label="Hidden activation"); plt.xlabel("Time step"); plt.ylabel("Hidden unit")
    plt.title("RNN hidden-state evolution"); plt.tight_layout()
    plt.savefig("rnn_hidden_state_evolution.png",dpi=150); plt.show()

def classify_mfcc(path,epochs=20,lr=.01,hidden=64):
    d=np.load(path)
    for k in ("X_train","y_train","X_test","y_test"):
        if k not in d: raise ValueError("NPZ must contain X_train,y_train,X_test,y_test")
    X,y,Xt,yt=[d[k] for k in ("X_train","y_train","X_test","y_test")]
    X=X.astype(float); Xt=Xt.astype(float); y=y.astype(int); yt=yt.astype(int)
    if X.ndim!=3 or Xt.ndim!=3: raise ValueError("MFCC features must be 3D: samples,time,features")
    mu=X.mean((0,1),keepdims=True); sd=X.std((0,1),keepdims=True)+1e-8
    X=(X-mu)/sd; Xt=(Xt-mu)/sd
    model=RNN(X.shape[2],hidden,int(max(y.max(),yt.max()))+1); rng=np.random.default_rng(123)
    for ep in range(epochs):
        total=0
        for i in rng.permutation(len(X)):
            loss,g=model.loss_grad(X[i],int(y[i])); total+=loss
            norm=np.sqrt(sum(np.sum(a*a) for a in g.values())); scale=min(1,5/(norm+1e-8))
            for k in model.p: model.p[k]-=lr*g[k]*scale
        ta=np.mean([model.predict(a)==b for a,b in zip(X,y)])
        va=np.mean([model.predict(a)==b for a,b in zip(Xt,yt)])
        print(f"Epoch {ep+1}/{epochs}: loss={total/len(X):.4f}, train_acc={ta:.4f}, test_acc={va:.4f}")
    print("Final spoken-digit test accuracy:",round(float(va*100),2),"%")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--mfcc_npz"); ap.add_argument("--epochs",type=int,default=20)
    args=ap.parse_args(); numerical_check(); hidden_plot()
    if args.mfcc_npz: classify_mfcc(args.mfcc_npz,args.epochs)
    else: print("\\nMFCC classification skipped: supply a prepared .npz using --mfcc_npz. See file header for required arrays.")
