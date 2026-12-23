from study import *
def new(m,s):
 m.load_state_dict(torch.load('/tmp/new%d.pt'%s,map_location='cpu',weights_only=True));return m
if __name__=='__main__':
 m=model()
 for s in seeds:
  old(m,s);a,y,b,d=data(s)
  la=logp(m,a);ly=logp(m,y)
  train(m,d,64,4e-5,seed=s)
  save(f'control{s}',**pack({'a':result(m,a,la),'y':result(m,y,ly),'d':dict(ok=pred(m,d).argmax(-1)==d[:,-T:])}))
  print(s,acc(m,a),acc(m,y),acc(m,d))
