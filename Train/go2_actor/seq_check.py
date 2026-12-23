"""Merged ONNX against the torch sequence model on recorded inputs."""
import sys,json,numpy as np,torch
from frozen import Actor,Encoder,session
from sequence_fit import load_memory
from student import Student,root
tag,folder=sys.argv[1:3];core,enc=Actor(),Encoder();net=Student().cuda().eval();net.load_state_dict(torch.load(root/f"{tag}.pt",weights_only=True));mem=load_memory(root/f"{tag}.mem",core)
z=np.load(root/folder/"fast.npz");S=torch.tensor(z["state"][:60,:40],device="cuda");Z=torch.tensor(z["depth"][:60,:40],device="cuda")*.001
net_=session(root/f"{tag}.onnx");h=c=torch.zeros(40,512,device="cuda");H=C=np.zeros((1,40,512),np.float32);e=0
with torch.no_grad():
    for t in range(60):
        emb=enc(Z[t][:,None]);_,h,c,_=mem(S[t],mem.visual(emb),h,c);o=torch.cat([S[t],emb.flatten(1)],1);y=net(mem.features(h),o)
        r,H,C=net_.run(None,dict(obs=o.cpu().numpy(),h_in=H,c_in=C));e=max(e,float(np.abs(r-y.cpu().numpy()).max()),float(np.abs(H[0]-h.cpu().numpy()).max()))
print(tag,"max abs difference torch vs ONNX over 60 recurrent steps",e)
