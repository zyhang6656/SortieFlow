"""One three-dimensional ENU goal, a local obstacle set and 30 physical control commands."""
import math
import torch
from torch import nn
from .state_flow_ops import coordinates, velocity
from .meta_fm_unet.unet import UNetModel

# Flow time only. The aircraft keeps its own 100 ms command and 4 ms physics grids.
FM_ODE_STEPS = 2

VERSION='fixed_wing_fm'


def features(state,goal,previous,condition):
    assert goal.shape==(len(state),3)
    c,s=state[:,4:5].cos(),state[:,4:5].sin()
    def local(d):
        return torch.stack((c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1],d[...,2]),-1)
    request=local(goal[:,None]-state[:,None,:3])[:,0]/state.new_tensor([30.,15.,3.])
    other=torch.stack(((state[:,3]-15)/3,(previous-15)/3,state[:,5]*25,
                       state[:,6]*2,state[:,7]*3,(state[:,2]-50)/50),1)
    boxes=condition[:,13:].reshape(len(state),-1,7)
    scene=torch.cat((local(boxes[:,:,:3]),boxes[:,:,3:]),-1)
    return torch.cat((request,other,scene.flatten(1)),1)

class BoundedCommands(nn.Module):
    """Map logits to bank, flight-path angle (rad), and airspeed (m/s)."""
    def __init__(self):
        super().__init__()
        # Speed limits are constants and stay out of the state dict.
        self.register_buffer('speed_limits', torch.tensor([.149998, .499998], dtype=torch.float64),
                             persistent=False)

    def forward(self, raw, previous):
        bank_z, gamma_z, speed_z = raw.unbind(-1)
        bank = math.radians(50) * bank_z.tanh()
        # Equivalent to -5 + 30 sigmoid(z - log(5)), exactly zero at z=0.
        q = (gamma_z / 2).tanh()
        gamma = math.radians(25) * q / (3 - 2*q)
        speed = previous.double()
        speeds = []
        # Leave room for float32 rounding at successive 100 ms command ticks.
        down_limit, up_limit = self.speed_limits.to(speed).unbind()
        for z in speed_z.double().unbind(1):
            down = torch.minimum(speed - 10, down_limit)
            up = torch.minimum(20 - speed, up_limit)
            interior = (down > 0) & (up > 0)
            # Never evaluate log(0), including in the inactive autograd branch.
            bias = torch.log(torch.where(interior, down, 1.) /
                             torch.where(interior, up, 1.))
            delta = (down + up) * ((z + bias).sigmoid() - bias.sigmoid())
            # At a limit, permit only inward motion and preserve zero-logit hold.
            edge = torch.where(z > 0, up, -down) * z.tanh().square()
            speed = speed + torch.where(interior, delta, edge)
            speeds.append(speed)
        return torch.stack((bank, gamma, torch.stack(speeds, 1).to(raw.dtype)), -1)

class FixedWingFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.commands=BoundedCommands()
        self.unet=UNetModel(in_channels=8,out_channels=3,dims=1,model_channels=32,
            channel_mult=(1,2),num_res_blocks=1,attention_resolutions=(2,),num_heads=4,
            use_scale_shift_norm=True,resblock_updown=True,use_new_attention_order=True)
        self.scene=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,32))
        self.goal=nn.Sequential(nn.Linear(9,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU())
        self.embedding=nn.Sequential(nn.Linear(224,192),nn.SiLU(),nn.Linear(192,128))

    def context(self,features):
        boxes=features[:,9:].reshape(len(features),-1,7)
        pooled=(self.scene(boxes[:,:,:6])*boxes[:,:,6:]).sum(1)/6
        emb=self.embedding(torch.cat((self.goal(features[:,:9]),pooled),1))
        return emb

    def forward(self, xt, t, embedding, previous):
        raw=self.unet(xt.transpose(1,2),t*1000,{'flight_embedding':embedding})
        return self.commands(raw.transpose(1,2),previous)

    @torch.no_grad()
    def sample(self, f, start, previous, rollout, noise=None, steps=FM_ODE_STEPS, *,
               commands_only=False, predict=None):
        # Every flow evaluation starts from the same physical initial state.
        if steps<1:
            raise ValueError('steps must be positive')
        x=torch.randn(len(f),30,8,device=f.device) if noise is None else noise
        emb=self.context(f)
        predict=self if predict is None else predict
        for k in range(steps):
            t=x.new_full((len(x),),k/steps)
            cmd=predict(x,t,emb,previous)
            if commands_only and k==steps-1:
                # Search simulates this command once with the full state and trace.
                return cmd
            physical=rollout(cmd)
            end=coordinates(physical,start)
            x=x+velocity(x,end,t)/steps
        return cmd,physical,x
