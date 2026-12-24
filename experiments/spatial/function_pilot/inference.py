"""Mesh-only API for the pilot. Expects triangular geometry in millimetres."""
from pathlib import Path
import torch
from .model import Field,detect
from .align import propose
from .profile import MetricHead,profiles

class Pilot:
    def __init__(self,folder=Path(__file__).parent):
        self.model=Field().eval()
        self.metric=MetricHead().eval()
        for model,filename in ((self.model,'extended.pt'),(self.metric,'nominal.pt')):
            model.load_state_dict(torch.load(Path(folder)/filename,weights_only=True,map_location='cpu'))

    def ports(self,vertices,faces):
        result=detect(self.model,vertices,faces,threshold=.5)
        for p,w in zip(result,profiles(vertices,faces,result)):
            p['width']=float(w)
        return result

    def align(self,base,child):
        """Return ((number of votes, -residual), R, t) or None.
        Transform child by vertices @ R.T + t. A proposal requires collision validation.
        """
        return propose(self.model,self.ports(*base),self.ports(*child),self.metric)
