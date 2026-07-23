import pickle
import os
# visualization
import numpy as np
from PIL import Image
# from metadrive.policy.replay_policy import ReplayEgoCarPolicy
# from metadrive.envs.scenario_env import ScenarioEnv

MDMapTypeConvert={'LANE_SURFACE_STREET':1,
 'LANE_SURFACE_UNSTRUCTURE':2, 
 'ROAD_LINE_SOLID_SINGLE_WHITE':3, 
 'CROSSWALK':4, 
 'ROAD_EDGE_SIDEWALK':5, 
 'ROAD_LINE_BROKEN_SINGLE_WHITE':6}

MDAgentTypeConvert={ 
'VEHICLE':1, 
'PEDESTRIAN':2, 
'CYCLIST':3,
'TRAFFIC_BARRIER':4,
'TRAFFIC_CONE':5}

MDLightTypeConvert={'TRAFFIC_LIGHT_GREEN':0,
'TRAFFIC_LIGHT_RED':1,
'TRAFFIC_LIGHT_UNKNOWN':2}

def make_GIF(frames, name="demo.gif"):
    print("Generate gif...")
    imgs = [frame for frame in frames]
    imgs = [Image.fromarray(img) for img in imgs]
    imgs[0].save(name, save_all=True, append_images=imgs[1:], duration=50, loop=0)
class Scenarios:
    def __init__(self,path):
        self.path = path
        if 'dataset_mapping.pkl' in os.listdir(path):
            with open(os.path.join(path, 'dataset_mapping.pkl'), 'rb') as f:
                self.mapping = pickle.load(f)
            self.mapping=[os.path.join(path,v,k) for k,v in self.mapping.items()]
        else:
            self.mapping=os.listdir(path)
            self.mapping=[os.path.join(path,i) for i in self.mapping]
        self.tokens=[i.split('/')[-1].split('_')[-1].split('.')[0] for i in self.mapping]
        self.index=0
    def get_env(self,token):
        if token not in self.tokens:
            return None
        idx=self.tokens.index(token)
        with open(self.mapping[idx], 'rb') as f:
            f=pickle.load(f)
            f['metadata']['current_seed']=idx
            return self.mapping[idx],f       
    def __getitem__(self, idx):
        with open(self.mapping[idx], 'rb') as f:
            f=pickle.load(f)
            f['metadata']['current_seed']=idx
            return self.mapping[idx],f
    def __len__(self):
        return len(self.mapping)
    def __iter__(self):
        return self
    def __next__(self):
        if self.index >= len(self.mapping):
            raise StopIteration
        with open(self.mapping[self.index], 'rb') as f:
            f=pickle.load(f)
            f['metadata']['current_seed']=self.index
            self.index+=1
            return self.mapping[self.index-1],f


