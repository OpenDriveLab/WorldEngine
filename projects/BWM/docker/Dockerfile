# Dowload the base image
# wget https://storage.googleapis.com/93935945854-us-central1-blueprint-config/hoplan_py39-cu121-pt230-gcc9-devel-nocudnn-wm.tar && \
# docker load -i hoplan_py39-cu121-pt230-gcc9-devel-nocudnn-wm.tar && \
# rm hoplan_py39-cu121-pt230-gcc9-devel-nocudnn-wm.tar

FROM hoplan:py39-cu121-pt230-gcc9-devel-nocudnn

# Install additional packages

RUN git clone --branch feat-v1.3_gump https://github.com/HorizonRobotics/nuplan-devkit.git && \
    cd nuplan-devkit && \
    pip install -e . && \
    cd ..

RUN pip install aiofiles aioboto3 flatdict adjustText loralib easydict einops_exts
RUN pip install waymo-open-dataset-tf-2-12-0==1.6.4
RUN pip install wandb
RUN pip install perceiver-io-pytorch rotary_embedding_torch diffusers


# git@github.com:HorizonRobotics/alf.git
# note that we comment out the line 52-54 in alf/setup.py to avoid installing torch again
RUN git clone --branch pytorch https://github.com/HorizonRobotics/alf.git && \
    sed -i '52,54 s/^/#/ ' alf/setup.py && \
    cd alf && \
    pip install -e . && \
    cd ..


# Bash as default entrypoint.
CMD /bin/bash -l