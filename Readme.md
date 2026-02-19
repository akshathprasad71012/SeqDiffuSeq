This repo modifies [SeqDiffuSeq](https://github.com/Yuanhy1997/SeqDiffuSeq) for WikiOfGraph Dataset.

It includes DDIM solver, as well as parts of [DiffuSeqv2](https://github.com/Shark-NLP/DiffuSeq/tree/diffuseq-v2) for DPM Solver

## Environment 

Before running our code, you may setting the environments using the following lines.

```{bash}
conda create -n seqdiffuseq python=3.8
conda install mpi4py
pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0
pip install -r requirements.txt
```

## Preparing dataset

Put dataset under ./data/< name of dataset >. We can pass name of dataset as args to inference script.



## Inference

After training accomplish, you can run the following line for inference:
```{bash}
bash inference_scrpts/inference.sh  \
    --model_path "./ckpts/iwslt_ckpts/final63M/ema_0.9999_200000.pt" \
    --schedule_path "./ckpts/iwslt_ckpts/final63M/alpha_cumprod_step_180000.npy" \
    --data_name "wikiofgraph" \
    --steps 15 \
    --use_dpm
```
Model path, schedule path and data name are mandatory.
We can use ```--use_ddim``` for DDIM solver, and ```--use_dpm``` for DPM Solver
By default, the code runs DDPM.


