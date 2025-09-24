# DA-Net: Distributed Attention Network for Temporal Knowledge Graph Forecasting

## Quick Start

For each dataset, the corresponding **PADDING** in the file ***attention_based_model.py*** needs to be changed: 

- YAGO and WIKI: [1, 0];
- ICEWS18 and GDELT: [200, 200];

Then run the following shell codes in sequence for the different datasets to reproduce the results in the paper. We provide the trained models in the 'results' folder, or you can run the test shell code directly to achieve the results in the paper.

### YAGO

get history record：

```shell
python get_history_record.py --dataset YAGO
```

train object：

```shell
python train.py --dataset YAGO --entity object --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
```

train subject：

```shell
python train.py --dataset YAGO --entity subject --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
```

test：

```shell
python test.py --dataset YAGO --n-layers 1 --time-stamp 1 --batch-size 64
```

### WIKI

get history record：

```shell
python get_history_record.py --dataset WIKI
```

train object：

```shell
python train.py --dataset WIKI --entity object --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
```

train subject：

```shell
python train.py --dataset WIKI --entity subject --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
```

test：

```shell
python test.py --dataset WIKI --n-layers 1 --time-stamp 1 --batch-size 64
```

### ICEWS18

get history record：

```shell
python get_history_record.py --dataset ICEWS18
```

train object：

```shell
python train.py --dataset ICEWS18 --entity object --time-stamp 24 --alpha 0.8 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
```

train subject：

```shell
python train.py --dataset ICEWS18 --entity subject --time-stamp 24 --alpha 0.8 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
```

test：

```shell
python test.py --dataset ICEWS18 --alpha 0.8 --n-layers 1 --time-stamp 24
```

### GDELT

get history record：

```shell
python get_history_record.py --dataset GDELT
```

train object：

```shell
python train_new.py --dataset GDELT --entity object --time-stamp 15 --alpha 0.7 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 768 --counts 2 --valid-epoch 1 --n-layers 1
```

train subject：

```shell
python train_new.py --dataset GDELT --entity subject --time-stamp 15 --alpha 0.7 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 768 --counts 2 --valid-epoch 1 --n-layers 1
```

test object：

```shell
python test_obj.py --dataset GDELT --alpha 0.7 --n-layers 1 --time-stamp 15 --batch-size 512
```

test subject：

```shell
python test_sub.py --dataset GDELT --alpha 0.7 --n-layers 1 --time-stamp 15 --batch-size 512
```

