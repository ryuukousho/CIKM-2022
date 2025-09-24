#!/usr/bin/env python
# -*- coding: utf-8 -*-
import time
from utils import *
import torch.nn.functional as F
from torch import optim
import torch
import numpy as np
import scipy.sparse as sp
from config import args
from attention_based_model import Attention_based_model
from evolution import calc_raw_mrr, calc_filtered_mrr, calc_filtered_test_mrr
import matplotlib.pyplot as plt
# YAGO
# python train.py --dataset YAGO --entity object --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
# python train.py --dataset YAGO --entity subject --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
# WIKI
# python train.py --dataset WIKI --entity object --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
# python train.py --dataset WIKI --entity subject --time-stamp 1 --alpha 0.5 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
# ICEWS18
# python train.py --dataset ICEWS18 --entity object --time-stamp 24 --alpha 0.8 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
# python train.py --dataset ICEWS18 --entity subject --time-stamp 24 --alpha 0.8 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 4 --valid-epoch 4 --n-layers 1
# GDELT
# python train.py --dataset GDELT --entity object --time-stamp 15 --alpha 0.7 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 2 --valid-epoch 1 --n-layers 1
# python train.py --dataset GDELT --entity subject --time-stamp 15 --alpha 0.7 --lr 0.001 --n-epoch 30 --hidden-dim 200 --batch-size 1024 --counts 2 --valid-epoch 1 --n-layers 1
torch.set_num_threads(2)

import warnings
warnings.filterwarnings(action='ignore')

def mkdirs(path):
	if not os.path.exists(path):
		os.makedirs(path)


use_cuda = args.gpu >= 0 and torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")

if args.dataset == 'ICEWS14':
	train_data, train_times = load_quadruples('./data/{}'.format(args.dataset), 'train.txt')
	test_data, test_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')
	dev_data, dev_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')
else:
	train_data, train_times = load_quadruples('./data/{}'.format(args.dataset), 'train.txt')
	test_data, test_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')
	dev_data, dev_times = load_quadruples('./data/{}'.format(args.dataset), 'valid.txt')
# test_data(size, 4)                  test_times
# [[4048    1 4049  183]           [183 184 185 186 187 188]
#  [6546    5 7231  183]
#  [2340    5 6449  183]
#  ...
#  [3706    8 7681  187]
#  [4440    2 4238  187]
#  [9932    9 9933  188]]
all_times = np.concatenate([train_times, dev_times, test_times]) # [  0   1   2   3...186   187   188](np.array)
train_dev_times = np.concatenate([train_times, dev_times])
train_dev_data = np.concatenate([train_data, dev_data], axis=0)

num_e, num_r = get_total_number('./data/{}'.format(args.dataset), 'stat.txt') # 10623 10
num_times = int(max(all_times) / args.time_stamp) + 1 # 188/1 + 1 = 189 时间戳的总数目
print('num_times', num_times)

train_samples = []
train_dev_samples = []
dev_samples = []
for tim in train_times:
	print(str(tim)+'\t'+str(max(train_times)))
	data = get_data_with_t(train_data, tim)
	train_samples.append(len(data)) # 每个时间戳的事实数量
for tim in dev_times:
	print(str(tim)+'\t'+str(max(dev_times)))
	data = get_data_with_t(dev_data, tim)
	dev_samples.append(len(data))
for tim in train_dev_times:
	print(str(tim)+'\t'+str(max(train_dev_times)))
	data = get_data_with_t(train_dev_data, tim)
	train_dev_samples.append(len(data))

# vocab_dim, h_dim, num_rels, num_times, k_v_dim, n_heads, d_ff, n_layers 64 8 2048 6
model = Attention_based_model(num_e, args.hidden_dim, num_r, num_times, args.k_v_dim, args.n_heads, args.d_ff, args.n_layers)
model.to(device)

optimizer = optim.Adam(model.parameters(), lr=args.lr, amsgrad=True)

if args.entity == 'object':
	mkdirs('./results/bestmodel/{}'.format(args.dataset))
	model_state_file = './results/bestmodel/{}/model_state.pth'.format(args.dataset)
if args.entity == 'subject':
	mkdirs('./results/bestmodel/{}_sub'.format(args.dataset))
	model_state_file = './results/bestmodel/{}_sub/model_state.pth'.format(args.dataset)

forward_time = []
backward_time = []

best_mrr = 0
best_hits1 = 0
best_hits3 = 0
best_hits10 = 0

batch_size = args.batch_size

print('start train')
n = 0

for i in range(args.n_epochs): # 训练轮次为30
	train_loss = 0
	sample_read = 0
	sample_end = 0
	epoch = i

	# 针对每一个时间戳划分batch
	history_appear_times = sp.csr_matrix(([], ([], [])), shape=(num_e * num_r, num_e)) # 统计历史事实是否出现
	for train_samples_tim in range(len(train_samples)): # train_samples: 每个时间戳的事实数量 对于每个时间戳
		model.train()
		sample_end += train_samples[train_samples_tim] # 第一个时间戳的事实数量

		if train_samples_tim > 0: # 不是第一个时间戳，有历史事实
			last_tim = train_times[train_samples_tim-1] # 前一个时间戳
			if args.entity == 'object':
				last_appear_times = sp.load_npz('./data/{}/history_seq/train_h_r_history_seq_{}.npz'.format(args.dataset, train_times[train_samples_tim - 1]))
			if args.entity == 'subject':
				last_appear_times = sp.load_npz('./data/{}/history_seq_sub/train_r_t_history_seq_{}.npz'.format(args.dataset, train_times[train_samples_tim - 1]))
			history_appear_times = history_appear_times + last_appear_times
		train_sample_data = train_data[sample_read:sample_end, :] # 取第一个时间戳的所有事实
		n_batch = (train_sample_data.shape[0] + batch_size - 1) // batch_size # 每个时间戳的batch数量, batch是针对每一个时间戳的事实划分的
		for idx in range(n_batch): # 对于一个时间戳内的每一个batch
			batch_start = idx * batch_size
			batch_end = min(train_sample_data.shape[0], (idx + 1) * batch_size)
			true_batch_size = batch_end - batch_start
			train_batch_data = train_sample_data[batch_start: batch_end]

			if args.entity == 'object':
				labels = torch.LongTensor(train_batch_data[:, 2]) # (batch_size, 1) object
				seq_idx = train_batch_data[:, 0] * num_r + train_batch_data[:, 1] # 一个batch_size中，对每一个样本（三元组）计算，对应历史矩阵的行
			if args.entity == 'subject':
				labels = torch.LongTensor(train_batch_data[:, 0])
				seq_idx = train_batch_data[:, 2] * num_r + train_batch_data[:, 1]
			dec_inputs = [list() for i in range(true_batch_size)] # (batch_size, num, 2)
			if train_samples_tim > 0:  # 如果当前batch所在的时间戳不是第一个时间戳，则可以取出历史重复事实
				# 求解历史重复事件dec_inputs
				if args.entity == 'object':
					# 这个矩阵保存的是头实体+关系->关系的映射，元素保存关系
					tail_seq_rel = sp.load_npz('./data/{}/history_seq/h_r_seq_rel.npz'.format(args.dataset))
					tail_seq_rel_idx = tail_seq_rel[seq_idx].todense()
					history_appear_times_idx = history_appear_times[seq_idx].todense()
					rel_temp_list = []
					for line in tail_seq_rel_idx:
						rel_temp_list.append(np.array(np.where(line != 0))[1, 0])
					tail_seq_rel_idx = np.asarray(rel_temp_list)
					for i, line in enumerate(history_appear_times_idx[:, ]):
						# print(line)
						a = np.array(np.where(line != 0))[1, :] # 得到batch中每一个事实的重复的尾 (r, t)
						for tail in a:
							dec_inputs[i].append([tail_seq_rel_idx[i], tail]) # (r, t)
					num = 1 if max([len(l) for l in dec_inputs]) == 0 else max([len(l) for l in dec_inputs]) # 最大句子长度
					if args.dataset == "YAGO" or args.dataset == "WIKI":
						for history_seq in dec_inputs:
							if len(history_seq) < num:
								history_seq.extend([[1, 0]] * (num - len(history_seq)))
					elif args.dataset == "ICEWS14":
						for history_seq in dec_inputs:
							if len(history_seq) < num:
								history_seq.extend([[0, 0]] * (num - len(history_seq)))
					else:
						for history_seq in dec_inputs:
							if len(history_seq) < num:
								history_seq.extend([[200, 200]] * (num - len(history_seq)))
					dec_inputs_ = torch.tensor(dec_inputs, dtype=torch.float) # (batch_size, num, 2)
				if args.entity == 'subject':
					# 这个矩阵保存的是头实体+关系->关系的映射，元素保存关系
					tail_seq_rel = sp.load_npz('./data/{}/history_seq_sub/r_t_seq_rel.npz'.format(args.dataset))
					tail_seq_rel_idx = tail_seq_rel[seq_idx].todense()
					history_appear_times_idx = history_appear_times[seq_idx].todense()
					rel_temp_list = []
					for line in tail_seq_rel_idx:
						rel_temp_list.append(np.array(np.where(line != 0))[1, 0])
					tail_seq_rel_idx = np.asarray(rel_temp_list)
					for i, line in enumerate(history_appear_times_idx[:, ]):
						a = np.array(np.where(line != 0))[1, :] # 得到batch中每一个事实的重复的头 (h, r)
						for head in a:
							dec_inputs[i].append([head, tail_seq_rel_idx[i]]) # (h, r)
					num = 1 if max([len(l) for l in dec_inputs])==0 else max([len(l) for l in dec_inputs])  # 最大句子长度
					if args.dataset == "YAGO" or args.dataset == "WIKI":
						for history_seq in dec_inputs:
							if len(history_seq) < num:
								history_seq.extend([[1, 0]] * (num - len(history_seq)))
					elif args.dataset == "ICEWS14":
						for history_seq in dec_inputs:
							if len(history_seq) < num:
								history_seq.extend([[0, 0]] * (num - len(history_seq)))
					else:
						for history_seq in dec_inputs:
							if len(history_seq) < num:
								history_seq.extend([[200, 200]] * (num - len(history_seq)))
					dec_inputs_ = torch.tensor(dec_inputs, dtype=torch.float) # (batch_size, num, 2)
			else: # batch所在是第一个时间戳，则没有历史重复事实
				if args.dataset == "YAGO" or args.dataset == "WIKI":
					for history_seq in dec_inputs:
						history_seq.extend([[1, 0]])
				elif args.dataset == "ICEWS14":
					for history_seq in dec_inputs:
						history_seq.extend([[0, 0]])
				else:
					for history_seq in dec_inputs:
						history_seq.extend([[200, 200]])
				dec_inputs_ = torch.tensor(dec_inputs, dtype=torch.float)  # (batch_size, num, 2)
			# 求解history_appear_times
			history_appear_times_seq = torch.Tensor(history_appear_times[seq_idx].todense()) # (batch_size, num_e)
			# 求解one_hot_tail_seq
			one_hot_tail_seq = history_appear_times_seq.masked_fill(history_appear_times_seq != 0, 1) # 当前事实在历史中出现过 (batch_size, num_e)

			labels, one_hot_tail_seq, history_appear_times_seq, dec_inputs_train = labels.to(device), one_hot_tail_seq.to(device), history_appear_times_seq.to(device), dec_inputs_.to(device)
			t0 = time.time()
			score = model(train_batch_data, one_hot_tail_seq, history_appear_times_seq, dec_inputs_train, entity=args.entity) # batch_size个事实  (batch_size, num, 3)  (batch_size, num, 3)  object
			loss = F.nll_loss(score, labels) + model.regularization_loss(reg_param=0.01)

			train_loss += loss.item()
			# print("{} timestamp {} batch loss:".format(train_samples_tim, idx))
			# print(train_loss)

			t1 = time.time()
			loss.backward()
			optimizer.step()
			t2 = time.time()

			n += 1

			forward_time.append(t1 - t0)
			backward_time.append(t2 - t1)
			optimizer.zero_grad()

		sample_read += train_samples[train_samples_tim] # 第二个时间戳事实（数量）的开始位置
	print("after {} epochs the loss is".format(epoch) + str(train_loss))
	torch.save({'state_dict': model.state_dict(), 'epoch': epoch + 1}, model_state_file)
	# if epoch >= args.valid_epoch: # 训练轮次高于valid_epoch次
	# 	# 对于valid和test，模型不变，输入的历史重复事件采集的对象分别是train+valid和train+valid+test(ICEWS14为train+test)
	# 	mrr, hits1, hits3, hits10 = 0, 0, 0, 0
	#
	# 	dev_sample_read = 0
	# 	dev_sample_end = 0
	#
	# 	for dev_samples_tim in range(len(dev_samples)): # dev_samples: 每个时间戳的事实数量 对于每个时间戳
	# 		dev_sample_end += dev_samples[dev_samples_tim] # dev集第一个时间戳的事实数量
	# 		dev_sample_data = dev_data[dev_sample_read:dev_sample_end, :] # 取第一个时间戳的所有事实
	# 		n_batch = (dev_sample_data.shape[0] + batch_size - 1) // batch_size
	#
	# 		# 求解history_appear_times
	# 		if args.entity == 'object':
	# 			aTemp = int(dev_times[dev_samples_tim])
	# 			idx = 0
	# 			for index, i in enumerate(train_dev_times):
	# 				if i == aTemp:
	# 					idx = index
	# 			last_train_dev_appear_times = sp.load_npz('./data/{}/history_seq/train_dev_h_r_history_seq_{}.npz'.format(args.dataset, train_dev_times[idx - 1]))
	# 		if args.entity == 'subject':
	# 			aTemp = int(dev_times[dev_samples_tim])
	# 			idx = 0
	# 			for index, i in enumerate(train_dev_times):
	# 				if i == aTemp:
	# 					idx = index
	# 			last_train_dev_appear_times = sp.load_npz('./data/{}/history_seq_sub/train_dev_r_t_history_seq_{}.npz'.format(args.dataset, train_dev_times[idx - 1]))
	# 		history_appear_times = history_appear_times + last_train_dev_appear_times
	#
	# 		for idx in range(n_batch): # 对于每一个batch
	# 			dev_batch_start = idx * batch_size
	# 			dev_batch_end = min(dev_sample_data.shape[0], (idx + 1) * batch_size)
	# 			dev_batch_data = dev_sample_data[dev_batch_start: dev_batch_end] # 取一个batch_size的dev集事实
	# 			true_batch_size_ = dev_batch_end - dev_batch_start
	#
	# 			if args.entity == 'object':
	# 				dev_label = torch.LongTensor(dev_batch_data[:, 2])
	# 				seq_idx = dev_batch_data[:, 0] * num_r + dev_batch_data[:, 1]
	# 			if args.entity == 'subject':
	# 				dev_label = torch.LongTensor(dev_batch_data[:, 0])
	# 				seq_idx = dev_batch_data[:, 2] * num_r + dev_batch_data[:, 1]
	# 			# 求解历史重复事件dec_inputs
	# 			dec_inputs_dev = [list() for i in range(true_batch_size_)]  # (batch_size, num, 2)
	# 			if args.entity == 'object':
	# 				# 这个矩阵保存的是头实体+关系->关系的映射，元素保存关系
	# 				tail_seq_rel = sp.load_npz('./data/{}/history_seq/h_r_seq_rel.npz'.format(args.dataset))
	# 				train_dev_tail_seq_rel_idx = tail_seq_rel[seq_idx].todense()
	# 				history_appear_times_dev_idx = history_appear_times[seq_idx].todense()
	# 				rel_temp_list = []
	# 				for line in train_dev_tail_seq_rel_idx:
	# 					rel_temp_list.append(np.array(np.where(line != 0))[1, 0])
	# 				train_dev_tail_seq_rel_idx = np.asarray(rel_temp_list)
	# 				for i, line in enumerate(history_appear_times_dev_idx[:, ]):
	# 					a = np.array(np.where(line != 0))[1, :]  # 得到batch中每一个事实的重复的尾 (r, t)
	# 					for tail in a:
	# 						dec_inputs_dev[i].append([train_dev_tail_seq_rel_idx[i], tail]) # (r, t)
	# 				num = 1 if max([len(l) for l in dec_inputs_dev])==0 else max([len(l) for l in dec_inputs_dev])  # 最大句子长度
	# 				if args.dataset == "YAGO" or args.dataset == "WIKI":
	# 					for history_seq in dec_inputs_dev:
	# 						if len(history_seq) < num:
	# 							history_seq.extend([[1, 0]] * (num - len(history_seq)))
	# 				elif args.dataset == "ICEWS14":
	# 					for history_seq in dec_inputs_dev:
	# 						if len(history_seq) < num:
	# 							history_seq.extend([[0, 0]] * (num - len(history_seq)))
	# 				else:
	# 					for history_seq in dec_inputs_dev:
	# 						if len(history_seq) < num:
	# 							history_seq.extend([[200, 200]] * (num - len(history_seq)))
	# 				dec_inputs_dev_ = torch.tensor(dec_inputs_dev, dtype=torch.float)  # (batch_size, num, 2)
	# 			if args.entity == 'subject':
	# 				# 这个矩阵保存的是头实体+关系->关系的映射，元素保存关系
	# 				tail_seq_rel = sp.load_npz('./data/{}/history_seq_sub/r_t_seq_rel.npz'.format(args.dataset))
	# 				train_dev_tail_seq_rel_idx = tail_seq_rel[seq_idx].todense()
	# 				history_appear_times_dev_idx = history_appear_times[seq_idx].todense()
	# 				rel_temp_list = []
	# 				for line in train_dev_tail_seq_rel_idx:
	# 					rel_temp_list.append(np.array(np.where(line != 0))[1, 0])
	# 				train_dev_tail_seq_rel_idx = np.asarray(rel_temp_list)
	# 				for i, line in enumerate(history_appear_times_dev_idx[:, ]):
	# 					a = np.array(np.where(line != 0))[1, :] # 得到batch中每一个事实的重复的头 (h, r)
	# 					for head in a:
	# 						dec_inputs_dev[i].append([head, train_dev_tail_seq_rel_idx[i]]) # (h, r)
	# 				num = 1 if max([len(l) for l in dec_inputs_dev]) == 0 else max([len(l) for l in dec_inputs_dev])  # 最大句子长度
	# 				if args.dataset == "YAGO" or args.dataset == "WIKI":
	# 					for history_seq in dec_inputs_dev:
	# 						if len(history_seq) < num:
	# 							history_seq.extend([[1, 0]] * (num - len(history_seq)))
	# 				elif args.dataset == "ICEWS14":
	# 					for history_seq in dec_inputs_dev:
	# 						if len(history_seq) < num:
	# 							history_seq.extend([[0, 0]] * (num - len(history_seq)))
	# 				else:
	# 					for history_seq in dec_inputs_dev:
	# 						if len(history_seq) < num:
	# 							history_seq.extend([[200, 200]] * (num - len(history_seq)))
	# 				dec_inputs_dev_ = torch.tensor(dec_inputs_dev, dtype=torch.float)  # (batch_size, num, 3)
	#
	# 			history_train_dev_seq = torch.Tensor(history_appear_times[seq_idx].todense())
	# 			one_hot_tail_seq_dev = history_train_dev_seq.masked_fill(history_train_dev_seq != 0, 1)
	#
	# 			dev_label, one_hot_tail_seq_dev, history_train_dev_seq, dec_inputs_dev_ = dev_label.to(device), one_hot_tail_seq_dev.to(device), history_train_dev_seq.to(device), dec_inputs_dev_.to(device)
	# 			dev_score = model(dev_batch_data, one_hot_tail_seq_dev, history_train_dev_seq, dec_inputs_dev_, entity=args.entity)
	#
	# 			if args.raw:
	# 				tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_raw_mrr(dev_score, dev_label, hits=[1, 3, 10])
	# 			else:
	# 				tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_filtered_mrr(num_e,
	# 												  dev_score,
	# 												  torch.LongTensor(train_data),
	# 													  torch.LongTensor(dev_data),
	# 												  torch.LongTensor(dev_batch_data),
	# 												  entity=args.entity,
	# 												  hits=[1, 3, 10])
	#
	# 			mrr += tim_mrr * len(dev_batch_data)
	# 			hits1 += tim_hits1 * len(dev_batch_data)
	# 			hits3 += tim_hits3 * len(dev_batch_data)
	# 			hits10 += tim_hits10 * len(dev_batch_data)
	# 		dev_sample_read += dev_samples[dev_samples_tim]
	#
	# 	mrr = mrr / dev_data.shape[0]
	# 	hits1 = hits1 / dev_data.shape[0]
	# 	hits3 = hits3 / dev_data.shape[0]
	# 	hits10 = hits10 / dev_data.shape[0]
	# 	print("MRR : {:.6f}".format(mrr))
	# 	print("Hits @ 1: {:.6f}".format(hits1))
	# 	print("Hits @ 3: {:.6f}".format(hits3))
	# 	print("Hits @ 10: {:.6f}".format(hits10))
	#
	# 	if mrr > best_mrr:
	# 		best_mrr = mrr
	# 		torch.save({'state_dict': model.state_dict(), 'epoch': epoch+1}, model_state_file)
	# 		count = 0
	# 	else:
	# 		count += 1
	#
	# 	if hits1 > best_hits1:
	# 		best_hits1 = hits1
	# 	if hits3 > best_hits3:
	# 		best_hits3 = hits3
	# 	if hits10 > best_hits10:
	# 		best_hits10 = hits10
	#
	# 	print("Epoch {:04d} | Loss {:.4f} | Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f} | Forward {:.4f}s | Backward {:.4f}s".
	# 		  format(epoch+1, train_loss, best_mrr, best_hits1, best_hits3, best_hits10, forward_time[-1], backward_time[-1]))
	#
	# 	if count == args.counts:
	# 		break
		

print("training done")
print("Mean forward time: {:4f}s".format(np.mean(forward_time)))
print("Mean Backward time: {:4f}s".format(np.mean(backward_time)))
