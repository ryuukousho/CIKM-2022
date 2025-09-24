from utils import *
from torch import optim
import torch
from config import args
import scipy.sparse as sp
from attention_based_model import Attention_based_model
from evolution import calc_raw_mrr, calc_filtered_test_mrr
import warnings
warnings.filterwarnings(action='ignore')

# python test.py --dataset YAGO

torch.set_num_threads(2)
use_cuda = args.gpu >= 0 and torch.cuda.is_available()
device = torch.device("cuda:1" if use_cuda else "cpu")

if args.dataset == 'ICEWS14':
    train_data, train_times = load_quadruples('./data/{}'.format(args.dataset), 'train.txt')
    test_data, test_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')
    dev_data, dev_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')
else:
    train_data, train_times = load_quadruples('./data/{}'.format(args.dataset), 'train.txt')
    test_data, test_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')
    dev_data, dev_times = load_quadruples('./data/{}'.format(args.dataset), 'valid.txt')

all_times = np.concatenate([train_times, dev_times, test_times])
if args.dataset == 'ICEWS14':
    train_dev_times = train_times
    train_dev_test_times = np.concatenate([train_times, test_times])
else:
    train_dev_times = np.concatenate([train_times, dev_times])
    train_dev_test_times = np.concatenate([train_times, dev_times, test_times])

num_e, num_r = get_total_number('./data/{}'.format(args.dataset), 'stat.txt')
num_times = int(max(all_times) / args.time_stamp) + 1
print('num_times', num_times)

test_samples = []
for tim in test_times:
    print(str(tim) + '\t' + str(max(test_times)))
    data = get_data_with_t(test_data, tim)
    test_samples.append(len(data)) # 每个时间戳的事实数量

model = Attention_based_model(num_e, args.hidden_dim, num_r, num_times, args.k_v_dim, args.n_heads, args.d_ff, args.n_layers)
model.to(device)

all_tail_seq_obj = sp.csr_matrix(([], ([], [])), shape=(num_e * num_r, num_e))
all_tail_seq_sub = sp.csr_matrix(([], ([], [])), shape=(num_e * num_r, num_e))
for i in range(len(train_dev_times) - 1): # 不加最后一个时间戳
    tim_tail_seq_obj = sp.load_npz('./data/{}/history_seq/train_dev_test_h_r_history_seq_{}.npz'.format(args.dataset, train_dev_times[i]))
    tim_tail_seq_sub = sp.load_npz('./data/{}/history_seq_sub/train_dev_test_r_t_history_seq_{}.npz'.format(args.dataset, train_dev_times[i]))
    all_tail_seq_obj = all_tail_seq_obj + tim_tail_seq_obj
    all_tail_seq_sub = all_tail_seq_sub + tim_tail_seq_sub

model_state_file_obj = './results/bestmodel/{}/model_state.pth'.format(args.dataset)
model_state_file_sub = './results/bestmodel/{}_sub/model_state.pth'.format(args.dataset)
batch_size = args.batch_size

print("\nstart object testing:")
# use best model checkpoint
checkpoint_obj = torch.load(model_state_file_obj)
model.train()
model.load_state_dict(checkpoint_obj['state_dict'], False)
print("Using best epoch: {}".format(checkpoint_obj['epoch']))

obj_test_mrr, obj_test_hits1, obj_test_hits3, obj_test_hits10 = 0, 0, 0, 0
test_sample_read_obj = 0
test_sample_end_obj = 0

for test_samples_tim in range(len(test_samples)): # 对于每个测试集的时间戳
    test_sample_end_obj += test_samples[test_samples_tim] # test集第一个时间戳的事实数量
    test_sample_data = test_data[test_sample_read_obj:test_sample_end_obj, :] # 取第一个时间戳的所有事实
    n_batch = (test_sample_data.shape[0] + batch_size - 1) // batch_size

    tail_seq_rel = sp.load_npz('./data/{}/history_seq/h_r_seq_rel.npz'.format(args.dataset))
    aTemp = int(test_times[test_samples_tim])
    idx = 0
    for index, i in enumerate(train_dev_test_times):
        if i == aTemp:
            idx = index
    last_train_dev_test_appear_times_obj = sp.load_npz('./data/{}/history_seq/train_dev_test_h_r_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx - 1]))
    all_tail_seq_obj = all_tail_seq_obj + last_train_dev_test_appear_times_obj
    for idx in range(n_batch):
        test_batch_start = idx * batch_size
        test_batch_end = min(test_sample_data.shape[0], (idx + 1) * batch_size)
        test_batch_data = test_sample_data[test_batch_start: test_batch_end]
        true_batch_size_ = test_batch_end - test_batch_start

        test_label = torch.LongTensor(test_batch_data[:, 2])
        seq_idx = test_batch_data[:, 0] * num_r + test_batch_data[:, 1]

        train_dev_test_tail_seq_rel_idx = tail_seq_rel[seq_idx].todense()
        history_appear_times_dev_test_idx = all_tail_seq_obj[seq_idx].todense()
        # 求解历史重复事实dec_inputs
        dec_inputs_test = [list() for i in range(true_batch_size_)]  # (batch_size, num, 2)
        rel_temp_list = []
        for line in train_dev_test_tail_seq_rel_idx:
            rel_temp_list.append(np.array(np.where(line != 0))[1, 0])
        train_dev_test_tail_seq_rel_idx = np.asarray(rel_temp_list)
        for i, line in enumerate(history_appear_times_dev_test_idx[:, ]):
            a = np.array(np.where(line != 0))[1, :] # 得到batch中每一个事实的重复的尾 (r, t)
            for tail in a:
                dec_inputs_test[i].append([train_dev_test_tail_seq_rel_idx[i], tail])  # (r, t)
        num = 1 if max([len(l) for l in dec_inputs_test]) == 0 else max([len(l) for l in dec_inputs_test])  # 最大句子长度
        if args.dataset == "YAGO" or args.dataset == "WIKI":
            for history_seq in dec_inputs_test:
                if len(history_seq) < num:
                    history_seq.extend([[1, 0]] * (num - len(history_seq)))
        elif args.dataset == "ICEWS14":
            for history_seq in dec_inputs_test:
                if len(history_seq) < num:
                    history_seq.extend([[0, 0]] * (num - len(history_seq)))
        else:
            for history_seq in dec_inputs_test:
                if len(history_seq) < num:
                    history_seq.extend([[200, 200]] * (num - len(history_seq)))
        dec_inputs_test_ = torch.tensor(dec_inputs_test, dtype=torch.float) # (batch_size, num, 2)
        # 求解history_appear_times
        history_test_seq_obj = torch.Tensor(all_tail_seq_obj[seq_idx].todense())
        one_hot_tail_seq_obj = history_test_seq_obj.masked_fill(history_test_seq_obj != 0, 1)

        test_label, one_hot_tail_seq_obj, history_test_seq_obj, dec_inputs_test_ = test_label.to(device), one_hot_tail_seq_obj.to(device), history_test_seq_obj.to(device), dec_inputs_test_.to(device)
        test_score = model(test_batch_data, one_hot_tail_seq_obj, history_test_seq_obj, dec_inputs_test_, entity='object')
        if args.raw:
            tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_raw_mrr(test_score, test_label, hits=[1, 3, 10])
        else:
            tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_filtered_test_mrr(num_e, test_score,
                                                                               torch.LongTensor(train_data),
                                                                               torch.LongTensor(dev_data),
                                                                               torch.LongTensor(test_data),
                                                                               torch.LongTensor(test_batch_data),
                                                                               entity='object',
                                                                               hits=[1, 3, 10])
        obj_test_mrr += tim_mrr * len(test_batch_data)
        obj_test_hits1 += tim_hits1 * len(test_batch_data)
        obj_test_hits3 += tim_hits3 * len(test_batch_data)
        obj_test_hits10 += tim_hits10 * len(test_batch_data)
    test_sample_read_obj += test_samples[test_samples_tim]
obj_test_mrr = obj_test_mrr / test_data.shape[0]
obj_test_hits1 = obj_test_hits1 / test_data.shape[0]
obj_test_hits3 = obj_test_hits3 / test_data.shape[0]
obj_test_hits10 = obj_test_hits10 / test_data.shape[0]
print("test object-- Epoch {:04d} | Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f}".
      format(checkpoint_obj['epoch'], obj_test_mrr, obj_test_hits1, obj_test_hits3, obj_test_hits10))


print("\nstart subject testing:")
# use best model checkpoint
checkpoint_sub = torch.load(model_state_file_sub)
model.train()
model.load_state_dict(checkpoint_sub['state_dict'], False)
print("Using best epoch: {}".format(checkpoint_sub['epoch']))

sub_test_mrr, sub_test_hits1, sub_test_hits3, sub_test_hits10 = 0, 0, 0, 0
test_sample_read_sub = 0
test_sample_end_sub = 0

for test_samples_tim in range(len(test_samples)): # 对于每个测试集的时间戳
    test_sample_end_sub += test_samples[test_samples_tim] # test集第一个时间戳的事实数量
    test_sample_data = test_data[test_sample_read_sub:test_sample_end_sub, :] # 取第一个时间戳的所有事实
    n_batch = (test_sample_data.shape[0] + batch_size - 1) // batch_size

    tail_seq_rel_ = sp.load_npz('./data/{}/history_seq_sub/r_t_seq_rel.npz'.format(args.dataset))
    aTemp = int(test_times[test_samples_tim])
    idx = 0
    for index, i in enumerate(train_dev_test_times):
        if i == aTemp:
            idx = index
    last_train_dev_test_appear_times_sub = sp.load_npz('./data/{}/history_seq_sub/train_dev_test_r_t_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx - 1]))
    all_tail_seq_sub = all_tail_seq_sub + last_train_dev_test_appear_times_sub
    for idx in range(n_batch):
        test_batch_start = idx * batch_size
        test_batch_end = min(test_sample_data.shape[0], (idx + 1) * batch_size)
        test_batch_data = test_sample_data[test_batch_start: test_batch_end]
        true_batch_size_ = test_batch_end - test_batch_start

        test_label = torch.LongTensor(test_batch_data[:, 0])
        seq_idx = test_batch_data[:, 2] * num_r + test_batch_data[:, 1]

        train_dev_test_tail_seq_rel_idx_ = tail_seq_rel_[seq_idx].todense()
        history_appear_times_dev_test_idx_ = all_tail_seq_obj[seq_idx].todense()
        # 求解历史重复事实dec_inputs
        dec_inputs_test = [list() for i in range(true_batch_size_)] # (batch_size, num, 2)
        rel_temp_list = []
        for line in train_dev_test_tail_seq_rel_idx_:
            rel_temp_list.append(np.array(np.where(line != 0))[1, 0])
        train_dev_test_tail_seq_rel_idx_ = np.asarray(rel_temp_list)
        for i, line in enumerate(history_appear_times_dev_test_idx_[:, ]):
            a = np.array(np.where(line != 0))[1, :] # 得到batch中每一个事实的重复的头 (h, r)
            for head in a:
                dec_inputs_test[i].append([head, train_dev_test_tail_seq_rel_idx_[i]]) # (h, r)
        num = 1 if max([len(l) for l in dec_inputs_test]) == 0 else max([len(l) for l in dec_inputs_test]) # 最大句子长度
        if args.dataset == "YAGO" or args.dataset == "WIKI":
            for history_seq in dec_inputs_test:
                if len(history_seq) < num:
                    history_seq.extend([[1, 0]] * (num - len(history_seq)))
        elif args.dataset == "ICEWS14":
            for history_seq in dec_inputs_test:
                if len(history_seq) < num:
                    history_seq.extend([[0, 0]] * (num - len(history_seq)))
        else:
            for history_seq in dec_inputs_test:
                if len(history_seq) < num:
                    history_seq.extend([[200, 200]] * (num - len(history_seq)))
        dec_inputs_test_ = torch.tensor(dec_inputs_test, dtype=torch.float) # (batch_size, num, 2)
        # 求解history_appear_times
        history_test_seq_sub = torch.Tensor(all_tail_seq_sub[seq_idx].todense())
        one_hot_tail_seq_sub = history_test_seq_sub.masked_fill(history_test_seq_sub != 0, 1)

        test_label, one_hot_tail_seq_sub, history_test_seq_sub, dec_inputs_test_ = test_label.to(device), one_hot_tail_seq_sub.to(device), history_test_seq_sub.to(device), dec_inputs_test_.to(device)
        test_score = model(test_batch_data, one_hot_tail_seq_sub, history_test_seq_sub, dec_inputs_test_, entity='subject')
        if args.raw:
            tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_raw_mrr(test_score, test_label, hits=[1, 3, 10])
        else:
            tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_filtered_test_mrr(num_e, test_score,
                                                                               torch.LongTensor(train_data),
                                                                               torch.LongTensor(dev_data),
                                                                               torch.LongTensor(test_data),
                                                                               torch.LongTensor(test_batch_data),
                                                                               entity='subject',
                                                                               hits=[1, 3, 10])
        sub_test_mrr += tim_mrr * len(test_batch_data)
        sub_test_hits1 += tim_hits1 * len(test_batch_data)
        sub_test_hits3 += tim_hits3 * len(test_batch_data)
        sub_test_hits10 += tim_hits10 * len(test_batch_data)
    test_sample_read_sub += test_samples[test_samples_tim]
sub_test_mrr = sub_test_mrr / test_data.shape[0]
sub_test_hits1 = sub_test_hits1 / test_data.shape[0]
sub_test_hits3 = sub_test_hits3 / test_data.shape[0]
sub_test_hits10 = sub_test_hits10 / test_data.shape[0]
print("test subject-- Epoch {:04d} | Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f}".
      format(checkpoint_sub['epoch'], sub_test_mrr, sub_test_hits1, sub_test_hits3, sub_test_hits10))


test_mrr = (obj_test_mrr + sub_test_mrr) / 2
test_hits1 = (obj_test_hits1 + sub_test_hits1) / 2
test_hits3 = (obj_test_hits3 + sub_test_hits3) / 2
test_hits10 = (obj_test_hits10 + sub_test_hits10) / 2
print("\n\nfinal test --| Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f}".
      format(test_mrr, test_hits1, test_hits3, test_hits10))
print('end')
