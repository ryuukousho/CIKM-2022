import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from config import args

device = torch.device("cuda:1")

class Attention_based_model(nn.Module):
    # vocabulary: 实体集num_e
    def __init__(self, vocab_dim, h_dim, num_rels, num_times, k_v_dim, n_heads, d_ff, n_layers): # num_e 200 2*num_r 时间戳数目 64 8 2048 6
        super(Attention_based_model, self).__init__()

        self.vocab_dim = vocab_dim # num_e
        self.h_dim = h_dim # 200
        self.num_rels = num_rels # 需要将反关系加入关系集
        self.num_times = num_times
        self.d_k = self.d_v = k_v_dim

        self.ent_init_embeds = nn.Parameter(torch.Tensor(vocab_dim, h_dim)) # (num_e, 200)
        self.w_relation = nn.Parameter(torch.Tensor(num_rels, h_dim)) # (num_rels, 200)

        self.tim_init_embeds = nn.Parameter(torch.Tensor(1, h_dim)) # (1, 200)

        self.mlp = nn.Linear(h_dim * 2, vocab_dim)  # 400 -> num_e
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

        # h_dim_3, d_k, d_v, n_heads, d_ff, n_layers, output_dim
        self.history_decoder_channel = History_decoder_channel(h_dim * 2, h_dim * 3, self.d_k, self.d_v, n_heads, d_ff, n_layers, self.vocab_dim)
        # h_dim_3, d_k, d_v, n_heads, d_ff, n_layers, output_dim
        self.global_encoder_channel = Global_encoder_channel(h_dim * 3, self.vocab_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.ent_init_embeds, gain=nn.init.calculate_gain('relu')) # relu_gain 1.4142135623730951
        nn.init.xavier_uniform_(self.w_relation, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.tim_init_embeds, gain=nn.init.calculate_gain('relu'))

    def get_init_time(self, quadrupleList):
        T_idx = quadrupleList[:, 3] / args.time_stamp  # 第几个时间戳
        init_tim = torch.Tensor(self.num_times, self.h_dim)  # (189, 200)
        for i in range(self.num_times):  # 对于每一个时间戳
            init_tim[i] = torch.Tensor(self.tim_init_embeds.cpu().detach().numpy().reshape(self.h_dim)) * (i + 1)  # .detach()表示时间的嵌入不参与训练反向传播与更新，并且顺序的时间戳有倍数关系
        init_tim = init_tim.to(device)
        T = init_tim[T_idx]  # 取出当前batch的时间戳嵌入
        return T

    def get_raw_m_t(self, quadrupleList):
        h_idx = quadrupleList[:, 0]
        r_idx = quadrupleList[:, 1]
        t_idx = quadrupleList[:, 2]

        h = self.ent_init_embeds[h_idx]
        r = self.w_relation[r_idx]
        return h, r
    
    def get_raw_m_t_sub(self, quadrupleList):
        h_idx = quadrupleList[:, 0]
        r_idx = quadrupleList[:, 1]
        t_idx = quadrupleList[:, 2]

        t = self.ent_init_embeds[t_idx]
        r = self.w_relation[r_idx]
        return t, r

    def forward(self, quadruple, one_hot_tail_seq, history_tail_seq, dec_inputs, entity): # batch_size个事实  (batch_size, num, 3) (batch_size, num_e) (batch_size, num_e) (batch_size, num, 2)  object
        if entity == 'object': # object
            h, r = self.get_raw_m_t(quadruple) # 得到batch_size个h和r的嵌入 (batch_size, 200)
            T = self.get_init_time(quadruple) # 得到当前batch的batch_size个时间戳的嵌入 (batch_size, 200)
            enc_inputs = torch.cat((h, r, T), dim=1) # (batch_size, 600)
            dec_query_outputs = torch.cat((h, r), dim=1).unsqueeze(1) # (batch_size, 1, 400)

            # global_encoder_score enc_inputs:(batch_size, 600)(r, t, T)
            global_encoder_score = self.global_encoder_channel(enc_inputs) # (batch_size, output_dim)
            # history_decoder_score
            r_dec, t_dec = dec_inputs[:, :, 0].long(), dec_inputs[:, :, 1].long()
            r_dec_emb, t_dec_emb = self.w_relation[r_dec], self.ent_init_embeds[t_dec]
            dec_history_outputs = torch.cat((r_dec_emb, t_dec_emb), dim=2)  # (batch_size, num, 400)
            history_decoder_score = self.history_decoder_channel(dec_query_outputs, dec_inputs, dec_history_outputs, one_hot_tail_seq, history_tail_seq, T)
        if entity == 'subject':
            t, r = self.get_raw_m_t_sub(quadruple)
            T = self.get_init_time(quadruple)
            enc_inputs = torch.cat((r, t, T), dim=1)
            dec_query_outputs = torch.cat((r, t), dim=1).unsqueeze(1)
            # global_encoder_score
            global_encoder_score = self.global_encoder_channel(enc_inputs)
            # history_decoder_score
            h_dec, r_dec = dec_inputs[:, :, 0].long(), dec_inputs[:, :, 1].long()
            h_dec_emb, r_dec_emb = self.ent_init_embeds[h_dec], self.w_relation[r_dec]
            dec_history_outputs = torch.cat((h_dec_emb, r_dec_emb), dim=2)
            history_decoder_score = self.history_decoder_channel(dec_query_outputs, dec_inputs, dec_history_outputs, one_hot_tail_seq, history_tail_seq, T)
        a = args.alpha
        score = history_decoder_score * a + global_encoder_score * (1-a) # alpha为history_decoder_score所占的权重
        score = torch.log(score) # (batch_size, output_dim)
        return score
    def regularization_loss(self, reg_param):
        regularization_loss = torch.mean(self.w_relation.pow(2)) + torch.mean(self.ent_init_embeds.pow(2)) + torch.mean(self.tim_init_embeds.pow(2))
        return regularization_loss * reg_param

class Global_encoder_channel(nn.Module):
    def __init__(self, h_dim_3, output_dim):
        super(Global_encoder_channel, self).__init__()
        self.W_mlp = nn.Linear(h_dim_3, output_dim) # 600 -> output_dim
    def forward(self, enc_inputs):
        '''
        enc_inputs: (batch_size, 600) 拼接的实体+关系的嵌入
        '''
        global_channel_score = self.W_mlp(enc_inputs) # (batch_size, output_dim)
        return F.softmax(global_channel_score, dim=1) # (batch_size, output_dim)
    
class History_decoder_channel(nn.Module):
    '''
    输入：历史中出现的一跳重复事实的(r, t)和两跳事实(r_, t_)(暂时没做)的嵌入；query的嵌入(h, r)
         (num, 600)                                                    (1, 600)
    '''
    def __init__(self, h_dim_2, h_dim_3, d_k, d_v, n_heads, d_ff, n_layers, output_dim):
        super(History_decoder_channel, self).__init__()
        self.mlp = nn.Linear(h_dim_3, output_dim) # 600 -> 10623
        self.layers = nn.ModuleList([DecoderLayer(h_dim_2, d_k, d_v, n_heads, d_ff) for _ in range(n_layers)])
        self.tanh = nn.Tanh()
    def forward(self, dec_query_outputs, dec_inputs, dec_history_outputs, one_hot_tail_seq, history_tail_seq, T):
        '''
        :param dec_query_outputs: (batch_size, 1, h_dim_2)
        :param dec_inputs: (batch_size, num, 2)
        :param dec_history_outputs: (batch_size, num, h_dim_2) dec_history_outputs由dec_inputs查找嵌入得到
        :param one_hot_tail_seq: (batch_size, output_dim)
        :param history_tail_seq: (batch_size, output_dim)
        :param T: (batch_size, 200)
        :return:
        '''
        # pad in YAGO: (1, 0)
        # pad in WIKI: (1, 0)
        # pad in ICEWS14: (0, 0)
        # pad in ICEWS18: (200, 200)
        # pad in GDELT: (200, 200)
        padding = torch.Tensor([1, 0])
        dec_self_attn_mask = get_attn_pad_mask(dec_inputs, padding) # (batch_size, 1, num)
        for layer in self.layers:
            dec_query_outputs, dec_history_outputs = layer(dec_query_outputs, dec_history_outputs, dec_self_attn_mask) # dec_query_outputs: (batch_size, 1, h_dim_3) dec_history_outputs: (batch_size, num, h_dim_3)
        history_decoder_output = torch.squeeze(dec_query_outputs, 1) # (batch_size, h_dim_2)
        history_decoder_output_with_t = torch.cat((history_decoder_output, T), dim=1) # (batch_size, h_dim_3)
        score = self.mlp(history_decoder_output_with_t) # (batch_size, output_dim)
        q_score = self.tanh(score)
        decoder_mask = torch.tensor(np.array(one_hot_tail_seq.cpu() == 0, dtype=float) * (-100)) # 等于0变成-100，等于1变成0
        decoder_mask = decoder_mask.to(device)

        temp_mask = torch.tensor(np.array(one_hot_tail_seq.cpu() == 0, dtype=float) * (-1e9)) # 等于0变成-1e9，等于1变成0
        temp_mask = temp_mask.to(device)
        decoder_history = F.softmax(history_tail_seq + temp_mask, dim=1) * 2 # (batch_size, output_dim)
        history_channel_score = q_score + decoder_mask + decoder_history
        return F.softmax(history_channel_score, dim=1) # (batch_size, output_dim)

def get_attn_pad_mask(batch_seq, padding):
    '''
    batch_seq: (batch_size, num, 2) num为一个batch中历史重复事件最多的事实的历史重复事件的个数, 长度不足num的事实采用padding补充长度为num
    '''
    batch_size, len_seq = batch_seq.size()[0], batch_seq.size()[1] # num
    attn_mask = torch.zeros(batch_size, len_seq)
    for i in range(batch_size):
        for j in range(len_seq):
            if batch_seq[i, j].equal(padding.to(device)):
                attn_mask[i, j] = torch.Tensor([True]).to(device)
            else:
                attn_mask[i, j] = torch.Tensor([False]).to(device) # (batch_size, num)
    pad_attn_mask = attn_mask.unsqueeze(1) # (batch_size, 1, num), True is masked
    pad_attn_mask = torch.gt(pad_attn_mask, 0)
    return pad_attn_mask.to(device) # (batch_size, 1, num)

class MultiHeadAttention(nn.Module):
    def __init__(self, h_dim_2, d_k, d_v, n_heads):
        super(MultiHeadAttention, self).__init__()
        self.W_Q = nn.Linear(h_dim_2, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(h_dim_2, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(h_dim_2, d_v * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d_v, h_dim_2, bias=False)
        self.h_dim_2 = h_dim_2
        self.d_k = d_k
        self.d_v = d_v # d_k = d_v = d_q
        self.n_heads = n_heads
    def forward(self, input_Q, input_K, input_V, attn_mask): # enc_query_inputs, enc_history_inputs, enc_history_inputs
        '''
        input_Q: (batch_size, 1, h_dim_2)
        input_K: (batch_size, num, h_dim_2)
        input_V: (batch_size, num, h_dim_2)
        attn_mask: (batch_size, 1, num)
        '''
        residual, batch_size = input_Q, input_Q.size(0)
        # (B, S, D) -proj-> (B, S, D_new) -split-> (B, S, H, W) -trans-> (B, H, S, W)
        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1,2) # Q: (batch_size, n_heads, 1, d_k)
        K = self.W_K(input_K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1,2) # K: (batch_size, n_heads, num, d_k)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d_v).transpose(1,2) # V: (batch_size, n_heads, num, d_v)

        attn_mask = attn_mask.unsqueeze(1).repeat(1, self.n_heads, 1, 1) # attn_mask : (batch_size, n_heads, 1, num)
        context = ScaledDotProductAttention(self.d_k)(Q, K, V, attn_mask)
        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d_v) # context: (batch_size, 1, n_heads * d_v)
        output = self.fc(context) # (batch_size, 1, h_dim_2)
        return nn.LayerNorm(self.h_dim_2).to(device)(output + residual) # (batch_size, 1, h_dim_2)

class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k
    def forward(self, Q, K, V, attn_mask):
        '''
        Q: (batch_size, n_heads, 1, d_k)
        K: (batch_size, n_heads, num, d_k)
        V: (batch_size, n_heads, num, d_v)
        attn_mask: (batch_size, n_heads, 1, num)
        '''
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(self.d_k) # scores : (batch_size, n_heads, 1, num)
        scores.masked_fill_(attn_mask, -1e9) # (batch_size, n_heads, 1, num) 用-1e9填充scores中attn_mask中值为1的位置
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, V) # (batch_size, n_heads, 1, d_v)
        return context # (batch_size, n_heads, 1, d_v)

class FeedForwardNet(nn.Module):
    def __init__(self, h_dim_2, d_ff):
        super(FeedForwardNet, self).__init__()
        self.h_dim_2 = h_dim_2
        self.fc = nn.Sequential(
            nn.Linear(h_dim_2, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, h_dim_2, bias=False)
        )
    def forward(self, inputs):
        '''
        inputs: (batch_size, 1, h_dim_2)
        '''
        residual = inputs
        output = self.fc(inputs)
        # nn.LayerNorm(x)会对输入的最后一维进行归一化, x需要和输入的最后一维一样大
        return nn.LayerNorm(self.h_dim_2).to(device)(output + residual) # (batch_size, 1, h_dim_2)

class DecoderLayer(nn.Module):
    def __init__(self, h_dim_2, d_k, d_v, n_heads, d_ff):
        super(DecoderLayer, self).__init__()
        self.dec_self_attn = MultiHeadAttention(h_dim_2, d_k, d_v, n_heads)
        self.pos_ffn = FeedForwardNet(h_dim_2, d_ff)
    def forward(self, dec_query_inputs, dec_history_inputs, dec_self_attn_mask):
        '''
        dec_query_inputs: (batch_size, 1, h_dim_2)
        dec_history_iutputs: (batch_size, num, h_dim_2) 由dec_inputs得到
        dec_self_attn_mask: (batch_size, 1, num)
        '''
        # enc_query_inputs生成Q矩阵, enc_history_inputs生成K, V矩阵
        dec_outputs = self.dec_self_attn(dec_query_inputs, dec_history_inputs, dec_history_inputs, dec_self_attn_mask) # (batch_size, 1, h_dim_2)
        dec_query_outputs = self.pos_ffn(dec_outputs) # (batch_size, 1, h_dim_2)
        dec_history_outputs = dec_history_inputs
        return dec_query_outputs, dec_history_outputs # dec_query_outputs: (batch_size, 1, h_dim_2) dec_history_outputs: (batch_size, num, h_dim_2)
