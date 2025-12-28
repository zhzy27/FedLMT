import random
import time
import torch
import numpy as np
import os
import copy
import ray
import json
from pathlib import Path
from clients.clientFedLMT import clientFedLMT
from servers.serverBase import ServerBase
from utils.model_utils import generate_model



class FedLMT(ServerBase):

    def __init__(self, cfg, larger_model, logger,):
        super(FedLMT, self).__init__(cfg, larger_model, logger,)
        self.cfg = cfg
        self.ratio_LR = self.make_LR_ratio(current_round=0,) # 设置低秩率
        self.decom_rule = cfg['decom_rule'] # 这里存储的即为[0,0]从那一层开始分解
        self.model_rate = np.ones(self.num_clients)
        self.clients_params_idx = None # stores location information for all client-side local small models
        self.clients_obj = [clientFedLMT.remote(cfg) for _ in range(self.PROCESS_NUM)] # 这里创建了PROCESS_NUM个客户端进程，每个进程实例化一个对象
        # self.label_split = dataset_ref['label_type'] # record the types of labels that each client has

        self.current_round = 0
        self.global_model = larger_model.cpu()
        self.optimizer = self.make_optimizer(self.global_model, self.lr) # 联邦图像分类通常采用sgd+momentum选项，而非adam
        self.scheduler = self.make_scheduler(self.optimizer)      # 学习率衰减方式，图像分类常用余弦下降

        self.clients_personalized_params = [
            copy.deepcopy(self.global_model.personalized.state_dict())
            for _ in range(self.num_clients)] # 将初始参数赋值给所有客户端

        self.client_trained_indexes = None
        self.clients_test_loss1 = []
        self.clients_test_acc1 = []

        # this zero gradient update is needed to avoid a warning message, https://github.com/ildoonet/pytorch-gradual-warmup-lr/issues/8
        self.optimizer.zero_grad()
        self.optimizer.step()

    def make_LR_ratio(self, current_round):
        """
        Use fixed LR ratio for all clients.
        """
        each_client_rate = [self.cfg['ratio_LR'] for _ in range(self.cfg['num_users'])]
        each_client_rate = np.array(each_client_rate)
        return each_client_rate


    def personalized_test_model(self, seleceted_all=True):
        """
        test the personalized model
        :param seleceted_all: if false, only calculate the average accuracy of the clients participating in the current round.
        :return: evaluation: containing mean test accuracy and mean loss.
        """

        if seleceted_all:
            results = []
            for m in range(0, self.num_clients, self.PROCESS_NUM): # m = 0, 10, 20, ... 这里好像测试的全部模型，而非选中模型
                processes = []
                for k in range(m, min(m + self.PROCESS_NUM, self.num_clients)): # k = m, m+1, m+2, m+3 ...
                    model_id = ray.put([self.global_model.common.state_dict(), self.clients_personalized_params[k]]) # 存模型参数，方便别的进程拷贝
                    processes.append(self.clients_obj[k % self.PROCESS_NUM].test_personalized_model.remote(self.ratio_LR[k], k, [model_id])) # clients_obj实际上是PROCESS_NUM个进程而非客户端
                # results store test set loss and accuracy for each clients
                results.extend(ray.get(processes))
            return results
        else:
            # It seems there is a bug. --2023/10/15
            results = []
            for m in range(0, self.num_active_clients, self.PROCESS_NUM):
                processes = []
                for k in range(m, min(m + self.PROCESS_NUM, self.num_active_clients)):
                    model_id = ray.put([self.global_model.common.state_dict(), self.clients_personalized_params[k]])
                    processes.append(self.clients_obj[k % self.PROCESS_NUM].test_model_client.remote(self.ratio_LR[k], k, [model_id]))
                # results store test set loss and accuracy for each clients
                results.extend(ray.get(processes))
            return results

    def cal_clients_svdvals(self, seleceted_all=True):
        """
        calculate the smallest singular value of each client's personalized model for PFL setting;
        calculate the smallest singular value of the global model for conventional FL setting.
        :param seleceted_all: calculation is done on all clients if selected_all is True, otherwise
                            calculation is done on the active clients in this round.
        :return:
        """
        if seleceted_all:
            results = []
            for m in range(0, self.num_clients, self.PROCESS_NUM):
                processes = []
                for k in range(m, min(m + self.PROCESS_NUM, self.num_clients)):
                    model_id = ray.put([self.global_model.common.state_dict(), self.clients_personalized_params[k]])
                    processes.append(self.clients_obj[k % self.PROCESS_NUM].calculate_smallest_svdvals.remote(self.ratio_LR[k], k, [model_id]))
                # results store test set loss and accuracy for each clients
                results.extend(ray.get(processes))
            return results
        else:
            results = []
            for m in range(0, self.num_active_clients, self.PROCESS_NUM):
                processes = []
                for k in range(m, min(m + self.PROCESS_NUM, self.num_active_clients)):
                    model_id = ray.put([self.global_model.common.state_dict(), self.clients_personalized_params[k]])
                    processes.append(self.clients_obj[k % self.PROCESS_NUM].calculate_smallest_svdvals.remote(self.ratio_LR[k], k, [model_id]))
                # results store test set loss and accuracy for each clients
                results.extend(ray.get(processes))
            return results

    def change_model(self):
        self.global_model.recover_large_layer()
        model_type = np.unique(self.ratio_LR)
        client_models = {}
        for value in model_type:
            client_model = copy.deepcopy(self.global_model)
            client_model.decom_large_layer(ratio_LR=value)
            client_models[value] = client_model.personalized.state_dict()

        for user_id in range(self.num_clients):
            for value in model_type:
                if self.ratio_LR[user_id] == value:
                    self.clients_personalized_params[user_id] = copy.deepcopy(client_models[value])
                    break


    def train(self):
        for i in range(self.communication_round):
            t0 = time.time()
            self.user_idx = self.select_client() 
            self.ratio_LR = self.make_LR_ratio(current_round=i, ) # 实际上传入的轮数根本没用上，且实际这一步在初始化已经做过，在LMT多余，在HM中可能需要不同


            if i % self.evaluate_gap == 0:
                test_evaluation = self.personalized_test_model() # 测试所有（100个）客户端的

            # svd_vals = self.cal_clients_svdvals()

            lr = self.optimizer.param_groups[0]['lr']

            # if i % 100 == 0:
            #     self.save_model(self.global_model, path="./results/temp_model_file/", current_round=i)

            total_receive_packets, svd_vals = [], []
            K = min(self.num_active_clients, self.PROCESS_NUM) # 防止步长K超过客户端数量
            for m in range(0, self.num_active_clients, K):  # 每次启动K个客户端
                M = min(m + self.PROCESS_NUM, self.num_active_clients) # 当客户端个数不能整除时，保证不越界最后一个客户端
                self.broadcast(lr, self.user_idx[m: M], current_round=i,) # 将全局参数广播加载到选中客户端
                train_evaluation = ray.get([self.clients_obj[k].local_train.remote(k,) for k in range((M-m))]) # 阻塞等待本地计算，返回损失，准确率和奇异值
                receive_packets = ray.get([self.clients_obj[k].upload_stage.remote() for k in range((M-m))]) # 取出模型参数和训练样本数量
                total_receive_packets.extend(receive_packets) # 将该批次加入总批次中
                for eva in train_evaluation:
                    svd_vals.append(eva['svd_vals']) # 将奇异值取出来加入到总的中
                    del eva['svd_vals'] # 删除奇异值

            self.step(total_receive_packets, self.user_idx) # 聚合并更新参数
            self.scheduler.step() # 更新学习率
            t1 = time.time()

            self.log(i, t1-t0, train_evaluation, test_evaluation, svd_vals) #记录这一轮联邦信息

        self.save_results()
        self.save_model(self.global_model)

    def step(self, receive_packets, user_idx):
        """
        receive_packets contains clients_weights and clients_params.
        :param clients_weights: the weighted aggregation coefficient obtained according to the amount of data,
        :param clients_params: the model parameters returned by the client after local training
        :param user_idx: the index of clients participating in the current round
        :return:
        """
        clients_weights = np.array([i[0] for i in receive_packets]) # 取出每个客户端的的训练样本数
        clients_weights = clients_weights / clients_weights.sum() # 计算每个客户端的权重

        clients_large_params = [i[1] for i in receive_packets] # 取出参数
        self.aggregation(clients_weights, clients_large_params, user_idx) # 聚合参数
        self.current_round += 1


    def broadcast(self, lr, user_idx, current_round):

        clients_params = [
            [copy.deepcopy(self.global_model.common.state_dict()), self.clients_personalized_params[user_idx[i]]]
            for i in range(len(user_idx))] # 拷贝公共参数层和个性化参数层
        param_ids = [ray.put(client_param) for client_param in clients_params] # 为每个选中客户端打包参数
        ray.get([                                                                                   #这个get函数用来阻塞，等待下面几个子进程客户端执行完毕再继续
            self.clients_obj[m].update_config.remote(user_idx[m], self.ratio_LR, current_round, {
                'lr': lr,
                'model_rate': self.model_rate[user_idx[m]],
                'ratio_LR': self.ratio_LR[user_idx[m]],
                'client_params': param_ids[m],
                # 'label_type': self.label_split[user_idx[m]],
            }) # 将全局参数广播到选中的本地，并加载到客户端上
            for m in range(len(user_idx)) # 这里的user_idx已经截断过，不会越界
        ])

    def aggregation(self, clients_weights, local_parameters, user_idx):
        """
        :param clients_weights:
        :param local_parameters:
        :param user_idx:
        :return:
        """

        new_common = self.global_model.common.cpu().state_dict()
        for k, v in new_common.items():
            new_common[k] = torch.zeros(v.shape) # 全局参数清零
        for weight, client_model in zip(clients_weights, local_parameters):
            for k, v in client_model['common'].items():
                new_common[k] += weight * v
        self.global_model.common.load_state_dict(new_common)

        new_personalized = self.global_model.personalized.cpu().state_dict()
        for k, v in new_personalized.items():
            new_personalized[k] = torch.zeros(v.shape)
        for weight, client_model in zip(clients_weights, local_parameters):
            for k, v in client_model['personalized'].items():
                new_personalized[k] += weight * v
        self.global_model.personalized.load_state_dict(new_personalized)
        # store each client's personalized layers
        self.clients_personalized_params = [
            self.global_model.personalized.state_dict()
            for _ in range(self.num_clients)]


        # print("Done")


















