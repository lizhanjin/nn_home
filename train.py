from model import Model
from dataloader import Homogeneous
from utils import compute_loss, compute_acc, construct_negative_graph, evaluate, rebuild, compute_precision, gen_k_mask, Hit1
import torch
import argparse
import sys
import logging
from tqdm import tqdm, trange
from torch.optim.lr_scheduler import StepLR
import time
import dgl
import numpy as np
import time

np.set_printoptions(threshold=np.inf)


def main(args):
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    if args.use_cuda:
        device = 'cuda:0'
    else:
        device = "cpu"
    data = Homogeneous(dataset=args.dataset,
                       deepwalk_=args.dw,
                       feat_dim=args.feat_dim,
                       lr=args.lr,
                       e_dim=args.e_dim,
                       walk_length=args.walk_length,
                       window_size=args.window_size,
                       batch_size=args.dw_batch_size,
                       n_epoch=args.dw_n_epoch,
                       train_proportion=args.train_proportion,
                       dw_feat_dim=args.dw_feat_dim,
                       mix_proportion=args.mix_proportion,
                       device=device)
    L, R =data.L, data.R
    graph = data[0].to(device)
    num_wkr, num_tsk = data.num_wkr, data.num_tsk  # 工人集 任务集
    node_features = graph.ndata['a_feat']

    in_feat = node_features.shape[1]   # 修改   gcae输入维度

    out_feat = 128   # 手动定义gcae的输出维度


    model = Model(feat_dim=args.feat_dim, hidden_features=args.hidden_features, out_features=args.out_features,
                  e_dim=args.e_dim, num_wkr=num_wkr, num_tsk=num_tsk, gru_layer=args.gru_layer, in_feat = in_feat, out_feat = out_feat)  # 添加in_feat out_feat
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(opt, step_size=args.step_size, gamma=args.gamma)

    b_epoch, b_loss, b_acc, b_hit1, b_model = 0, 100, 0,0, None
    train_mask = graph.edata['train_mask']
    valid_mask = graph.edata['valid_mask']
    test_mask = graph.edata['test_mask']

    # remove_idx = torch.tensor(np.arange(len(graph.edata['t_feat'])), dtype=torch.int64)[test_mask]
    T1 = time.perf_counter()

    count = 0
    last_loss = 0
    for epoch in range(args.n_epoch):
        model.train()                           #模型训练

        negative_graph = construct_negative_graph(graph, args.neg_sample, device, args.dataset, num_wkr)   #生成负采样图

        # train_g = dgl.remove_edges(graph, remove_idx)
        # train_neg_g = dgl.remove_edges(graph, remove_idx)

        pos_score, neg_score, h = model(graph, negative_graph, node_features, graph.all_edges())  # node_features = features
        new_train_mask = gen_k_mask(train_mask,args.neg_sample)
        train_loss = compute_loss(pos_score[train_mask], neg_score[new_train_mask])
        if (last_loss - train_loss).__abs__() < 0.01:
            count = count + 1
            last_loss = train_loss
        else:
            count = 0
        if count == 5:
            with open("./models/detail_log.txt", "a+") as f:
                print("terminate at epoch {}".format(epoch), file=f)
            f.close()
            break
        # train_loss = entropy_loss(pos_score[train_mask], neg_score[train_mask])
        train_acc = compute_acc(pos_score[train_mask], neg_score[new_train_mask], args.neg_sample)

        opt.zero_grad()
        train_loss.backward()
        opt.step()
        scheduler.step()

        logger.info("   Epoch:{}   loss:{:.3f}   accuracy:{:.3f}".format(epoch + 1, train_loss.item(), train_acc))
        if (epoch + 1) % args.eval_cycle == 0:
            evaluate_loss, evaluate_acc, evaluate_precision, evaluate_hit1 = evaluate(model=model, graph=graph,
                                                                       negative_graph=negative_graph,
                                                                       node_features=node_features,
                                                                       valid_mask=valid_mask,
                                                                       neg_sample=args.neg_sample, remove_idx=None,
                                                                       name="valid", L=L ,R=R)
            b_loss = evaluate_loss.item() if evaluate_loss.item() < b_loss else b_loss
            b_model = torch.save(model, './models/evaluate/{}_e_model.pt'.format(
                args.dataset)) if b_acc < evaluate_acc else b_model
            b_epoch = epoch + 1 if b_acc < evaluate_acc else b_epoch
            b_acc = evaluate_acc if b_acc < evaluate_acc else b_acc
            b_hit1 = evaluate_hit1 if b_hit1 < evaluate_hit1 else b_hit1
            logger.info(
                "valid---------------------------------------------\n"
                "\t\t\t  loss:{:.3f}   accuracy:{:.3f}   precision:{:.3f}  Hit@1:{:.3f}\n"
                "\t\t\t  valid---------------------------------------------".format(
                    evaluate_loss, evaluate_acc, evaluate_precision, evaluate_hit1))

    logger.info("epoch:{}\nloss:{:.3f}\naccuracy:{:.3f}\nHit@1:{:.3f}".format(b_epoch, b_loss, b_acc, b_hit1))
    # Final test
    negative_graph = construct_negative_graph(graph, args.neg_sample, device, args.dataset, num_wkr)
    test_loss, test_acc, test_precision, test_hit1 = evaluate(model=model, graph=graph, negative_graph=negative_graph,
                                                   node_features=node_features, valid_mask=test_mask,
                                                   neg_sample=args.neg_sample, remove_idx=None, name="test", L=L,R=R)
    torch.save(model, './models/test/{}_t_model.pt'.format(args.dataset))
    T2 = time.perf_counter()
    print("Final test:\nloss:{:.3f}  accuracy:{:.3f}  hit@1:{:.3f}".format(test_loss, test_acc, test_hit1))
    with open("./log/detail_log.txt", 'a+') as f:
        print("{}".format(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())), file=f)
        print("Time:{:.3f}s".format((T2 - T1)), file=f)
        print("{}".format(args), file=f)
        print("epoch:{}  loss:{:.3f}  accuracy:{:.3f} hit@1:{:.3f}".format(b_epoch, b_loss, b_acc, b_hit1), file=f)
        print("Final test:\nloss:{:.3f}  accuracy:{:.3f}  precision:{:.3f}  hit@1:{:.3f}\n".format(test_loss, test_acc, test_precision, test_hit1), file=f)
    with open("./models/{}_mask.txt".format(args.dataset), 'w+') as ff:
        ff.write("{}\n{}\n{}\n".format(list(train_mask.cpu().numpy()), list(valid_mask.cpu().numpy()), list(test_mask.cpu().numpy())))

    node_embeddings = model.sage(graph, node_features)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument("--use_cuda", type=bool, default=True, help="Whether to use cuda.")
    parser.add_argument("--dw", type=bool, default=True,
                        help="Whether to use deep walk to generate features for nodes.")
    parser.add_argument("--feat_dim", type=int, default=128, help="Nodes' feature dimension.")
    parser.add_argument("--hidden_features", type=int, default=128, help="SAGE model hidden layer input dimension.")
    parser.add_argument("--out_features", type=int, default=1, help="SAGE model output layer output dimension.")
    parser.add_argument("--lr", type=float, default=0.001, help="SAGE model learning rate.")
    parser.add_argument("--dw_lr", type=float, default=0.005, help="deep walk learing rate.")
    parser.add_argument("--dataset", type=str, default="MG", help="dataset name")
    parser.add_argument("--train_proportion", type=float, default=0.6)
    parser.add_argument("--e_dim", type=int, default=128, help="edge feature dimension.")
    parser.add_argument("--n_epoch", type=int, default=200, help="SAGE train epochs.") # 200
    parser.add_argument("--dw_n_epoch", type=float, default=50, help="deep walk train epochs.")
    parser.add_argument("--dw_feat_dim", type=int, default=128, help="deep walk feat deam.")
    parser.add_argument("--dw_batch_size", type=float, default=64, help="deep walk data batch size.")
    parser.add_argument("--neg_sample", type=int, default=4, help="Number of negative subgraph sample, for one nodes.") # 2
    parser.add_argument("--walk_length", type=int, default=50, help="deep walk model's walk length.")
    parser.add_argument("--window_size", type=int, default=2, help="deep walk model's window size.")
    parser.add_argument("--gamma", type=int, default=0.1, help="dynamic learning rate gamma.")
    parser.add_argument("--step_size", type=int, default=100, help="dynamic learning rate step size.")
    parser.add_argument("--eval_cycle", type=int, default=10, help="cycle of evaluate")
    parser.add_argument("--gru_layer", type=int, default=1, help="gru layer num")
    parser.add_argument("--mix_proportion", type=float, default=0.05, help="original data proportion")

    args = parser.parse_args()
    main(args)
    # # k = [2,3,4,5]
    # # for i in range(len(k)):
    # #     args.neg_sample = k[i]
    # #     main(args)
    #
    # # feat_dim = [32,64,128]
    # args.train_proportion = 0.6
    # k = [1]
    # # with open("./log/detail_log.txt",'a+') as f:
    # #     print("----feat_dim----",file=f)
    # #     f.close()
    # # for i in range(len(feat_dim)):
    # #     args.feat_dim = feat_dim[i]
    # #     args.hidden_features = feat_dim[i]
    # #     args.dw_feat_dim = feat_dim[i]
    # #     args.e_dim = feat_dim[i]
    # #     datasets = ["MG", "WS", "2018_ratings", "activity_keyboard", "Reviews", "tomato", "wine"]
    # #     for j in range(len(datasets)):
    # #         args.dataset = datasets[j]
    # #         main(args)
    # with open("./log/detail_log.txt",'a+') as f:
    #     print("----neg_sample----",file=f)
    #     f.close()
    # for i in range(len(k)):
    #     datasets = ["2018_ratings","activity_keyboard", "Reviews", "tomato", "wine"]
    #     args.neg_sample = k[i]
    #     for j in range(len(datasets)):
    #         args.dataset = datasets[j]
    #
    # # args.train_proportion = 0.4

