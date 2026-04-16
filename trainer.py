import numpy as np
import torch
import torch.nn.functional as F
import traceback
from pyhealth.metrics import binary_metrics_fn
from tqdm import tqdm
from torch import autograd
import pickle
# from pyhealth.datasets import MIMIC4Dataset, MIMIC3Dataset
from utils import prepare_labels, get_sample_loader, visit_level, code_level, calculate_sensitivity, \
    calculate_specificity, log_outmemory


def training(data_loader, model, label_tokenizer, optimizer, label_name, log_outmemory_txt_path, lambda_causal, device):
    model.train()
    train_loss, avg_loss = 0, 0
    with tqdm(total=len(data_loader), desc="Training", unit="batch") as pbar:
        for batch_idx, data in enumerate(data_loader):
            optimizer.zero_grad()
            if type(data) == dict:
                label = prepare_labels(data[label_name], label_tokenizer).to(device)
            else:
                label = prepare_labels(data[0][label_name], label_tokenizer).to(device)

            # 开始检测是否有nan，会显著的增加运行时间
            # with autograd.detect_anomaly():
            try:
                out, aux = model(data, return_aux=True)
                # out = model(data)

                # if torch.isnan(out).any() or torch.isinf(out).any():
                #     exit("前向输出中有NaN或Inf值！")
                loss = F.binary_cross_entropy_with_logits(out, label)
                # lambda_causal = 0.2
                total_loss = loss + lambda_causal * aux['causal_consistency_loss']
                # if torch.isnan(loss).any() or torch.isinf(loss).any():
                #     exit("损失中有NaN或Inf值！")
                total_loss.backward()
                optimizer.step()

                train_loss = train_loss + total_loss.item()
                avg_loss = train_loss / (batch_idx + 1)
            except torch.cuda.OutOfMemoryError:
                error_log = traceback.format_exc()
                log_outmemory(data, error_log, log_outmemory_txt_path)
                pbar.update(1)
                pbar.set_postfix(avg_loss=f"{avg_loss:.4f}")
                del data
                torch.cuda.empty_cache()
                continue

            

            # 网上搜的，清理显存，不然显存会叠起来，100g也不够用
            del data, out, total_loss
            torch.cuda.empty_cache()

            # 更新进度条
            pbar.update(1)
            pbar.set_postfix(avg_loss=f"{avg_loss:.4f}")

    return avg_loss


def evaluating(data_loader, model, label_tokenizer, label_name, lambda_causal, device):
    model.eval()
    val_loss, avg_loss = 0, 0
    y_t_all, y_p_all = [], []
    with torch.no_grad():
        with tqdm(total=len(data_loader), desc="Evaluating", unit="batch") as pbar:
            for batch_idx, data in enumerate(data_loader):
                if type(data) == dict:
                    label = prepare_labels(data[label_name], label_tokenizer).to(device)
                else:
                    label = prepare_labels(data[0][label_name], label_tokenizer).to(device)

                # out = model(data)
                # loss = F.binary_cross_entropy_with_logits(out, label)

                out, aux = model(data, return_aux=True)
                bce_loss = F.binary_cross_entropy_with_logits(out, label)
                # lambda_causal = 0.1
                loss = bce_loss + lambda_causal * aux['causal_consistency_loss']

                val_loss += loss.detach().cpu().numpy()
                avg_loss = val_loss / (batch_idx + 1)

                y_t = label.cpu().numpy()
                y_p = torch.sigmoid(out).detach().cpu().numpy()
                y_t_all.append(y_t)
                y_p_all.append(y_p)
                
                # patient_id: 10174 visit_id: 126170
                # if data['patient_id'][0] == '10174' and data['visit_id'][0] == '126170':
                #     print(y_t.astype(int).tolist())
                #     print(np.where(y_p > 0.5, 1, 0).astype(int).tolist())

                # 网上搜的，清理显存，不然显存会叠起来，100g也不够用
                del data, out, loss
                torch.cuda.empty_cache()

                # 更新进度条
                pbar.update(1)
                pbar.set_postfix(avg_loss=f"{avg_loss:.4f}")

            y_true = np.concatenate(y_t_all, axis=0)
            y_prob = np.concatenate(y_p_all, axis=0)
            y_pred = np.where(y_prob > 0.5, 1, 0)

            code_level_results = code_level(y_true, y_prob)
            visit_level_results = visit_level(y_true, y_prob)

            sensitivity = calculate_sensitivity(y_true, y_pred)
            specificity = calculate_specificity(y_true, y_pred)
            sensitivity = np.mean(sensitivity)
            specificity = np.mean(specificity)

            # with open('test_samples.pkl', 'wb') as f:
            #     pickle.dump(data_loader, f)

            # with open('test_samples_y_true.pkl', 'wb') as f:
            #     pickle.dump(y_true, f)

            # with open('test_samples_y_preb.pkl', 'wb') as f:
            #     pickle.dump(y_pred, f)

            y_true = y_true.ravel()
            y_prob = y_prob.ravel()

            metrics = binary_metrics_fn(y_true, y_prob,
                                        metrics=["f1", "jaccard", "roc_auc", "pr_auc"])

    return avg_loss, metrics, code_level_results, visit_level_results, sensitivity, specificity


def testing(data_loader, test_epochs, model, label_tokenizer, sample_size, label_name, lambda_causal, device):
    results = []
    for epoch in range(test_epochs):
        print(f'\nTesting Epoch {epoch + 1}/{test_epochs}')
        sample_loader = get_sample_loader(data_loader, sample_size)

        _, metrics, code_level_results, visit_level_results, sensitivity, specificity = evaluating(sample_loader, model,
                                                                                                   label_tokenizer,
                                                                                                   label_name, lambda_causal, device)

        # 打印结果
        print(f'F1: {metrics["f1"]:.4f}, '
              f'Jaccard: {metrics["jaccard"]:.4f}, '
              f'ROC-AUC: {metrics["roc_auc"]:.4f}, '
              f'PR-AUC: {metrics["pr_auc"]:.4f}, '
              f'sensitivity: {sensitivity:.4f}, '
              f'specificity: {specificity:.4f}'
              )

        results.append([metrics["f1"], metrics["jaccard"], metrics["roc_auc"],
                        metrics["pr_auc"]] + list(code_level_results) + list(visit_level_results) +
                       [sensitivity, specificity])

    results = np.array(results)
    mean, std = results.mean(axis=0), results.std(axis=0)
    metric_list = ['F1', 'Jaccard', 'ROC-AUC', 'PR-AUC',
                   'code-10', 'code-20', 'code-30', 'code-40', 'code-50', 'code-60', 'code-70', 'code-80',
                   'visit-10', 'visit-20', 'visit-30', 'visit-40', 'visit-50', 'visit-60', 'visit-70', 'visit-80',
                   'sensitivity', 'specificity']
    outstring = ''.join([
        "{}:\t{:.4f} $\\pm$ {:.4f} & \n".format(metric_list[idx], m, s)
        for idx, (m, s) in enumerate(zip(mean, std))
    ])

    return outstring
