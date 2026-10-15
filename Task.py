from utils import get_init_tokenizers
from pyhealth.tokenizer import Tokenizer


def initialize_task(task_dataset, args):
    """任务定义"""
    if args.task == 'drug_rec':
        Tokenizers_visit_event = get_init_tokenizers(task_dataset, keys=['conditions', 'procedures', 'drugs_hist'])
        Tokenizers_monitor_event = get_init_tokenizers(task_dataset,
                                                       keys=['lab_item', 'lab_flag', 'inj_item', 'inj_amt'])
        label_tokenizer = Tokenizer(tokens=task_dataset.get_all_tokens('drugs'))
        label_size = len(task_dataset.get_all_tokens('drugs'))
    elif args.task == 'diag_pred':
        Tokenizers_visit_event = get_init_tokenizers(task_dataset, keys=['cond_hist', 'procedures', 'drugs'])
        Tokenizers_monitor_event = get_init_tokenizers(task_dataset,
                                                       keys=['lab_item', 'lab_flag', 'inj_item', 'inj_amt'])
        label_tokenizer = Tokenizer(tokens=task_dataset.get_all_tokens('conditions'))
        label_size = len(task_dataset.get_all_tokens('conditions'))
    elif args.task == 'diag_pred_cmg':
        Tokenizers_visit_event = get_init_tokenizers(task_dataset, keys=['cond_hist', 'procedures', 'drugs'])
        Tokenizers_monitor_event = get_init_tokenizers(task_dataset,
                                                       keys=['lab_item', 'lab_flag', 'inj_item', 'inj_org_amt_levels'])
        label_tokenizer = Tokenizer(tokens=task_dataset.get_all_tokens('conditions'))
        label_size = len(task_dataset.get_all_tokens('conditions'))
    elif args.task == 'drug_rec_cmg':
        Tokenizers_visit_event = get_init_tokenizers(task_dataset, keys=['conditions', 'procedures', 'drugs_hist'])
        Tokenizers_monitor_event = get_init_tokenizers(task_dataset,
                                                       keys=['lab_item', 'lab_flag', 'inj_item', 'inj_org_amt_levels', 'inj_amt_levels', 'amount_cont_levels', 'delta_signs', 'amount_delta_levels'])
        label_tokenizer = Tokenizer(tokens=task_dataset.get_all_tokens('drugs'))
        label_size = len(task_dataset.get_all_tokens('drugs'))
    else:
        raise ValueError('没有这个任务')

    return Tokenizers_visit_event, Tokenizers_monitor_event, label_tokenizer, label_size
