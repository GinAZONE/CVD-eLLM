# -*- coding: utf-8 -*-
import torch

class Config:
    # 路径配置
    api_url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    api_key = ""
    model_name = "qwen2.5-7b-instruct"
    # model_path = "/mnt/workspace/Qwen2.5-0.5B-Instruct"
    ori_data_path = "data/dataset.csv"
    data_save_dir = "data"
    num_paraphrases = 5

    bert_path = "/workspace/models/Sentence_BERT"
    data_path = "/workspace/llm-contra/data/paraphrases.csv"
    save_dir = "checkpoints"

    max_length = 128
    encoded_data_dir = "encoded_data"
    encoding_ori_data_path = f"./data/en_ori_{max_length}.npy"
    encoding_aug_data_path = f"./data/en_aug_{max_length}.npy"

    hidden_size = 1024
    freeze_encoder = False

    model_type = "siamese"
    batch_size =64
    num_epochs = 10
    learning_rate = 1e-5
    weight_decay = 1e-4
    train_ratio = 0.8
    val_ratio = 0.1
    test_ratio = 0.1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 42

    wandb_project = model_type
    wandb_enabled = True


config = Config()